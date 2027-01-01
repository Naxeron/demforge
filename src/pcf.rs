//! From-scratch Source Engine `.pcf` (DMX Binary v0–v2) particle system loader,
//! `SpriteCard` `.vmt` material parameter parser, and deterministic TF2 particle simulator
//! (fire, flamethrower, burning players, explosions, rocket trails, airblasts, & crit text).
//!
//! References:
//! - `source-engine/dmxloader/dmxloader.cpp` (DMX binary layout)
//! - `source-engine/particles/particles.cpp`, `builtin_initializers.cpp`,
//!   `builtin_particle_ops.cpp`, `builtin_particle_render_ops.cpp`
//! - `source-engine/materialsystem/stdshaders/spritecard.cpp` & `spritecard_ps2x.fxc`

use crate::bsp::BspTree;
use crate::fxhash::FxHashMap;
use crate::math::{cross3, dot3, len3, source_angles_forward};
use crate::vpk::AssetStore;
use crate::vtf::{
    decode_vtf, parse_vtf_sheet, shared_fire_layered_atlas, DecodedVtf, VtfSheet,
};
use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, OnceLock};

// =============================================================================
// 1. DMX BINARY (v0 / v1 / v2) PARSER FOR VALVE `.pcf` FILES
// =============================================================================

#[derive(Debug, Clone)]
enum DmxVal<'a> {
    Elem(i32),
    Int(i32),
    Float(f32),
    Bool(bool),
    Str(Cow<'a, str>),
    Color([u8; 4]),
    Vec2,
    Vec3([f32; 3]),
    ElemArray(u32, u32), // (start, len) inside `DmxDoc::elem_arrays`
    Other,
}

struct DmxElemRaw<'a> {
    ty: Cow<'a, str>,
    name: Cow<'a, str>,
    attr_start: u32,
    attr_len: u32,
}

struct DmxDoc<'a> {
    elems: Vec<DmxElemRaw<'a>>,
    attrs: Vec<(Cow<'a, str>, DmxVal<'a>)>,
    elem_arrays: Vec<i32>,
}

#[derive(Clone, Copy)]
struct DmxElemRef<'a, 'b> {
    name: &'b str,
    attrs: &'b [(Cow<'a, str>, DmxVal<'a>)],
    elem_arrays: &'b [i32],
}

impl<'a> DmxDoc<'a> {
    #[inline]
    fn len(&self) -> usize {
        self.elems.len()
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<DmxElemRef<'a, '_>> {
        let e = self.elems.get(idx)?;
        let s = e.attr_start as usize;
        let l = e.attr_len as usize;
        Some(DmxElemRef {
            name: e.name.as_ref(),
            attrs: &self.attrs[s..s + l],
            elem_arrays: &self.elem_arrays,
        })
    }
}

impl<'a, 'b> DmxElemRef<'a, 'b> {
    #[inline]
    fn find(&self, k: &str) -> Option<&'b DmxVal<'a>> {
        // Reverse search preserves last-write-wins semantics identical to HashMap::insert
        for (an, av) in self.attrs.iter().rev() {
            if an.as_ref() == k {
                return Some(av);
            }
        }
        None
    }

    fn get_f32(&self, k: &str, default: f32) -> f32 {
        match self.find(k) {
            Some(DmxVal::Float(v)) => *v,
            Some(DmxVal::Int(v)) => *v as f32,
            _ => default,
        }
    }

    fn get_i32(&self, k: &str, default: i32) -> i32 {
        match self.find(k) {
            Some(DmxVal::Int(v)) => *v,
            Some(DmxVal::Float(v)) => *v as i32,
            Some(DmxVal::Bool(b)) => *b as i32,
            _ => default,
        }
    }

    fn get_bool(&self, k: &str, default: bool) -> bool {
        match self.find(k) {
            Some(DmxVal::Bool(b)) => *b,
            Some(DmxVal::Int(v)) => *v != 0,
            _ => default,
        }
    }

    fn get_str(&self, k: &str) -> Option<&'b str> {
        match self.find(k) {
            Some(DmxVal::Str(s)) => Some(s.as_ref()),
            _ => None,
        }
    }

    fn get_vec3(&self, k: &str, default: [f32; 3]) -> [f32; 3] {
        match self.find(k) {
            Some(DmxVal::Vec3(v)) => *v,
            _ => default,
        }
    }

    fn get_color(&self, k: &str, default: [u8; 4]) -> [u8; 4] {
        match self.find(k) {
            Some(DmxVal::Color(c)) => *c,
            _ => default,
        }
    }

    fn get_elem(&self, k: &str) -> Option<usize> {
        match self.find(k) {
            Some(DmxVal::Elem(i)) if *i >= 0 => Some(*i as usize),
            _ => None,
        }
    }

    fn get_elem_array(&self, k: &str) -> &'b [i32] {
        match self.find(k) {
            Some(DmxVal::ElemArray(start, len)) => {
                let s = *start as usize;
                let l = *len as usize;
                &self.elem_arrays[s..s + l]
            }
            _ => &[],
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn read_u16(&mut self) -> Option<u16> {
        let b: [u8; 2] = self.data.get(self.pos..self.pos + 2)?.try_into().ok()?;
        self.pos += 2;
        Some(u16::from_le_bytes(b))
    }

    #[inline]
    fn read_i32(&mut self) -> Option<i32> {
        let b: [u8; 4] = self.data.get(self.pos..self.pos + 4)?.try_into().ok()?;
        self.pos += 4;
        Some(i32::from_le_bytes(b))
    }

    #[inline]
    fn read_u32(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.data.get(self.pos..self.pos + 4)?.try_into().ok()?;
        self.pos += 4;
        Some(u32::from_le_bytes(b))
    }

    #[inline]
    fn read_f32(&mut self) -> Option<f32> {
        let b: [u8; 4] = self.data.get(self.pos..self.pos + 4)?.try_into().ok()?;
        self.pos += 4;
        Some(f32::from_le_bytes(b))
    }

    #[inline]
    fn skip(&mut self, n: usize) -> Option<()> {
        if self.pos.checked_add(n)? > self.data.len() {
            return None;
        }
        self.pos += n;
        Some(())
    }

    #[inline]
    fn read_cstr_cow(&mut self) -> Option<Cow<'a, str>> {
        let start = self.pos;
        let rel_end = self.data[start..].iter().position(|&b| b == 0)?;
        let slice = &self.data[start..start + rel_end];
        self.pos = start + rel_end + 1;
        Some(match std::str::from_utf8(slice) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => String::from_utf8_lossy(slice),
        })
    }

    #[inline]
    fn skip_dmx_scalar(&mut self, at: u8) -> Option<()> {
        match at {
            1 | 2 | 3 | 7 | 8 => self.skip(4),
            4 => self.skip(1),
            5 => {
                let start = self.pos;
                let rel_end = self.data[start..].iter().position(|&b| b == 0)?;
                self.pos = start + rel_end + 1;
                Some(())
            }
            6 => {
                let len = self.read_u32()? as usize;
                self.skip(len)
            }
            9 => self.skip(8),
            10 | 12 => self.skip(12),
            11 | 13 => self.skip(16),
            14 => self.skip(64),
            _ => None,
        }
    }

    fn read_dmx_scalar(&mut self, at: u8) -> Option<DmxVal<'a>> {
        Some(match at {
            1 => DmxVal::Elem(self.read_i32()?),
            2 => DmxVal::Int(self.read_i32()?),
            3 => DmxVal::Float(self.read_f32()?),
            4 => DmxVal::Bool(self.read_u8()? != 0),
            5 => DmxVal::Str(self.read_cstr_cow()?),
            6 => {
                let len = self.read_u32()? as usize;
                self.skip(len)?;
                DmxVal::Other
            }
            7 => {
                // AT_TIME (4B i32 tenth-milliseconds in DMX binary v2 PCF v1!)
                self.skip(4)?;
                DmxVal::Other
            }
            8 => {
                let r = self.read_u8()?;
                let g = self.read_u8()?;
                let b = self.read_u8()?;
                let a = self.read_u8()?;
                DmxVal::Color([r, g, b, a])
            }
            9 => {
                self.skip(8)?;
                DmxVal::Vec2
            }
            10 | 12 => DmxVal::Vec3([self.read_f32()?, self.read_f32()?, self.read_f32()?]),
            11 | 13 => {
                self.skip(16)?;
                DmxVal::Other
            }
            14 => {
                self.skip(64)?;
                DmxVal::Other
            }
            _ => return None,
        })
    }
}

fn parse_dmx_pcf(bytes: &[u8]) -> Option<DmxDoc<'_>> {
    let mut cur = Cursor::new(bytes);
    let header = cur.read_cstr_cow()?;
    let has_string_table = header.contains("binary 2") || header.contains("binary_v2");

    let strings: Vec<Cow<'_, str>> = if has_string_table {
        let count = cur.read_u16()? as usize;
        let mut s = Vec::with_capacity(count);
        for _ in 0..count {
            s.push(cur.read_cstr_cow()?);
        }
        s
    } else {
        Vec::new()
    };

    let elem_count = cur.read_u32()? as usize;
    if elem_count > 65_536 {
        return None;
    }

    let mut elems = Vec::with_capacity(elem_count);
    for _ in 0..elem_count {
        let ty = if has_string_table {
            let idx = cur.read_u16()? as usize;
            strings.get(idx)?.clone()
        } else {
            cur.read_cstr_cow()?
        };
        let name = cur.read_cstr_cow()?;
        cur.skip(16)?; // DmObjectId_t GUID
        elems.push(DmxElemRaw {
            ty,
            name,
            attr_start: 0,
            attr_len: 0,
        });
    }

    let mut attrs = Vec::with_capacity(elem_count.saturating_mul(6));
    let mut elem_arrays = Vec::with_capacity(elem_count);

    for elem in &mut elems {
        let attr_count = cur.read_u32()? as usize;
        if attr_count > 1024 {
            return None;
        }
        elem.attr_start = attrs.len() as u32;
        elem.attr_len = attr_count as u32;
        for _ in 0..attr_count {
            let aname = if has_string_table {
                let idx = cur.read_u16()? as usize;
                strings.get(idx)?.clone()
            } else {
                cur.read_cstr_cow()?
            };
            let at = cur.read_u8()?;
            let val = if at >= 15 {
                let elem_at = at - 14;
                let cnt = cur.read_u32()? as usize;
                if cnt > 65_536 {
                    return None;
                }
                if elem_at == 1 {
                    let start = elem_arrays.len() as u32;
                    elem_arrays.reserve(cnt);
                    for _ in 0..cnt {
                        elem_arrays.push(cur.read_i32()?);
                    }
                    DmxVal::ElemArray(start, cnt as u32)
                } else {
                    for _ in 0..cnt {
                        cur.skip_dmx_scalar(elem_at)?;
                    }
                    DmxVal::Other
                }
            } else {
                cur.read_dmx_scalar(at)?
            };
            attrs.push((aname, val));
        }
    }

    Some(DmxDoc {
        elems,
        attrs,
        elem_arrays,
    })
}

// =============================================================================
// 2. SPRITECARD MATERIAL PARSER & PARTICLE ASSET BANK
// =============================================================================

/// Resolved Source Engine `SpriteCard` / `UnlitGeneric` material state for particles.
#[derive(Debug, Clone)]
pub struct ParticleMaterial {
    pub tex_id: u32,
    pub sheet: Arc<VtfSheet>,
    pub is_unlit_generic: bool,
    pub additive: bool,
    pub addself: f32,
    pub overbright: f32,
    pub blend_frames: bool,
    pub start_fade_size: f32,
    pub end_fade_size: f32,
    pub max_size: f32,
    pub min_size: f32,
    pub orientation: u8,
}

impl Default for ParticleMaterial {
    fn default() -> Self {
        static SINGLE_CARD: OnceLock<Arc<VtfSheet>> = OnceLock::new();
        Self {
            tex_id: 0,
            sheet: Arc::clone(SINGLE_CARD.get_or_init(|| Arc::new(VtfSheet::single_card()))),
            is_unlit_generic: false,
            additive: false,
            addself: 0.0,
            overbright: 1.0,
            blend_frames: true,
            start_fade_size: 10.0,
            end_fade_size: 20.0,
            max_size: 20.0,
            min_size: 0.0,
            orientation: 0,
        }
    }
}

struct ParsedParticleVmt {
    basetexture: Option<String>,
    is_unlit_generic: bool,
    additive: bool,
    addself: f32,
    overbright: f32,
    blend_frames: bool,
    start_fade_size: f32,
    end_fade_size: f32,
    max_size: f32,
    min_size: f32,
    orientation: u8,
}

fn parse_particle_vmt(text: &str) -> ParsedParticleVmt {
    let mut out = ParsedParticleVmt {
        basetexture: None,
        is_unlit_generic: false,
        additive: false,
        addself: 0.0,
        overbright: 1.0,
        blend_frames: true,
        start_fade_size: 10.0,
        end_fade_size: 20.0,
        max_size: 20.0,
        min_size: 0.0,
        orientation: 0,
    };
    let mut srgb_overbright: Option<f32> = None;
    let mut depth: i32 = 0;
    let mut skip_depth: Option<i32> = None;
    let mut pending_skip = false;

    for raw in text.lines() {
        let line = match raw.find("//") {
            Some(i) => raw[..i].trim(),
            None => raw.trim(),
        };
        if line.is_empty() {
            continue;
        }
        if line == "{" {
            depth += 1;
            if pending_skip {
                skip_depth = Some(depth);
                pending_skip = false;
            }
            continue;
        }
        if line == "}" {
            if skip_depth == Some(depth) {
                skip_depth = None;
            }
            depth = (depth - 1).max(0);
            continue;
        }
        if skip_depth.is_some() {
            continue;
        }
        // Skip DX8 / low-end conditional sub-blocks (`<dx90`, `360?`, `lowfill?`)
        let lower_line = line.to_ascii_lowercase();
        if depth == 0 {
            let shader = lower_line.trim_matches('"').trim();
            if shader.starts_with("unlitgeneric") || shader.starts_with("sprite") && !shader.starts_with("spritecard") {
                out.is_unlit_generic = true;
            }
            continue;
        }
        if lower_line.starts_with("<dx90")
            || lower_line.starts_with("dx8")
            || lower_line.starts_with("dx6")
            || lower_line.starts_with("360")
        {
            pending_skip = true;
            continue;
        }

        if depth != 1 {
            continue;
        }
        let toks = split_vmt_kv(line);
        if toks.len() < 2 {
            continue;
        }
        let raw_k = toks[0].to_ascii_lowercase();
        let val = toks[1].trim();
        if raw_k.starts_with("lowfill?") || raw_k.starts_with("<dx90") || raw_k.starts_with("ldr?") {
            continue;
        }
        let is_srgb_prefixed = raw_k.starts_with("srgb?");
        let k = raw_k
            .strip_prefix("srgb?")
            .or_else(|| raw_k.strip_prefix("!lowfill?"))
            .or_else(|| raw_k.strip_prefix("hdr?"))
            .unwrap_or(&raw_k);

        match k {
            "$basetexture" => {
                let p = val.replace('\\', "/").trim_start_matches('/').to_ascii_lowercase();
                if !p.is_empty() {
                    let full = if p.starts_with("materials/") {
                        if p.ends_with(".vtf") { p } else { format!("{p}.vtf") }
                    } else if p.ends_with(".vtf") {
                        format!("materials/{p}")
                    } else {
                        format!("materials/{p}.vtf")
                    };
                    out.basetexture = Some(full);
                }
            }
            "$additive" => {
                out.additive = val.parse::<f32>().unwrap_or(0.0) > 0.5;
            }
            "$addself" => {
                out.addself = val.parse::<f32>().unwrap_or(0.0).max(0.0);
            }
            "$overbrightfactor" => {
                if let Ok(v) = val.parse::<f32>() {
                    if v > 0.0 {
                        if is_srgb_prefixed {
                            srgb_overbright = Some(v);
                        } else {
                            out.overbright = v;
                        }
                    }
                }
            }
            "$blendframes" => {
                out.blend_frames = val.parse::<i32>().unwrap_or(1) != 0;
            }
            "$startfadesize" => {
                if let Ok(v) = val.parse::<f32>() {
                    out.start_fade_size = v;
                }
            }
            "$endfadesize" => {
                if let Ok(v) = val.parse::<f32>() {
                    out.end_fade_size = v;
                }
            }
            "$maxsize" => {
                if let Ok(v) = val.parse::<f32>() {
                    out.max_size = v;
                }
            }
            "$minsize" => {
                if let Ok(v) = val.parse::<f32>() {
                    out.min_size = v;
                }
            }
            "$orientation" => {
                out.orientation = val.parse::<i32>().unwrap_or(0).clamp(0, 2) as u8;
            }
            _ => {}
        }
    }
    if let Some(so) = srgb_overbright {
        out.overbright = so;
    }
    out
}

fn split_vmt_kv(line: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(2);
    let mut chars = line.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if c == '"' {
            chars.next();
            let mut s = String::new();
            while let Some(ch) = chars.next() {
                if ch == '"' {
                    break;
                }
                s.push(ch);
            }
            out.push(s);
        } else {
            let mut s = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() || ch == '"' {
                    break;
                }
                s.push(ch);
                chars.next();
            }
            out.push(s);
        }
        if out.len() >= 2 {
            break;
        }
    }
    out
}

// =============================================================================
// 3. COMPILED TF2 PARTICLE SYSTEM DEFINITIONS
// =============================================================================

#[derive(Debug, Clone)]
pub enum EmitterDef {
    Instantaneous {
        num_to_emit: u32,
        start_time: f32,
    },
    Continuous {
        rate: f32,
        start_time: f32,
        duration: f32, // <= 0 means infinite while system is active
    },
}

#[derive(Debug, Clone)]
pub enum InitDef {
    LifetimeRandom {
        min: f32,
        max: f32,
        exp: f32,
    },
    LifetimeFromSequence {
        fps: f32,
    },
    RadiusRandom {
        min: f32,
        max: f32,
        exp: f32,
    },
    ColorRandom {
        c1: [f32; 3], // sRGB [0..1]
        c2: [f32; 3],
    },
    AlphaRandom {
        min: f32, // [0..1]
        max: f32,
        exp: f32,
    },
    RotationRandom {
        initial: f32, // deg
        off_min: f32,
        off_max: f32,
        exp: f32,
    },
    /// Exact Source `C_INIT_RandomRotationSpeed` (`builtin_initializers.cpp:1621`):
    /// initializes `PARTICLE_ATTRIBUTE_ROTATION_SPEED` (deg/s -> rad/s) for `Rotation Basic`.
    RotationSpeedRandom {
        constant: f32, // deg/s
        min: f32,
        max: f32,
        exp: f32,
        randomly_flip: bool,
    },
    RotationYawFlipRandom {
        flip_pct: f32,
    },
    SequenceRandom {
        min: u32,
        max: u32,
    },
    TrailLengthRandom {
        min: f32,
        max: f32,
        exp: f32,
    },
    PositionWithinSphere {
        dist_min: f32,
        dist_max: f32,
        dist_bias: [f32; 3],
        speed_min: f32,
        speed_max: f32,
        speed_exp: f32,
        local_speed_min: [f32; 3],
        local_speed_max: [f32; 3],
        local_coords: bool,
    },
    PositionWithinBox {
        min: [f32; 3],
        max: [f32; 3],
    },
    PositionModifyOffset {
        min: [f32; 3],
        max: [f32; 3],
        local_space: bool,
    },
    /// Jungle Inferno `Assign target CP` (`tf_flame.cpp` -> `new_flame_core` / `new_flame_pilot`)
    AssignTargetCp {
        start_cp: u8,
        max_cp: u8,
    },
    /// Jungle Inferno `Lifetime From Control Point Life Time`
    LifetimeFromCpLifeTime,
    /// Exact Source `C_INIT_RemapScalar` (`builtin_initializers.cpp:2530`): maps creation time /
    /// scalar field into lifetime (1), radius (3), alpha (7), or trail length (10).
    RemapInitialScalar {
        start_time: f32,
        end_time: f32,
        in_field: i32,
        in_min: f32,
        in_max: f32,
        out_field: i32,
        out_min: f32,
        out_max: f32,
        scale_initial: bool,
        active_range: bool,
    },
    /// Exact Source `C_INIT_RemapScalarToVector` (`builtin_initializers.cpp:3077`): maps creation
    /// time (field 8) to tapered muzzle cone positions along barrel local `+X` (`output_field = 0`).
    RemapScalarToVector {
        start_time: f32,
        end_time: f32,
        in_field: i32,
        in_min: f32,
        in_max: f32,
        out_field: i32,
        out_min: [f32; 3],
        out_max: [f32; 3],
        scale_initial: bool,
        local_coords: bool,
    },
    /// `Position Within Sphere Random` with `control_point_number == 1` (bullet impact sparks,
    /// Medigun beam curl streams & patient glow at CP1!).
    PositionWithinSphereCp1 {
        dist_min: f32,
        dist_max: f32,
        dist_bias: [f32; 3],
        speed_min: f32,
        speed_max: f32,
        speed_exp: f32,
        local_coords: bool,
    },
    /// Exact Source `C_INIT_CreateAlongPath` (`builtin_initializers.cpp:2364`): spawns particles
    /// uniformly along the quadratic Bezier path between `start_cp` and `end_cp` (`medicgun_beam_*_drips`).
    PositionAlongPathRandom {
        path: PathParams,
        max_dist: f32,
    },
    /// Exact Source `C_INIT_MoveBetweenPoints` (`builtin_initializers.cpp:2452`): launches a particle
    /// from CP0 to CP1 at `flVel ∈ [speed_min, speed_max]` with exact `lifetime = dist / flVel`.
    MoveBetweenPoints {
        speed_min: f32,
        speed_max: f32,
        end_spread: f32,
        start_offset: f32,
    },
    /// Exact Source `C_INIT_CreateOnModel` (`builtin_initializers.cpp:155`, `particlesystemquery.cpp:183`):
    /// spawns particles across the entity's animated StudioMDL hitboxes with optional directional bias.
    PositionOnModel {
        hitbox_scale: f32,
        dir_bias: [f32; 3],
        force_inside: i32,
    },
    /// Exact Source `C_INIT_CreateFromParentParticles` (`builtin_initializers.cpp:4038`):
    /// spawns child particles (e.g. `phlo_stream_noise_sharp_new_flame`) at live parent particle positions.
    PositionFromParentParticles {
        vel_scale: f32,
        random_dist: bool,
    },
    /// Exact Source `C_INIT_DistanceToCPInit` (`builtin_initializers.cpp:4170`, Tier 2 modifier):
    /// remaps initial distance from `cp` into lifetime (1), radius (3), alpha (7), or alpha2 (16).
    RemapInitialDistanceToCpScalar {
        cp: u8,
        dist_min: f32,
        dist_max: f32,
        out_field: i32,
        out_min: f32,
        out_max: f32,
        scale_initial: bool,
        active_range: bool,
    },
}

impl InitDef {
    /// Source Engine `CParticleOperatorInstance::InitMultipleOverride()` (`particles.cpp:1790-1813`):
    /// second-tier modifier initializers always run after all first-tier initializers so e.g.
    /// `LifetimeFromSequence` reads the sequence picked by `SequenceRandom` regardless of PCF order.
    #[inline]
    fn is_tier2(&self) -> bool {
        matches!(
            self,
            InitDef::LifetimeFromSequence { .. }
                | InitDef::PositionModifyOffset { .. }
                | InitDef::RemapInitialScalar { .. }
                | InitDef::RemapScalarToVector { .. }
                | InitDef::RemapInitialDistanceToCpScalar { .. }
                | InitDef::RotationSpeedRandom { .. }
                | InitDef::RotationYawFlipRandom { .. }
        )
    }
}

/// Exact Source Engine `CPathParameters` (`particles.cpp:2808-2855`) shared by
/// `Position Along Path Random` and `Constrain distance to path between two control points`.
#[derive(Debug, Clone, Copy)]
pub struct PathParams {
    pub start_cp: u8,
    pub end_cp: u8,
    pub mid_point: f32,
    pub bulge: f32,
    /// `0` = random bulge, `1` = orientation of start CP, `2` = orientation of end CP.
    pub bulge_control: u8,
}

#[derive(Debug, Clone)]
pub enum OpDef {
    MovementBasic {
        gravity: [f32; 3],
        drag: f32,
    },
    RadiusScale {
        start_time: f32,
        end_time: f32,
        start_scale: f32,
        end_scale: f32,
        bias: f32,
        ease_in_out: bool,
    },
    ColorFade {
        target: [f32; 3], // sRGB [0..1]
        start_time: f32,
        end_time: f32,
        ease_in_out: bool,
    },
    AlphaFadeAndDecay {
        start_alpha: f32,
        end_alpha: f32,
        start_fade_in: f32,
        end_fade_in: f32,
        start_fade_out: f32,
        end_fade_out: f32,
    },
    AlphaFadeInRandom {
        time_min: f32,
        time_max: f32,
        proportional: bool,
    },
    AlphaFadeOutRandom {
        time_min: f32,
        time_max: f32,
        proportional: bool,
        ease_in_out: bool,
    },
    LifespanDecay,
    RotationSpinRoll {
        spin_deg_min: f32,
        spin_deg: f32,
    },
    /// Exact Source `C_OP_SpinUpdate` (`builtin_particle_ops.cpp:1543`):
    /// integrates `PARTICLE_ATTRIBUTE_ROTATION += PARTICLE_ATTRIBUTE_ROTATION_SPEED * dt`.
    RotationBasic,
    /// Exact Source `C_OP_RemapDotProductToScalar` (`builtin_particle_ops.cpp:4183`):
    /// maps `dot(cp0.fwd, viewer.fwd)` into `PARTICLE_ATTRIBUTE_YAW` (field 12) for 3D Phlogistinator rings.
    RemapDotProductToScalar {
        in_min: f32,
        in_max: f32,
        out_field: i32,
        out_min: f32,
        out_max: f32,
    },
    OscillateScalar {
        field: i32,
        rate_min: f32,
        rate_max: f32,
        freq_min: f32,
        freq_max: f32,
        proportional: bool,
        start_end_proportional: bool,
        start_time_min: f32,
        start_time_max: f32,
        end_time_min: f32,
        end_time_max: f32,
        osc_mult: f32,
        osc_add: f32,
    },
    OscillateVector {
        rate_min: [f32; 3],
        rate_max: [f32; 3],
        freq_min: [f32; 3],
        freq_max: [f32; 3],
    },
    MovementLockToCp {
        start_fadeout_min: f32,
        start_fadeout_max: f32,
        end_fadeout_min: f32,
        end_fadeout_max: f32,
        lock_rotation: bool,
    },
    /// `Movement Lock to Control Point` with `control_point_number == 1` (Medigun patient glow & Uber ground ring).
    MovementLockToCp1 {
        start_fadeout_min: f32,
        start_fadeout_max: f32,
        end_fadeout_min: f32,
        end_fadeout_max: f32,
        lock_rotation: bool,
    },
    /// Exact Source `C_OP_TwistAroundAxis` force (`builtin_particle_forces.cpp:107-153`):
    /// evaluated inside `MovementBasic` before Verlet integration.
    TwistAroundAxis {
        amount: f32,
        axis: [f32; 3],
        local_space: bool,
    },
    /// Exact Source `C_OP_ConstrainDistanceToPath` constraint (`builtin_constraints.cpp:176-324`):
    /// evaluated inside `MovementBasic` after Verlet integration without altering `prev_pos`.
    ConstrainDistanceToPath {
        path: PathParams,
        min_dist: f32,
        max_dist0: f32,
        max_dist_mid: f32,
        max_dist1: f32,
        travel_time: f32,
    },
    /// Exact Source `C_OP_RemapScalar` (e.g., `muzzle_minigun_constant_core` radius -> trail length).
    RemapScalar {
        in_field: i32,
        in_min: f32,
        in_max: f32,
        out_field: i32,
        out_min: f32,
        out_max: f32,
    },
    /// Jungle Inferno `Movement Follow CP` (`new_flame_core` & `new_flame_pilot`)
    MovementFollowCp {
        catch_up_speed: f32,
        lerp_radius_speed: f32,
    },
    /// Exact Source `Remap Distance to Control Point to Scalar` (`C_OP_DistanceToCP`)
    RemapDistanceToCpScalar {
        cp: u8,
        dist_min: f32,
        dist_max: f32,
        out_field: i32,
        out_min: f32,
        out_max: f32,
        scale_initial: bool,
        active_range: bool,
    },
    /// Exact Source `Remap Distance to Control Point to Vector` (blue nozzle -> hot orange fire!)
    RemapDistanceToCpVector {
        cp: u8,
        dist_min: f32,
        dist_max: f32,
        out_field: i32,
        out_min: [f32; 3],
        out_max: [f32; 3],
        active_range: bool,
    },
    /// Exact Source `C_OP_LockToBone` (`builtin_particle_ops.cpp:3428`): moves each particle by
    /// its bound hitbox bone's world delta until `age >= fade_end` (`fade_end <= 0` = infinite lock!).
    MovementLockToBone {
        fade_start: f32,
        fade_end: f32,
    },
    /// Exact Source `C_OP_WorldTraceConstraint` (`collision mode = 1`, `bounce = 0`, `slide = 0`,
    /// `gravity.z < -5000`): projects horizontal ground glow decals (`burningplayer_glow*`) cleanly
    /// onto the floor beneath CP0 (handling both BSP brushes and displacements/props!).
    FloorTraceClamp {
        cp_offset_z: f32,
    },
}

#[derive(Debug, Clone)]
pub enum RenderDef {
    AnimatedSprites {
        anim_rate: f32,
        use_fps: bool,
        fit_lifetime: bool,
        orientation_type: u8,
    },
    SpriteTrail {
        min_length: f32,
        max_length: f32,
        length_fade_in: f32,
    },
}

#[derive(Debug, Clone)]
pub struct ParticleSystemDef {
    pub name: String,
    pub mat_idx: usize,
    pub max_particles: usize,
    pub default_radius: f32,
    pub default_color: [f32; 3], // sRGB [0..1]
    pub default_alpha: f32,
    pub sort_particles: bool,
    pub emitters: Vec<EmitterDef>,
    pub inits: Vec<InitDef>,
    pub ops: Vec<OpDef>,
    pub renderers: Vec<RenderDef>,
    pub has_collision: bool,
    pub collision_bounce: f32,
    pub children: Vec<(usize, f32)>, // (def_idx, delay)
}

/// Complete CPU-side TF2 particle asset bank (PCFs, parsed VMTs, VTF sheets, and decoded VTFs
/// ready to upload to `VkRenderer::upload_fx_textures`!).
pub struct ParticleBank {
    /// Decoded FX/particle VTFs indexed by `fx_tex_id` (index 0 = 1x1 white fallback).
    pub textures: Vec<DecodedVtf>,
    /// Legacy FX texture slots inside `textures`:
    /// `[0]=softglow, [1]=largesmoke, [2]=fire_cloud2, [3]=medicbeam_curl, [4]=beam_generic_2, [5]=starflash01`.
    pub legacy_fx_tex_ids: [u32; 6],
    /// Stock TF2 world combat decal slots inside `textures` (same descriptor set `fx_desc_set` used by `fx.frag` mode 8!):
    /// `[0..4]=decals/blood1..4.vtf`, `[4]=decals/scorch1.vtf`.
    pub decal_tex_ids: [u32; 5],
    /// Sniper rifle laser dot sprites (`[0]=effects/sniperdot_red.vtf`, `[1]=effects/sniperdot_blue.vtf`).
    pub sniperdot_tex_ids: [u32; 2],
    /// Animated 121-frame `effects/tiledfire/fireLayeredSlowTiled512.vtf` atlas slot in `textures` (for POV `effects/imcookin`).
    pub burn_tiled_tex_id: u32,
    /// Packed atlas metadata `(cols << 16) | frame_count` for `burn_tiled_tex_id`.
    pub burn_tiled_meta: u32,
    /// First-person burning screen border vignette mask (`materials/effects/imcookin_2.vtf`) slot in `textures`.
    pub burn_screen_mask_tex_id: u32,
    pub materials: Vec<ParticleMaterial>,
    pub systems: Vec<ParticleSystemDef>,
    pub by_name: FxHashMap<String, usize>,
}

impl ParticleBank {
    /// Minimal empty fallback bank (1x1 white texture at index 0) when TF2 directory isn't configured.
    pub fn empty() -> Self {
        Self {
            textures: vec![DecodedVtf::solid_rgba8(1, 1, vec![255, 255, 255, 255], true)],
            legacy_fx_tex_ids: [0; 6],
            decal_tex_ids: [0; 5],
            sniperdot_tex_ids: [0; 2],
            burn_tiled_tex_id: 0,
            burn_tiled_meta: 0,
            burn_screen_mask_tex_id: 0,
            materials: vec![ParticleMaterial::default()],
            systems: Vec::new(),
            by_name: FxHashMap::default(),
        }
    }

    /// Load authentic vanilla TF2 `.pcf` fire, explosion, trail, & crit systems + all their
    /// `SpriteCard` `.vmt`s and `.vtf` sprite sheets from the local TF2 `tf/` install, wrapped in `Arc`
    /// so cold builds can persist `pcf_<fp>.dfpcf` on a background thread with zero cloning.
    pub fn load_from_tf_dir_arc(tf_dir: &Path) -> Arc<Self> {
        let t0 = std::time::Instant::now();
        let cache_key = if crate::cache::enabled() {
            let fp = crate::cache::tf_dir_fingerprint(tf_dir);
            crate::cache::cache_path("pcf", fp, "dfpcf").map(|p| (p, fp))
        } else {
            None
        };
        if let Some((ref cpath, fp)) = cache_key {
            if let Some(bank) = Self::load_cached(cpath, fp) {
                crate::prof::mark("pcf.load_bank", t0);
                return Arc::new(bank);
            }
        }
        let bank = Arc::new(Self::load_from_tf_dir_uncached(tf_dir, t0));
        if let Some((cpath, fp)) = cache_key {
            if !bank.systems.is_empty() {
                let save_arc = Arc::clone(&bank);
                let save_key = cpath.clone();
                crate::cache::enqueue_bg_save(save_key, move || {
                    save_arc.save_cached(&cpath, fp);
                });
            }
        }
        bank
    }

    /// Load authentic vanilla TF2 `.pcf` fire, explosion, trail, & crit systems + all their
    /// `SpriteCard` `.vmt`s and `.vtf` sprite sheets from the local TF2 `tf/` install.
    pub fn load_from_tf_dir(tf_dir: &Path) -> Self {
        let t0 = std::time::Instant::now();
        let cache_key = if crate::cache::enabled() {
            let fp = crate::cache::tf_dir_fingerprint(tf_dir);
            crate::cache::cache_path("pcf", fp, "dfpcf").map(|p| (p, fp))
        } else {
            None
        };
        if let Some((ref cpath, fp)) = cache_key {
            if let Some(bank) = Self::load_cached(cpath, fp) {
                crate::prof::mark("pcf.load_bank", t0);
                return bank;
            }
        }
        Self::load_from_tf_dir_uncached(tf_dir, t0)
    }

    fn load_from_tf_dir_uncached(tf_dir: &Path, t0: std::time::Instant) -> Self {
        let assets = AssetStore::open_tf2(tf_dir, None);

        let mut textures = vec![DecodedVtf::solid_rgba8(1, 1, vec![255, 255, 255, 255], true)];
        // Load animated 121-frame `effects/tiledfire/fireLayeredSlowTiled512.vtf` atlas for POV `effects/imcookin`
        // via shared cache (decoded once across `BaseModelCache` and `ParticleBank`!).
        let (burn_tiled_tex_id, burn_tiled_meta) = shared_fire_layered_atlas(tf_dir, &assets)
            .map(|(vtf, meta)| {
                let id = textures.len() as u32;
                textures.push((*vtf).clone());
                (id, meta)
            })
            .unwrap_or((0, 0));
        let single_card_sheet = Arc::new(VtfSheet::single_card());
        let mut tex_by_path: FxHashMap<String, (u32, Arc<VtfSheet>)> = FxHashMap::default();
        let mut materials = vec![ParticleMaterial::default()];
        let mut mat_by_vmt: FxHashMap<String, usize> = FxHashMap::default();

        let mut load_vtf_and_sheet = |vtf_path: &str| -> (u32, Arc<VtfSheet>) {
            let key = vtf_path.replace('\\', "/").to_ascii_lowercase();
            if let Some((id, sheet)) = tex_by_path.get(&key) {
                return (*id, Arc::clone(sheet));
            }
            if let Some(raw) = assets.read_file(&key) {
                if let Some(decoded) = decode_vtf(&raw) {
                    let sheet = parse_vtf_sheet(&raw)
                        .map(Arc::new)
                        .unwrap_or_else(|| Arc::clone(&single_card_sheet));
                    let id = textures.len() as u32;
                    textures.push(decoded);
                    tex_by_path.insert(key, (id, Arc::clone(&sheet)));
                    return (id, sheet);
                }
            }
            (0, Arc::clone(&single_card_sheet))
        };

        // 1. Pre-load the 6 legacy FX textures so beams/tracers/shadows share `fx_desc_set` seamlessly!
        const LEGACY_FX: [&[&str]; 6] = [
            &["materials/effects/softglow.vtf", "materials/effects/brightglow_y.vtf"],
            &["materials/effects/largesmoke.vtf", "materials/effects/wispy_smoke.vtf"],
            &["materials/effects/fire_cloud2.vtf", "materials/effects/fireball.vtf"],
            &["materials/effects/medicbeam_curl.vtf", "materials/effects/beam_generic_2.vtf"],
            &["materials/effects/beam_generic_2.vtf", "materials/effects/beam001.vtf"],
            &["materials/effects/starflash01.vtf", "materials/effects/star001.vtf"],
        ];
        let mut legacy_fx_tex_ids = [0u32; 6];
        for (slot, cands) in LEGACY_FX.iter().enumerate() {
            for &p in *cands {
                let (id, _) = load_vtf_and_sheet(p);
                if id != 0 {
                    legacy_fx_tex_ids[slot] = id;
                    break;
                }
            }
        }

        // Load stock TF2 world combat decals (`blood1..4.vtf` + `scorch1.vtf`) into `fx_desc_set`!
        const DECAL_FX: [&str; 5] = [
            "materials/decals/blood1.vtf",
            "materials/decals/blood2.vtf",
            "materials/decals/blood3.vtf",
            "materials/decals/blood4.vtf",
            "materials/decals/scorch1.vtf",
        ];
        let mut decal_tex_ids = [0u32; 5];
        for (slot, &p) in DECAL_FX.iter().enumerate() {
            let (id, _) = load_vtf_and_sheet(p);
            decal_tex_ids[slot] = id;
        }

        // Load `effects/imcookin_2.vtf` border mask for authentic first-person burning screen overlay!
        let (burn_screen_mask_tex_id, _) = load_vtf_and_sheet("materials/effects/imcookin_2.vtf");

        // Load `effects/sniperdot_red/blue.vtf` for authentic `CSniperDot` laser sights!
        let (sniperdot_red_id, _) = load_vtf_and_sheet("materials/effects/sniperdot_red.vtf");
        let (sniperdot_blue_id, _) = load_vtf_and_sheet("materials/effects/sniperdot_blue.vtf");
        let sniperdot_tex_ids = [sniperdot_red_id, sniperdot_blue_id];

        let mut resolve_vmt = |raw_vmt: &str| -> usize {
            let clean = raw_vmt
                .trim()
                .replace('\\', "/")
                .trim_start_matches('/')
                .to_ascii_lowercase();
            if clean.is_empty() {
                return 0;
            }
            let vmt_path = if clean.starts_with("materials/") {
                if clean.ends_with(".vmt") {
                    clean
                } else {
                    format!("{clean}.vmt")
                }
            } else if clean.ends_with(".vmt") {
                format!("materials/{clean}")
            } else {
                format!("materials/{clean}.vmt")
            };
            if let Some(&idx) = mat_by_vmt.get(&vmt_path) {
                return idx;
            }
            let parsed = assets
                .read_file(&vmt_path)
                .map(|b| parse_particle_vmt(&String::from_utf8_lossy(&b)))
                .unwrap_or_else(|| ParsedParticleVmt {
                    basetexture: Some(vmt_path.replace(".vmt", ".vtf")),
                    is_unlit_generic: false,
                    additive: false,
                    addself: 0.0,
                    overbright: 1.0,
                    blend_frames: true,
                    start_fade_size: 10.0,
                    end_fade_size: 20.0,
                    max_size: 20.0,
                    min_size: 0.0,
                    orientation: 0,
                });
            let (tex_id, sheet) = parsed
                .basetexture
                .as_deref()
                .map(&mut load_vtf_and_sheet)
                .unwrap_or_else(|| (0, Arc::clone(&single_card_sheet)));
            let mat = ParticleMaterial {
                tex_id,
                sheet,
                is_unlit_generic: parsed.is_unlit_generic,
                additive: parsed.additive,
                addself: parsed.addself,
                overbright: parsed.overbright,
                blend_frames: parsed.blend_frames,
                start_fade_size: parsed.start_fade_size,
                end_fade_size: parsed.end_fade_size,
                max_size: parsed.max_size,
                min_size: parsed.min_size,
                orientation: parsed.orientation,
            };
            let idx = materials.len();
            materials.push(mat);
            mat_by_vmt.insert(vmt_path, idx);
            idx
        };

        let mut systems: Vec<ParticleSystemDef> = Vec::new();
        let mut by_name: FxHashMap<String, usize> = FxHashMap::default();

        // Order matters: load `*_high.pcf` FIRST so Valve's untouched full-detail explosions &
        // flamethrower definitions win even when an FPS config stripped base `explosion.pcf`!
        const PCF_FILES: &[&str] = &[
            "particles/explosion_high.pcf",
            "particles/explosion.pcf",
            "particles/flamethrower_high.pcf",
            "particles/flamethrower.pcf",
            "particles/drg_pyro.pcf",
            "particles/burningplayer.pcf",
            "particles/rockettrail.pcf",
            "particles/crit.pcf",
            "particles/muzzle_flash.pcf",
            "particles/bullet_tracers.pcf",
            "particles/medicgun_beam.pcf",
            "particles/medicgun_attrib.pcf",
            "particles/teleport_status.pcf",
        ];

        const WANTED_ROOTS: &[&str] = &[
            "explosioncore_midair",
            "explosioncore_wall",
            "explosioncore_midair_flare",
            "explosioncore_buildings",
            "explosioncore_sapperdestroyed",
            "explosioncore_midair_jumper",
            "explosioncore_wall_jumper",
            "explosion_shockwave_01",
            "flamethrower",
            "flamethrower_blue",
            "flamethrower_crit_red",
            "flamethrower_crit_blue",
            "new_flame",
            "new_flame_crit_red",
            "new_flame_crit_blue",
            "drg_phlo_stream_new_flame",
            "drg_phlo_stream_crit_new_flame",
            "pyro_blast",
            "projectile_fireball",
            "burningplayer_red",
            "burningplayer_blue",
            "rockettrail",
            "critical_rocket_red",
            "critical_rocket_blue",
            "crit_text",
            "minicrit_text",
            "muzzle_scattergun",
            "muzzle_shotgun",
            "muzzle_pistol",
            "muzzle_smg",
            "muzzle_sniperrifle",
            "muzzle_revolver",
            "muzzle_syringe",
            "muzzle_grenadelauncher",
            "muzzle_pipelauncher",
            "muzzle_minigun_constant",
            "muzzle_minigun",
            "muzzle_bignasty",
            "muzzle_sentry",
            "muzzle_sentry2",
            "bullet_tracer01",
            "bullet_tracer01_red",
            "bullet_tracer01_blue",
            "bullet_tracer01_red_crit",
            "bullet_tracer01_blue_crit",
            "bullet_scattergun_tracer01_red",
            "bullet_scattergun_tracer01_blue",
            "bullet_scattergun_tracer01_red_crit",
            "bullet_scattergun_tracer01_blue_crit",
            "bullet_shotgun_tracer01_red",
            "bullet_shotgun_tracer01_blue",
            "bullet_shotgun_tracer01_red_crit",
            "bullet_shotgun_tracer01_blue_crit",
            "bullet_pistol_tracer01_red",
            "bullet_pistol_tracer01_blue",
            "bullet_pistol_tracer01_red_crit",
            "bullet_pistol_tracer01_blue_crit",
            "medicgun_beam_red",
            "medicgun_beam_blue",
            "medicgun_beam_red_invun",
            "medicgun_beam_blue_invun",
            "medicgun_invulnstatus_fullcharge_red",
            "medicgun_invulnstatus_fullcharge_blue",
            "medicgun_beam_attrib_overheal_red",
            "medicgun_beam_attrib_overheal_blue",
            "teleporter_red_charged_level1",
            "teleporter_red_charged_level2",
            "teleporter_red_charged_level3",
            "teleporter_blue_charged_level1",
            "teleporter_blue_charged_level2",
            "teleporter_blue_charged_level3",
            "teleporter_red_entrance_level1",
            "teleporter_red_entrance_level2",
            "teleporter_red_entrance_level3",
            "teleporter_blue_entrance_level1",
            "teleporter_blue_entrance_level2",
            "teleporter_blue_entrance_level3",
            "teleporter_red_exit_level1",
            "teleporter_red_exit_level2",
            "teleporter_red_exit_level3",
            "teleporter_blue_exit_level1",
            "teleporter_blue_exit_level2",
            "teleporter_blue_exit_level3",
            "teleporter_arms_circle_red",
            "teleporter_arms_circle_blue",
        ];

        const EXPLOSION_ROOTS: &[&str] = &[
            "explosioncore_midair",
            "explosioncore_wall",
            "explosioncore_midair_flare",
            "explosioncore_buildings",
            "explosioncore_sapperdestroyed",
            "explosioncore_midair_jumper",
            "explosioncore_wall_jumper",
            "explosion_shockwave_01",
        ];
        const FLAME_ROOTS: &[&str] = &[
            "flamethrower",
            "flamethrower_blue",
            "flamethrower_crit_red",
            "flamethrower_crit_blue",
            "new_flame",
            "new_flame_crit_red",
            "new_flame_crit_blue",
            "pyro_blast",
            "projectile_fireball",
        ];

        for &pcf_path in PCF_FILES {
            // Skip redundant base `.pcf` when its `*_high.pcf` counterpart already satisfied all roots.
            if pcf_path == "particles/explosion.pcf"
                && EXPLOSION_ROOTS.iter().all(|r| by_name.contains_key(*r))
            {
                continue;
            }
            if pcf_path == "particles/flamethrower.pcf"
                && FLAME_ROOTS.iter().all(|r| by_name.contains_key(*r))
            {
                continue;
            }
            let Some(bytes) = assets.read_file(pcf_path) else {
                continue;
            };
            let Some(doc) = parse_dmx_pcf(&bytes) else {
                continue;
            };
            let mut local_by_name: FxHashMap<String, usize> = FxHashMap::default();
            for (i, e) in doc.elems.iter().enumerate() {
                if e.ty.as_ref() == "DmeParticleSystemDefinition" {
                    local_by_name.insert(e.name.to_ascii_lowercase(), i);
                }
            }
            for &root_name in WANTED_ROOTS {
                if by_name.contains_key(root_name) {
                    continue;
                }
                if let Some(&elem_idx) = local_by_name.get(root_name) {
                    compile_system_recursive(
                        &doc,
                        elem_idx,
                        &mut resolve_vmt,
                        &mut systems,
                        &mut by_name,
                    );
                }
            }
        }

        // Restore untouched vanilla TF2 parameters for `burningplayer_red/blue`, `rockettrail`,
        // `pyro_blast`, & `ExplosionCore_MidAir_Flare` if the local TF2 VPK had an FPS particle
        // reducer mod applied (detected by `max_particles <= 12` or tiny shrunk radius!).
        // All restored systems still use TF2's REAL VTF sprite sheets (`flamethrowerfire102.vtf`,
        // `smokelit.vtf`, `smoke2lit.vtf`, `sc_brightglow_y_nomodel.vmt`).
        ensure_vanilla_burning_player(&mut systems, &mut by_name, &mut resolve_vmt);
        ensure_vanilla_rocket_trail(&mut systems, &mut by_name, &mut resolve_vmt);
        ensure_vanilla_pyro_blast(&mut systems, &mut by_name, &mut resolve_vmt);
        ensure_vanilla_muzzle_flashes(&mut systems, &mut by_name, &mut resolve_vmt);
        ensure_vanilla_bullet_tracers(&mut systems, &mut by_name, &mut resolve_vmt);
        ensure_vanilla_medicgun_beam(&mut systems, &mut by_name, &mut resolve_vmt);
        ensure_vanilla_phlogistinator(&mut systems, &mut by_name, &mut resolve_vmt);

        crate::prof::mark("pcf.load_bank", t0);
        Self {
            textures,
            legacy_fx_tex_ids,
            decal_tex_ids,
            sniperdot_tex_ids,
            burn_tiled_tex_id,
            burn_tiled_meta,
            burn_screen_mask_tex_id,
            materials,
            systems,
            by_name,
        }
    }

    #[inline]
    pub fn find(&self, name_lower: &str) -> Option<usize> {
        self.by_name.get(name_lower).copied()
    }

    fn load_cached(path: &Path, fp: u64) -> Option<Self> {
        let mut r = crate::cache::BinReader::open(
            path,
            b"DFPCF001",
            crate::cache::CACHE_ABI_VERSION,
            fp,
        )?;
        let legacy_fx_tex_ids: [u32; 6] = r.read_pod()?;
        let decal_tex_ids: [u32; 5] = r.read_pod()?;
        let sniperdot_tex_ids: [u32; 2] = r.read_pod()?;
        let burn_tiled_tex_id = r.read_u32()?;
        let burn_tiled_meta = r.read_u32()?;
        let burn_screen_mask_tex_id = r.read_u32()?;

        let textures = r.read_vec(|r| r.read_decoded_vtf())?;
        let sheets: Vec<Arc<VtfSheet>> = r.read_vec(|r| r.read_vtf_sheet().map(Arc::new))?;
        let materials = r.read_vec(|r| {
            let tex_id = r.read_u32()?;
            let sheet_idx = r.read_u32()? as usize;
            let sheet = Arc::clone(sheets.get(sheet_idx)?);
            let is_unlit_generic = r.read_bool()?;
            let additive = r.read_bool()?;
            let addself = r.read_f32()?;
            let overbright = r.read_f32()?;
            let blend_frames = r.read_bool()?;
            let start_fade_size = r.read_f32()?;
            let end_fade_size = r.read_f32()?;
            let max_size = r.read_f32()?;
            let min_size = r.read_f32()?;
            let orientation = r.read_u8()?;
            Some(ParticleMaterial {
                tex_id,
                sheet,
                is_unlit_generic,
                additive,
                addself,
                overbright,
                blend_frames,
                start_fade_size,
                end_fade_size,
                max_size,
                min_size,
                orientation,
            })
        })?;
        let systems = r.read_vec(read_particle_system_def)?;
        let by_name_len = r.read_u32()? as usize;
        let mut by_name = FxHashMap::with_capacity_and_hasher(by_name_len, Default::default());
        for _ in 0..by_name_len {
            let k = r.read_string()?;
            let idx = r.read_usize()?;
            if idx >= systems.len() {
                return None;
            }
            by_name.insert(k, idx);
        }
        if !r.is_eof() {
            return None;
        }
        Some(Self {
            textures,
            legacy_fx_tex_ids,
            decal_tex_ids,
            sniperdot_tex_ids,
            burn_tiled_tex_id,
            burn_tiled_meta,
            burn_screen_mask_tex_id,
            materials,
            systems,
            by_name,
        })
    }

    fn save_cached(&self, path: &Path, fp: u64) {
        let _ = crate::cache::save_atomic(
            path,
            b"DFPCF001",
            crate::cache::CACHE_ABI_VERSION,
            fp,
            |w| {
                w.write_pod(&self.legacy_fx_tex_ids)?;
                w.write_pod(&self.decal_tex_ids)?;
                w.write_pod(&self.sniperdot_tex_ids)?;
                w.write_u32(self.burn_tiled_tex_id)?;
                w.write_u32(self.burn_tiled_meta)?;
                w.write_u32(self.burn_screen_mask_tex_id)?;
                w.write_vec(&self.textures, |w, t| w.write_decoded_vtf(t))?;

                // Deduplicate shared `Arc<VtfSheet>` by pointer identity
                let mut sheet_ptrs: FxHashMap<usize, u32> = FxHashMap::default();
                let mut uniq_sheets: Vec<&VtfSheet> = Vec::new();
                let mut mat_sheet_idx: Vec<u32> = Vec::with_capacity(self.materials.len());
                for m in &self.materials {
                    let ptr = Arc::as_ptr(&m.sheet) as usize;
                    let idx = *sheet_ptrs.entry(ptr).or_insert_with(|| {
                        let i = uniq_sheets.len() as u32;
                        uniq_sheets.push(&m.sheet);
                        i
                    });
                    mat_sheet_idx.push(idx);
                }
                w.write_vec(&uniq_sheets, |w, s| w.write_vtf_sheet(s))?;
                w.write_u32(self.materials.len() as u32)?;
                for (m, &sidx) in self.materials.iter().zip(mat_sheet_idx.iter()) {
                    w.write_u32(m.tex_id)?;
                    w.write_u32(sidx)?;
                    w.write_bool(m.is_unlit_generic)?;
                    w.write_bool(m.additive)?;
                    w.write_f32(m.addself)?;
                    w.write_f32(m.overbright)?;
                    w.write_bool(m.blend_frames)?;
                    w.write_f32(m.start_fade_size)?;
                    w.write_f32(m.end_fade_size)?;
                    w.write_f32(m.max_size)?;
                    w.write_f32(m.min_size)?;
                    w.write_u8(m.orientation)?;
                }
                w.write_vec(&self.systems, write_particle_system_def)?;
                w.write_u32(self.by_name.len() as u32)?;
                for (k, &idx) in &self.by_name {
                    w.write_str(k)?;
                    w.write_usize(idx)?;
                }
                Ok(())
            },
        );
    }
}

fn write_path_params<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    p: &PathParams,
) -> std::io::Result<()> {
    w.write_u8(p.start_cp)?;
    w.write_u8(p.end_cp)?;
    w.write_f32(p.mid_point)?;
    w.write_f32(p.bulge)?;
    w.write_u8(p.bulge_control)
}

fn read_path_params(r: &mut crate::cache::BinReader) -> Option<PathParams> {
    Some(PathParams {
        start_cp: r.read_u8()?,
        end_cp: r.read_u8()?,
        mid_point: r.read_f32()?,
        bulge: r.read_f32()?,
        bulge_control: r.read_u8()?,
    })
}

fn write_particle_system_def<W: std::io::Write>(
    w: &mut crate::cache::BinWriter<W>,
    s: &ParticleSystemDef,
) -> std::io::Result<()> {
    w.write_str(&s.name)?;
    w.write_usize(s.mat_idx)?;
    w.write_usize(s.max_particles)?;
    w.write_f32(s.default_radius)?;
    w.write_f32x3(s.default_color)?;
    w.write_f32(s.default_alpha)?;
    w.write_bool(s.sort_particles)?;
    w.write_vec(&s.emitters, |w, e| match *e {
        EmitterDef::Instantaneous {
            num_to_emit,
            start_time,
        } => {
            w.write_u8(0)?;
            w.write_u32(num_to_emit)?;
            w.write_f32(start_time)
        }
        EmitterDef::Continuous {
            rate,
            start_time,
            duration,
        } => {
            w.write_u8(1)?;
            w.write_f32(rate)?;
            w.write_f32(start_time)?;
            w.write_f32(duration)
        }
    })?;
    w.write_vec(&s.inits, |w, init| match *init {
        InitDef::LifetimeRandom { min, max, exp } => {
            w.write_u8(0)?;
            w.write_f32(min)?;
            w.write_f32(max)?;
            w.write_f32(exp)
        }
        InitDef::LifetimeFromSequence { fps } => {
            w.write_u8(1)?;
            w.write_f32(fps)
        }
        InitDef::RadiusRandom { min, max, exp } => {
            w.write_u8(2)?;
            w.write_f32(min)?;
            w.write_f32(max)?;
            w.write_f32(exp)
        }
        InitDef::ColorRandom { c1, c2 } => {
            w.write_u8(3)?;
            w.write_f32x3(c1)?;
            w.write_f32x3(c2)
        }
        InitDef::AlphaRandom { min, max, exp } => {
            w.write_u8(4)?;
            w.write_f32(min)?;
            w.write_f32(max)?;
            w.write_f32(exp)
        }
        InitDef::RotationRandom {
            initial,
            off_min,
            off_max,
            exp,
        } => {
            w.write_u8(5)?;
            w.write_f32(initial)?;
            w.write_f32(off_min)?;
            w.write_f32(off_max)?;
            w.write_f32(exp)
        }
        InitDef::RotationSpeedRandom {
            constant,
            min,
            max,
            exp,
            randomly_flip,
        } => {
            w.write_u8(6)?;
            w.write_f32(constant)?;
            w.write_f32(min)?;
            w.write_f32(max)?;
            w.write_f32(exp)?;
            w.write_bool(randomly_flip)
        }
        InitDef::RotationYawFlipRandom { flip_pct } => {
            w.write_u8(7)?;
            w.write_f32(flip_pct)
        }
        InitDef::SequenceRandom { min, max } => {
            w.write_u8(8)?;
            w.write_u32(min)?;
            w.write_u32(max)
        }
        InitDef::TrailLengthRandom { min, max, exp } => {
            w.write_u8(9)?;
            w.write_f32(min)?;
            w.write_f32(max)?;
            w.write_f32(exp)
        }
        InitDef::PositionWithinSphere {
            dist_min,
            dist_max,
            dist_bias,
            speed_min,
            speed_max,
            speed_exp,
            local_speed_min,
            local_speed_max,
            local_coords,
        } => {
            w.write_u8(10)?;
            w.write_f32(dist_min)?;
            w.write_f32(dist_max)?;
            w.write_f32x3(dist_bias)?;
            w.write_f32(speed_min)?;
            w.write_f32(speed_max)?;
            w.write_f32(speed_exp)?;
            w.write_f32x3(local_speed_min)?;
            w.write_f32x3(local_speed_max)?;
            w.write_bool(local_coords)
        }
        InitDef::PositionWithinBox { min, max } => {
            w.write_u8(11)?;
            w.write_f32x3(min)?;
            w.write_f32x3(max)
        }
        InitDef::PositionModifyOffset {
            min,
            max,
            local_space,
        } => {
            w.write_u8(12)?;
            w.write_f32x3(min)?;
            w.write_f32x3(max)?;
            w.write_bool(local_space)
        }
        InitDef::AssignTargetCp { start_cp, max_cp } => {
            w.write_u8(13)?;
            w.write_u8(start_cp)?;
            w.write_u8(max_cp)
        }
        InitDef::LifetimeFromCpLifeTime => w.write_u8(14),
        InitDef::RemapInitialScalar {
            start_time,
            end_time,
            in_field,
            in_min,
            in_max,
            out_field,
            out_min,
            out_max,
            scale_initial,
            active_range,
        } => {
            w.write_u8(15)?;
            w.write_f32(start_time)?;
            w.write_f32(end_time)?;
            w.write_i32(in_field)?;
            w.write_f32(in_min)?;
            w.write_f32(in_max)?;
            w.write_i32(out_field)?;
            w.write_f32(out_min)?;
            w.write_f32(out_max)?;
            w.write_bool(scale_initial)?;
            w.write_bool(active_range)
        }
        InitDef::RemapScalarToVector {
            start_time,
            end_time,
            in_field,
            in_min,
            in_max,
            out_field,
            out_min,
            out_max,
            scale_initial,
            local_coords,
        } => {
            w.write_u8(16)?;
            w.write_f32(start_time)?;
            w.write_f32(end_time)?;
            w.write_i32(in_field)?;
            w.write_f32(in_min)?;
            w.write_f32(in_max)?;
            w.write_i32(out_field)?;
            w.write_f32x3(out_min)?;
            w.write_f32x3(out_max)?;
            w.write_bool(scale_initial)?;
            w.write_bool(local_coords)
        }
        InitDef::PositionWithinSphereCp1 {
            dist_min,
            dist_max,
            dist_bias,
            speed_min,
            speed_max,
            speed_exp,
            local_coords,
        } => {
            w.write_u8(17)?;
            w.write_f32(dist_min)?;
            w.write_f32(dist_max)?;
            w.write_f32x3(dist_bias)?;
            w.write_f32(speed_min)?;
            w.write_f32(speed_max)?;
            w.write_f32(speed_exp)?;
            w.write_bool(local_coords)
        }
        InitDef::PositionAlongPathRandom { path, max_dist } => {
            w.write_u8(18)?;
            write_path_params(w, &path)?;
            w.write_f32(max_dist)
        }
        InitDef::MoveBetweenPoints {
            speed_min,
            speed_max,
            end_spread,
            start_offset,
        } => {
            w.write_u8(19)?;
            w.write_f32(speed_min)?;
            w.write_f32(speed_max)?;
            w.write_f32(end_spread)?;
            w.write_f32(start_offset)
        }
        InitDef::PositionOnModel {
            hitbox_scale,
            dir_bias,
            force_inside,
        } => {
            w.write_u8(20)?;
            w.write_f32(hitbox_scale)?;
            w.write_f32x3(dir_bias)?;
            w.write_i32(force_inside)
        }
        InitDef::PositionFromParentParticles {
            vel_scale,
            random_dist,
        } => {
            w.write_u8(21)?;
            w.write_f32(vel_scale)?;
            w.write_bool(random_dist)
        }
        InitDef::RemapInitialDistanceToCpScalar {
            cp,
            dist_min,
            dist_max,
            out_field,
            out_min,
            out_max,
            scale_initial,
            active_range,
        } => {
            w.write_u8(22)?;
            w.write_u8(cp)?;
            w.write_f32(dist_min)?;
            w.write_f32(dist_max)?;
            w.write_i32(out_field)?;
            w.write_f32(out_min)?;
            w.write_f32(out_max)?;
            w.write_bool(scale_initial)?;
            w.write_bool(active_range)
        }
    })?;
    w.write_vec(&s.ops, |w, op| match *op {
        OpDef::MovementBasic { gravity, drag } => {
            w.write_u8(0)?;
            w.write_f32x3(gravity)?;
            w.write_f32(drag)
        }
        OpDef::RadiusScale {
            start_time,
            end_time,
            start_scale,
            end_scale,
            bias,
            ease_in_out,
        } => {
            w.write_u8(1)?;
            w.write_f32(start_time)?;
            w.write_f32(end_time)?;
            w.write_f32(start_scale)?;
            w.write_f32(end_scale)?;
            w.write_f32(bias)?;
            w.write_bool(ease_in_out)
        }
        OpDef::ColorFade {
            target,
            start_time,
            end_time,
            ease_in_out,
        } => {
            w.write_u8(2)?;
            w.write_f32x3(target)?;
            w.write_f32(start_time)?;
            w.write_f32(end_time)?;
            w.write_bool(ease_in_out)
        }
        OpDef::AlphaFadeAndDecay {
            start_alpha,
            end_alpha,
            start_fade_in,
            end_fade_in,
            start_fade_out,
            end_fade_out,
        } => {
            w.write_u8(3)?;
            w.write_f32(start_alpha)?;
            w.write_f32(end_alpha)?;
            w.write_f32(start_fade_in)?;
            w.write_f32(end_fade_in)?;
            w.write_f32(start_fade_out)?;
            w.write_f32(end_fade_out)
        }
        OpDef::AlphaFadeInRandom {
            time_min,
            time_max,
            proportional,
        } => {
            w.write_u8(4)?;
            w.write_f32(time_min)?;
            w.write_f32(time_max)?;
            w.write_bool(proportional)
        }
        OpDef::AlphaFadeOutRandom {
            time_min,
            time_max,
            proportional,
            ease_in_out,
        } => {
            w.write_u8(5)?;
            w.write_f32(time_min)?;
            w.write_f32(time_max)?;
            w.write_bool(proportional)?;
            w.write_bool(ease_in_out)
        }
        OpDef::LifespanDecay => w.write_u8(6),
        OpDef::RotationSpinRoll {
            spin_deg_min,
            spin_deg,
        } => {
            w.write_u8(7)?;
            w.write_f32(spin_deg_min)?;
            w.write_f32(spin_deg)
        }
        OpDef::RotationBasic => w.write_u8(8),
        OpDef::RemapDotProductToScalar {
            in_min,
            in_max,
            out_field,
            out_min,
            out_max,
        } => {
            w.write_u8(9)?;
            w.write_f32(in_min)?;
            w.write_f32(in_max)?;
            w.write_i32(out_field)?;
            w.write_f32(out_min)?;
            w.write_f32(out_max)
        }
        OpDef::OscillateScalar {
            field,
            rate_min,
            rate_max,
            freq_min,
            freq_max,
            proportional,
            start_end_proportional,
            start_time_min,
            start_time_max,
            end_time_min,
            end_time_max,
            osc_mult,
            osc_add,
        } => {
            w.write_u8(10)?;
            w.write_i32(field)?;
            w.write_f32(rate_min)?;
            w.write_f32(rate_max)?;
            w.write_f32(freq_min)?;
            w.write_f32(freq_max)?;
            w.write_bool(proportional)?;
            w.write_bool(start_end_proportional)?;
            w.write_f32(start_time_min)?;
            w.write_f32(start_time_max)?;
            w.write_f32(end_time_min)?;
            w.write_f32(end_time_max)?;
            w.write_f32(osc_mult)?;
            w.write_f32(osc_add)
        }
        OpDef::OscillateVector {
            rate_min,
            rate_max,
            freq_min,
            freq_max,
        } => {
            w.write_u8(11)?;
            w.write_f32x3(rate_min)?;
            w.write_f32x3(rate_max)?;
            w.write_f32x3(freq_min)?;
            w.write_f32x3(freq_max)
        }
        OpDef::MovementLockToCp {
            start_fadeout_min,
            start_fadeout_max,
            end_fadeout_min,
            end_fadeout_max,
            lock_rotation,
        } => {
            w.write_u8(12)?;
            w.write_f32(start_fadeout_min)?;
            w.write_f32(start_fadeout_max)?;
            w.write_f32(end_fadeout_min)?;
            w.write_f32(end_fadeout_max)?;
            w.write_bool(lock_rotation)
        }
        OpDef::MovementLockToCp1 {
            start_fadeout_min,
            start_fadeout_max,
            end_fadeout_min,
            end_fadeout_max,
            lock_rotation,
        } => {
            w.write_u8(13)?;
            w.write_f32(start_fadeout_min)?;
            w.write_f32(start_fadeout_max)?;
            w.write_f32(end_fadeout_min)?;
            w.write_f32(end_fadeout_max)?;
            w.write_bool(lock_rotation)
        }
        OpDef::TwistAroundAxis {
            amount,
            axis,
            local_space,
        } => {
            w.write_u8(14)?;
            w.write_f32(amount)?;
            w.write_f32x3(axis)?;
            w.write_bool(local_space)
        }
        OpDef::ConstrainDistanceToPath {
            path,
            min_dist,
            max_dist0,
            max_dist_mid,
            max_dist1,
            travel_time,
        } => {
            w.write_u8(15)?;
            write_path_params(w, &path)?;
            w.write_f32(min_dist)?;
            w.write_f32(max_dist0)?;
            w.write_f32(max_dist_mid)?;
            w.write_f32(max_dist1)?;
            w.write_f32(travel_time)
        }
        OpDef::RemapScalar {
            in_field,
            in_min,
            in_max,
            out_field,
            out_min,
            out_max,
        } => {
            w.write_u8(16)?;
            w.write_i32(in_field)?;
            w.write_f32(in_min)?;
            w.write_f32(in_max)?;
            w.write_i32(out_field)?;
            w.write_f32(out_min)?;
            w.write_f32(out_max)
        }
        OpDef::MovementFollowCp {
            catch_up_speed,
            lerp_radius_speed,
        } => {
            w.write_u8(17)?;
            w.write_f32(catch_up_speed)?;
            w.write_f32(lerp_radius_speed)
        }
        OpDef::RemapDistanceToCpScalar {
            cp,
            dist_min,
            dist_max,
            out_field,
            out_min,
            out_max,
            scale_initial,
            active_range,
        } => {
            w.write_u8(18)?;
            w.write_u8(cp)?;
            w.write_f32(dist_min)?;
            w.write_f32(dist_max)?;
            w.write_i32(out_field)?;
            w.write_f32(out_min)?;
            w.write_f32(out_max)?;
            w.write_bool(scale_initial)?;
            w.write_bool(active_range)
        }
        OpDef::RemapDistanceToCpVector {
            cp,
            dist_min,
            dist_max,
            out_field,
            out_min,
            out_max,
            active_range,
        } => {
            w.write_u8(19)?;
            w.write_u8(cp)?;
            w.write_f32(dist_min)?;
            w.write_f32(dist_max)?;
            w.write_i32(out_field)?;
            w.write_f32x3(out_min)?;
            w.write_f32x3(out_max)?;
            w.write_bool(active_range)
        }
        OpDef::MovementLockToBone {
            fade_start,
            fade_end,
        } => {
            w.write_u8(20)?;
            w.write_f32(fade_start)?;
            w.write_f32(fade_end)
        }
        OpDef::FloorTraceClamp { cp_offset_z } => {
            w.write_u8(21)?;
            w.write_f32(cp_offset_z)
        }
    })?;
    w.write_vec(&s.renderers, |w, rd| match *rd {
        RenderDef::AnimatedSprites {
            anim_rate,
            use_fps,
            fit_lifetime,
            orientation_type,
        } => {
            w.write_u8(0)?;
            w.write_f32(anim_rate)?;
            w.write_bool(use_fps)?;
            w.write_bool(fit_lifetime)?;
            w.write_u8(orientation_type)
        }
        RenderDef::SpriteTrail {
            min_length,
            max_length,
            length_fade_in,
        } => {
            w.write_u8(1)?;
            w.write_f32(min_length)?;
            w.write_f32(max_length)?;
            w.write_f32(length_fade_in)
        }
    })?;
    w.write_bool(s.has_collision)?;
    w.write_f32(s.collision_bounce)?;
    w.write_vec(&s.children, |w, &(idx, delay)| {
        w.write_usize(idx)?;
        w.write_f32(delay)
    })
}

fn read_particle_system_def(r: &mut crate::cache::BinReader) -> Option<ParticleSystemDef> {
    let name = r.read_string()?;
    let mat_idx = r.read_usize()?;
    let max_particles = r.read_usize()?;
    let default_radius = r.read_f32()?;
    let default_color = r.read_f32x3()?;
    let default_alpha = r.read_f32()?;
    let sort_particles = r.read_bool()?;
    let emitters = r.read_vec(|r| match r.read_u8()? {
        0 => Some(EmitterDef::Instantaneous {
            num_to_emit: r.read_u32()?,
            start_time: r.read_f32()?,
        }),
        1 => Some(EmitterDef::Continuous {
            rate: r.read_f32()?,
            start_time: r.read_f32()?,
            duration: r.read_f32()?,
        }),
        _ => None,
    })?;
    let inits = r.read_vec(|r| match r.read_u8()? {
        0 => Some(InitDef::LifetimeRandom {
            min: r.read_f32()?,
            max: r.read_f32()?,
            exp: r.read_f32()?,
        }),
        1 => Some(InitDef::LifetimeFromSequence { fps: r.read_f32()? }),
        2 => Some(InitDef::RadiusRandom {
            min: r.read_f32()?,
            max: r.read_f32()?,
            exp: r.read_f32()?,
        }),
        3 => Some(InitDef::ColorRandom {
            c1: r.read_f32x3()?,
            c2: r.read_f32x3()?,
        }),
        4 => Some(InitDef::AlphaRandom {
            min: r.read_f32()?,
            max: r.read_f32()?,
            exp: r.read_f32()?,
        }),
        5 => Some(InitDef::RotationRandom {
            initial: r.read_f32()?,
            off_min: r.read_f32()?,
            off_max: r.read_f32()?,
            exp: r.read_f32()?,
        }),
        6 => Some(InitDef::RotationSpeedRandom {
            constant: r.read_f32()?,
            min: r.read_f32()?,
            max: r.read_f32()?,
            exp: r.read_f32()?,
            randomly_flip: r.read_bool()?,
        }),
        7 => Some(InitDef::RotationYawFlipRandom {
            flip_pct: r.read_f32()?,
        }),
        8 => Some(InitDef::SequenceRandom {
            min: r.read_u32()?,
            max: r.read_u32()?,
        }),
        9 => Some(InitDef::TrailLengthRandom {
            min: r.read_f32()?,
            max: r.read_f32()?,
            exp: r.read_f32()?,
        }),
        10 => Some(InitDef::PositionWithinSphere {
            dist_min: r.read_f32()?,
            dist_max: r.read_f32()?,
            dist_bias: r.read_f32x3()?,
            speed_min: r.read_f32()?,
            speed_max: r.read_f32()?,
            speed_exp: r.read_f32()?,
            local_speed_min: r.read_f32x3()?,
            local_speed_max: r.read_f32x3()?,
            local_coords: r.read_bool()?,
        }),
        11 => Some(InitDef::PositionWithinBox {
            min: r.read_f32x3()?,
            max: r.read_f32x3()?,
        }),
        12 => Some(InitDef::PositionModifyOffset {
            min: r.read_f32x3()?,
            max: r.read_f32x3()?,
            local_space: r.read_bool()?,
        }),
        13 => Some(InitDef::AssignTargetCp {
            start_cp: r.read_u8()?,
            max_cp: r.read_u8()?,
        }),
        14 => Some(InitDef::LifetimeFromCpLifeTime),
        15 => Some(InitDef::RemapInitialScalar {
            start_time: r.read_f32()?,
            end_time: r.read_f32()?,
            in_field: r.read_i32()?,
            in_min: r.read_f32()?,
            in_max: r.read_f32()?,
            out_field: r.read_i32()?,
            out_min: r.read_f32()?,
            out_max: r.read_f32()?,
            scale_initial: r.read_bool()?,
            active_range: r.read_bool()?,
        }),
        16 => Some(InitDef::RemapScalarToVector {
            start_time: r.read_f32()?,
            end_time: r.read_f32()?,
            in_field: r.read_i32()?,
            in_min: r.read_f32()?,
            in_max: r.read_f32()?,
            out_field: r.read_i32()?,
            out_min: r.read_f32x3()?,
            out_max: r.read_f32x3()?,
            scale_initial: r.read_bool()?,
            local_coords: r.read_bool()?,
        }),
        17 => Some(InitDef::PositionWithinSphereCp1 {
            dist_min: r.read_f32()?,
            dist_max: r.read_f32()?,
            dist_bias: r.read_f32x3()?,
            speed_min: r.read_f32()?,
            speed_max: r.read_f32()?,
            speed_exp: r.read_f32()?,
            local_coords: r.read_bool()?,
        }),
        18 => Some(InitDef::PositionAlongPathRandom {
            path: read_path_params(r)?,
            max_dist: r.read_f32()?,
        }),
        19 => Some(InitDef::MoveBetweenPoints {
            speed_min: r.read_f32()?,
            speed_max: r.read_f32()?,
            end_spread: r.read_f32()?,
            start_offset: r.read_f32()?,
        }),
        20 => Some(InitDef::PositionOnModel {
            hitbox_scale: r.read_f32()?,
            dir_bias: r.read_f32x3()?,
            force_inside: r.read_i32()?,
        }),
        21 => Some(InitDef::PositionFromParentParticles {
            vel_scale: r.read_f32()?,
            random_dist: r.read_bool()?,
        }),
        22 => Some(InitDef::RemapInitialDistanceToCpScalar {
            cp: r.read_u8()?,
            dist_min: r.read_f32()?,
            dist_max: r.read_f32()?,
            out_field: r.read_i32()?,
            out_min: r.read_f32()?,
            out_max: r.read_f32()?,
            scale_initial: r.read_bool()?,
            active_range: r.read_bool()?,
        }),
        _ => None,
    })?;
    let ops = r.read_vec(|r| match r.read_u8()? {
        0 => Some(OpDef::MovementBasic {
            gravity: r.read_f32x3()?,
            drag: r.read_f32()?,
        }),
        1 => Some(OpDef::RadiusScale {
            start_time: r.read_f32()?,
            end_time: r.read_f32()?,
            start_scale: r.read_f32()?,
            end_scale: r.read_f32()?,
            bias: r.read_f32()?,
            ease_in_out: r.read_bool()?,
        }),
        2 => Some(OpDef::ColorFade {
            target: r.read_f32x3()?,
            start_time: r.read_f32()?,
            end_time: r.read_f32()?,
            ease_in_out: r.read_bool()?,
        }),
        3 => Some(OpDef::AlphaFadeAndDecay {
            start_alpha: r.read_f32()?,
            end_alpha: r.read_f32()?,
            start_fade_in: r.read_f32()?,
            end_fade_in: r.read_f32()?,
            start_fade_out: r.read_f32()?,
            end_fade_out: r.read_f32()?,
        }),
        4 => Some(OpDef::AlphaFadeInRandom {
            time_min: r.read_f32()?,
            time_max: r.read_f32()?,
            proportional: r.read_bool()?,
        }),
        5 => Some(OpDef::AlphaFadeOutRandom {
            time_min: r.read_f32()?,
            time_max: r.read_f32()?,
            proportional: r.read_bool()?,
            ease_in_out: r.read_bool()?,
        }),
        6 => Some(OpDef::LifespanDecay),
        7 => Some(OpDef::RotationSpinRoll {
            spin_deg_min: r.read_f32()?,
            spin_deg: r.read_f32()?,
        }),
        8 => Some(OpDef::RotationBasic),
        9 => Some(OpDef::RemapDotProductToScalar {
            in_min: r.read_f32()?,
            in_max: r.read_f32()?,
            out_field: r.read_i32()?,
            out_min: r.read_f32()?,
            out_max: r.read_f32()?,
        }),
        10 => Some(OpDef::OscillateScalar {
            field: r.read_i32()?,
            rate_min: r.read_f32()?,
            rate_max: r.read_f32()?,
            freq_min: r.read_f32()?,
            freq_max: r.read_f32()?,
            proportional: r.read_bool()?,
            start_end_proportional: r.read_bool()?,
            start_time_min: r.read_f32()?,
            start_time_max: r.read_f32()?,
            end_time_min: r.read_f32()?,
            end_time_max: r.read_f32()?,
            osc_mult: r.read_f32()?,
            osc_add: r.read_f32()?,
        }),
        11 => Some(OpDef::OscillateVector {
            rate_min: r.read_f32x3()?,
            rate_max: r.read_f32x3()?,
            freq_min: r.read_f32x3()?,
            freq_max: r.read_f32x3()?,
        }),
        12 => Some(OpDef::MovementLockToCp {
            start_fadeout_min: r.read_f32()?,
            start_fadeout_max: r.read_f32()?,
            end_fadeout_min: r.read_f32()?,
            end_fadeout_max: r.read_f32()?,
            lock_rotation: r.read_bool()?,
        }),
        13 => Some(OpDef::MovementLockToCp1 {
            start_fadeout_min: r.read_f32()?,
            start_fadeout_max: r.read_f32()?,
            end_fadeout_min: r.read_f32()?,
            end_fadeout_max: r.read_f32()?,
            lock_rotation: r.read_bool()?,
        }),
        14 => Some(OpDef::TwistAroundAxis {
            amount: r.read_f32()?,
            axis: r.read_f32x3()?,
            local_space: r.read_bool()?,
        }),
        15 => Some(OpDef::ConstrainDistanceToPath {
            path: read_path_params(r)?,
            min_dist: r.read_f32()?,
            max_dist0: r.read_f32()?,
            max_dist_mid: r.read_f32()?,
            max_dist1: r.read_f32()?,
            travel_time: r.read_f32()?,
        }),
        16 => Some(OpDef::RemapScalar {
            in_field: r.read_i32()?,
            in_min: r.read_f32()?,
            in_max: r.read_f32()?,
            out_field: r.read_i32()?,
            out_min: r.read_f32()?,
            out_max: r.read_f32()?,
        }),
        17 => Some(OpDef::MovementFollowCp {
            catch_up_speed: r.read_f32()?,
            lerp_radius_speed: r.read_f32()?,
        }),
        18 => Some(OpDef::RemapDistanceToCpScalar {
            cp: r.read_u8()?,
            dist_min: r.read_f32()?,
            dist_max: r.read_f32()?,
            out_field: r.read_i32()?,
            out_min: r.read_f32()?,
            out_max: r.read_f32()?,
            scale_initial: r.read_bool()?,
            active_range: r.read_bool()?,
        }),
        19 => Some(OpDef::RemapDistanceToCpVector {
            cp: r.read_u8()?,
            dist_min: r.read_f32()?,
            dist_max: r.read_f32()?,
            out_field: r.read_i32()?,
            out_min: r.read_f32x3()?,
            out_max: r.read_f32x3()?,
            active_range: r.read_bool()?,
        }),
        20 => Some(OpDef::MovementLockToBone {
            fade_start: r.read_f32()?,
            fade_end: r.read_f32()?,
        }),
        21 => Some(OpDef::FloorTraceClamp {
            cp_offset_z: r.read_f32()?,
        }),
        _ => None,
    })?;
    let renderers = r.read_vec(|r| match r.read_u8()? {
        0 => Some(RenderDef::AnimatedSprites {
            anim_rate: r.read_f32()?,
            use_fps: r.read_bool()?,
            fit_lifetime: r.read_bool()?,
            orientation_type: r.read_u8()?,
        }),
        1 => Some(RenderDef::SpriteTrail {
            min_length: r.read_f32()?,
            max_length: r.read_f32()?,
            length_fade_in: r.read_f32()?,
        }),
        _ => None,
    })?;
    let has_collision = r.read_bool()?;
    let collision_bounce = r.read_f32()?;
    let children = r.read_vec(|r| Some((r.read_usize()?, r.read_f32()?)))?;
    Some(ParticleSystemDef {
        name,
        mat_idx,
        max_particles,
        default_radius,
        default_color,
        default_alpha,
        sort_particles,
        emitters,
        inits,
        ops,
        renderers,
        has_collision,
        collision_bounce,
        children,
    })
}

fn compile_system_recursive<F: FnMut(&str) -> usize>(
    elems: &DmxDoc<'_>,
    elem_idx: usize,
    resolve_vmt: &mut F,
    out_systems: &mut Vec<ParticleSystemDef>,
    by_name: &mut FxHashMap<String, usize>,
) -> usize {
    let e = elems.get(elem_idx).unwrap();
    let key = e.name.to_ascii_lowercase();
    if let Some(&existing) = by_name.get(&key) {
        return existing;
    }

    // Reserve slot before recursing to guard against any cyclic references
    let sys_idx = out_systems.len();
    by_name.insert(key, sys_idx);

    let mat_idx = e.get_str("material").map(&mut *resolve_vmt).unwrap_or(0);
    let max_particles = e.get_i32("max_particles", 64).clamp(0, 512) as usize;
    let default_radius = e.get_f32("radius", 5.0).max(0.05);
    let col = e.get_color("color", [255, 255, 255, 255]);
    let default_color = [
        col[0] as f32 / 255.0,
        col[1] as f32 / 255.0,
        col[2] as f32 / 255.0,
    ];
    let default_alpha = col[3] as f32 / 255.0;
    let sort_particles = e.get_bool("Sort particles", true);

    let mut emitters = Vec::new();
    for &idx in e.get_elem_array("emitters") {
        if let Some(op) = elems.get(idx as usize) {
            let fn_name = op.get_str("functionName").unwrap_or(&op.name);
            match fn_name {
                "emit_instantaneously" => {
                    let num = op.get_i32("num_to_emit", 10).max(0) as u32;
                    let start = op.get_f32("emission_start_time", 0.0);
                    emitters.push(EmitterDef::Instantaneous {
                        num_to_emit: num,
                        start_time: start,
                    });
                }
                "emit_continuously" => {
                    let rate = op.get_f32("emission_rate", 10.0).max(0.0);
                    let start = op.get_f32("emission_start_time", 0.0);
                    let dur = op.get_f32("emission_duration", 0.0);
                    emitters.push(EmitterDef::Continuous {
                        rate,
                        start_time: start,
                        duration: dur,
                    });
                }
                _ => {}
            }
        }
    }

    let mut inits = Vec::new();
    for &idx in e.get_elem_array("initializers") {
        if let Some(op) = elems.get(idx as usize) {
            let fn_name = op.get_str("functionName").unwrap_or(&op.name);
            match fn_name {
                "Lifetime Random" | "lifetime_random" => {
                    inits.push(InitDef::LifetimeRandom {
                        min: op.get_f32("lifetime_min", 0.0),
                        max: op.get_f32("lifetime_max", 1.0),
                        exp: op.get_f32("lifetime_random_exponent", 1.0),
                    });
                }
                "lifetime from sequence" | "Lifetime From Sequence" => {
                    inits.push(InitDef::LifetimeFromSequence {
                        fps: op.get_f32("Frames Per Second", 30.0).max(1.0),
                    });
                }
                "Radius Random" | "radius_random" => {
                    inits.push(InitDef::RadiusRandom {
                        min: op.get_f32("radius_min", 1.0),
                        max: op.get_f32("radius_max", 1.0),
                        exp: op.get_f32("radius_random_exponent", 1.0),
                    });
                }
                "Color Random" | "color_random" => {
                    let c1 = op.get_color("color1", [255, 255, 255, 255]);
                    let c2 = op.get_color("color2", [255, 255, 255, 255]);
                    inits.push(InitDef::ColorRandom {
                        c1: [c1[0] as f32 / 255.0, c1[1] as f32 / 255.0, c1[2] as f32 / 255.0],
                        c2: [c2[0] as f32 / 255.0, c2[1] as f32 / 255.0, c2[2] as f32 / 255.0],
                    });
                }
                "Alpha Random" | "alpha_random" => {
                    inits.push(InitDef::AlphaRandom {
                        min: op.get_i32("alpha_min", 255).clamp(0, 255) as f32 / 255.0,
                        max: op.get_i32("alpha_max", 255).clamp(0, 255) as f32 / 255.0,
                        exp: op.get_f32("alpha_random_exponent", 1.0),
                    });
                }
                "Rotation Random" | "rotation_random" => {
                    inits.push(InitDef::RotationRandom {
                        initial: op.get_f32("rotation_initial", 0.0),
                        off_min: op.get_f32("rotation_offset_min", 0.0),
                        off_max: op.get_f32("rotation_offset_max", 360.0),
                        exp: op.get_f32("rotation_random_exponent", 1.0),
                    });
                }
                "Rotation Speed Random" | "rotation_speed_random" => {
                    inits.push(InitDef::RotationSpeedRandom {
                        constant: op.get_f32("rotation_speed_constant", 0.0),
                        min: op.get_f32("rotation_speed_random_min", 0.0),
                        max: op.get_f32("rotation_speed_random_max", 360.0),
                        exp: op.get_f32("rotation_speed_random_exponent", 1.0),
                        randomly_flip: op.get_bool("randomly_flip_direction", true),
                    });
                }
                "Rotation Yaw Flip Random" => {
                    inits.push(InitDef::RotationYawFlipRandom {
                        flip_pct: op.get_f32("Flip Percentage", 0.5),
                    });
                }
                "Sequence Random" | "sequence_random" => {
                    inits.push(InitDef::SequenceRandom {
                        min: op.get_i32("sequence_min", 0).max(0) as u32,
                        max: op.get_i32("sequence_max", 0).max(0) as u32,
                    });
                }
                "Trail Length Random" | "trail_length_random" => {
                    inits.push(InitDef::TrailLengthRandom {
                        min: op.get_f32("length_min", 0.1),
                        max: op.get_f32("length_max", 0.1),
                        exp: op.get_f32("length_random_exponent", 1.0),
                    });
                }
                "Position Within Sphere Random" | "create_within_sphere" => {
                    let cp_num = op.get_i32("control_point_number", 0);
                    if cp_num == 1 {
                        inits.push(InitDef::PositionWithinSphereCp1 {
                            dist_min: op.get_f32("distance_min", 0.0),
                            dist_max: op.get_f32("distance_max", 0.0),
                            dist_bias: op.get_vec3("distance_bias", [1.0, 1.0, 1.0]),
                            speed_min: op.get_f32("speed_min", 0.0),
                            speed_max: op.get_f32("speed_max", 0.0),
                            speed_exp: op.get_f32("speed_random_exponent", 1.0),
                            local_coords: op.get_bool("bias in local system", false),
                        });
                    } else {
                        inits.push(InitDef::PositionWithinSphere {
                            dist_min: op.get_f32("distance_min", 0.0),
                            dist_max: op.get_f32("distance_max", 0.0),
                            dist_bias: op.get_vec3("distance_bias", [1.0, 1.0, 1.0]),
                            speed_min: op.get_f32("speed_min", 0.0),
                            speed_max: op.get_f32("speed_max", 0.0),
                            speed_exp: op.get_f32("speed_random_exponent", 1.0),
                            local_speed_min: op
                                .get_vec3("speed_in_local_coordinate_system_min", [0.0; 3]),
                            local_speed_max: op
                                .get_vec3("speed_in_local_coordinate_system_max", [0.0; 3]),
                            local_coords: op.get_bool("bias in local system", false),
                        });
                    }
                }
                "Position Along Path Random" | "random position along path" => {
                    inits.push(InitDef::PositionAlongPathRandom {
                        path: PathParams {
                            start_cp: op.get_i32("start control point number", 0).clamp(0, 1) as u8,
                            end_cp: op.get_i32("end control point number", 1).clamp(0, 1) as u8,
                            mid_point: op.get_f32("mid point position", 0.5),
                            bulge: op.get_f32("bulge", 0.0),
                            bulge_control: op
                                .get_i32(
                                    "bulge control 0=random 1=orientation of start pnt 2=orientation of end point",
                                    0,
                                )
                                .clamp(0, 2) as u8,
                        },
                        max_dist: op.get_f32("maximum distance", 0.0),
                    });
                }
                "Move Particles Between 2 Control Points"
                | "move particles between 2 control points" => {
                    inits.push(InitDef::MoveBetweenPoints {
                        speed_min: op.get_f32("minimum speed", 5000.0),
                        speed_max: op.get_f32("maximum speed", 5000.0),
                        end_spread: op.get_f32("end spread", 0.0),
                        start_offset: op.get_f32("start offset", 0.0),
                    });
                }
                "Position Within Box Random" | "create_within_box" => {
                    inits.push(InitDef::PositionWithinBox {
                        min: op.get_vec3("min", [0.0; 3]),
                        max: op.get_vec3("max", [0.0; 3]),
                    });
                }
                "Position Modify Offset Random" => {
                    inits.push(InitDef::PositionModifyOffset {
                        min: op.get_vec3("offset min", [0.0; 3]),
                        max: op.get_vec3("offset max", [0.0; 3]),
                        local_space: op.get_bool("offset in local space 0/1", false),
                    });
                }
                "Position on Model Random" | "random position on model" => {
                    inits.push(InitDef::PositionOnModel {
                        hitbox_scale: op.get_f32("hitbox scale", 1.0).clamp(0.1, 4.0),
                        dir_bias: op.get_vec3("direction bias", [0.0; 3]),
                        force_inside: op.get_i32("force to be inside model", 0),
                    });
                }
                "Position From Parent Particles" | "create from parent particles" => {
                    inits.push(InitDef::PositionFromParentParticles {
                        vel_scale: op.get_f32("Inherited Velocity Scale", 0.0),
                        random_dist: op.get_bool("Random Parent Particle Distribution", false),
                    });
                }
                "Remap Initial Distance to Control Point to Scalar" => {
                    inits.push(InitDef::RemapInitialDistanceToCpScalar {
                        cp: op.get_i32("control point", 0).clamp(0, 30) as u8,
                        dist_min: op.get_f32("distance minimum", 0.0),
                        dist_max: op.get_f32("distance maximum", 128.0),
                        out_field: op.get_i32("output field", 3),
                        out_min: op.get_f32("output minimum", 0.0),
                        out_max: op.get_f32("output maximum", 1.0),
                        scale_initial: op.get_bool("output is scalar of initial random range", false),
                        active_range: op.get_bool("only active within specified distance", false),
                    });
                }
                "Assign target CP" => {
                    inits.push(InitDef::AssignTargetCp {
                        start_cp: op.get_i32("starting control point", 0).clamp(0, 30) as u8,
                        max_cp: op.get_i32("maximum end control point", 30).clamp(0, 30) as u8,
                    });
                }
                "Lifetime From Control Point Life Time" => {
                    inits.push(InitDef::LifetimeFromCpLifeTime);
                }
                "Remap Initial Scalar" | "remap initial scalar" => {
                    inits.push(InitDef::RemapInitialScalar {
                        start_time: op.get_f32("emitter lifetime start time (seconds)", -1.0),
                        end_time: op.get_f32("emitter lifetime end time (seconds)", -1.0),
                        in_field: op.get_i32("input field", 8),
                        in_min: op.get_f32("input minimum", 0.0),
                        in_max: op.get_f32("input maximum", 1.0),
                        out_field: op.get_i32("output field", 3),
                        out_min: op.get_f32("output minimum", 0.0),
                        out_max: op.get_f32("output maximum", 1.0),
                        scale_initial: op.get_bool("output is scalar of initial random range", false),
                        active_range: op.get_bool("only active within specified input range", false),
                    });
                }
                "Remap Scalar to Vector" | "remap scalar to vector" => {
                    inits.push(InitDef::RemapScalarToVector {
                        start_time: op.get_f32("emitter lifetime start time (seconds)", -1.0),
                        end_time: op.get_f32("emitter lifetime end time (seconds)", -1.0),
                        in_field: op.get_i32("input field", 8),
                        in_min: op.get_f32("input minimum", 0.0),
                        in_max: op.get_f32("input maximum", 1.0),
                        out_field: op.get_i32("output field", 0),
                        out_min: op.get_vec3("output minimum", [0.0; 3]),
                        out_max: op.get_vec3("output maximum", [1.0; 3]),
                        scale_initial: op.get_bool("output is scalar of initial random range", false),
                        local_coords: op.get_bool("use local system", true),
                    });
                }
                _ => {}
            }
        }
    }

    let mut ops = Vec::new();
    for &idx in e.get_elem_array("operators") {
        if let Some(op) = elems.get(idx as usize) {
            let fn_name = op.get_str("functionName").unwrap_or(&op.name);
            match fn_name {
                "Movement Basic" | "basic_movement" => {
                    ops.push(OpDef::MovementBasic {
                        gravity: op.get_vec3("gravity", [0.0; 3]),
                        drag: op.get_f32("drag", 0.0),
                    });
                }
                "Radius Scale" | "radius_scale" => {
                    ops.push(OpDef::RadiusScale {
                        start_time: op.get_f32("start_time", 0.0),
                        end_time: op.get_f32("end_time", 1.0),
                        start_scale: op.get_f32("radius_start_scale", 1.0),
                        end_scale: op.get_f32("radius_end_scale", 1.0),
                        bias: op.get_f32("scale_bias", 0.5),
                        ease_in_out: op.get_bool("ease_in_and_out", false),
                    });
                }
                "Color Fade" | "color_fade" => {
                    let c = op.get_color("color_fade", [255, 255, 255, 255]);
                    ops.push(OpDef::ColorFade {
                        target: [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0],
                        start_time: op.get_f32("fade_start_time", 0.0),
                        end_time: op.get_f32("fade_end_time", 1.0),
                        ease_in_out: op.get_bool("ease_in_and_out", true),
                    });
                }
                "Alpha Fade and Decay" | "alpha_fade" => {
                    ops.push(OpDef::AlphaFadeAndDecay {
                        start_alpha: op.get_f32("start_alpha", 1.0),
                        end_alpha: op.get_f32("end_alpha", 0.0),
                        start_fade_in: op.get_f32("start_fade_in_time", 0.0),
                        end_fade_in: op.get_f32("end_fade_in_time", 0.5),
                        start_fade_out: op.get_f32("start_fade_out_time", 0.5),
                        end_fade_out: op.get_f32("end_fade_out_time", 1.0),
                    });
                }
                "Alpha Fade In Random" => {
                    ops.push(OpDef::AlphaFadeInRandom {
                        time_min: op.get_f32("fade in time min", 0.25),
                        time_max: op.get_f32("fade in time max", 0.25),
                        proportional: op.get_bool("proportional 0/1", true),
                    });
                }
                "Alpha Fade Out Random" => {
                    ops.push(OpDef::AlphaFadeOutRandom {
                        time_min: op.get_f32("fade out time min", 0.25),
                        time_max: op.get_f32("fade out time max", 0.25),
                        proportional: op.get_bool("proportional 0/1", true),
                        ease_in_out: op.get_bool("ease in and out", true),
                    });
                }
                "Lifespan Decay" | "lifespan_decay" => {
                    ops.push(OpDef::LifespanDecay);
                }
                "Rotation Spin Roll" | "rotation_spin" => {
                    ops.push(OpDef::RotationSpinRoll {
                        spin_deg_min: op.get_i32("spin_rate_min", 0) as f32,
                        spin_deg: op.get_i32("spin_rate_degrees", 0) as f32,
                    });
                }
                "Rotation Basic" | "rotation_movement" => {
                    ops.push(OpDef::RotationBasic);
                }
                "Remap Dot Product to Scalar" => {
                    ops.push(OpDef::RemapDotProductToScalar {
                        in_min: op.get_f32("input minimum (-1 to 1)", 0.0),
                        in_max: op.get_f32("input maximum (-1 to 1)", 1.0),
                        out_field: op.get_i32("output field", 3),
                        out_min: op.get_f32("output minimum", 0.0),
                        out_max: op.get_f32("output maximum", 1.0),
                    });
                }
                "Oscillate Scalar" | "oscillate_scalar" => {
                    ops.push(OpDef::OscillateScalar {
                        field: op.get_i32("oscillation field", 7),
                        rate_min: op.get_f32("oscillation rate min", 0.0),
                        rate_max: op.get_f32("oscillation rate max", 0.0),
                        freq_min: op.get_f32("oscillation frequency min", 1.0),
                        freq_max: op.get_f32("oscillation frequency max", 1.0),
                        proportional: op.get_bool("proportional 0/1", true),
                        start_end_proportional: op.get_bool("start/end proportional", true),
                        start_time_min: op.get_f32("start time min", 0.0),
                        start_time_max: op.get_f32("start time max", 0.0),
                        end_time_min: op.get_f32("end time min", 1.0),
                        end_time_max: op.get_f32("end time max", 1.0),
                        osc_mult: op.get_f32("oscillation multiplier", 2.0),
                        osc_add: op.get_f32("oscillation start phase", 0.5),
                    });
                }
                "Oscillate Vector" => {
                    ops.push(OpDef::OscillateVector {
                        rate_min: op.get_vec3("oscillation rate min", [0.0; 3]),
                        rate_max: op.get_vec3("oscillation rate max", [0.0; 3]),
                        freq_min: op.get_vec3("oscillation frequency min", [1.0; 3]),
                        freq_max: op.get_vec3("oscillation frequency max", [1.0; 3]),
                    });
                }
                "Movement Lock to Control Point" => {
                    let cp_num = op.get_i32("control_point_number", 0);
                    let start_fadeout_min = op.get_f32("start_fadeout_min", 1.0);
                    let start_fadeout_max = op.get_f32("start_fadeout_max", 1.0);
                    let end_fadeout_min = op.get_f32("end_fadeout_min", 1.0);
                    let end_fadeout_max = op.get_f32("end_fadeout_max", 1.0);
                    let lock_rotation = op.get_bool("lock rotation", false);
                    if cp_num == 1 {
                        ops.push(OpDef::MovementLockToCp1 {
                            start_fadeout_min,
                            start_fadeout_max,
                            end_fadeout_min,
                            end_fadeout_max,
                            lock_rotation,
                        });
                    } else {
                        ops.push(OpDef::MovementLockToCp {
                            start_fadeout_min,
                            start_fadeout_max,
                            end_fadeout_min,
                            end_fadeout_max,
                            lock_rotation,
                        });
                    }
                }
                "Movement Lock to Bone" | "lock to bone" => {
                    ops.push(OpDef::MovementLockToBone {
                        fade_start: op.get_f32("lifetime fade start", 0.0),
                        fade_end: op.get_f32("lifetime fade end", 0.0),
                    });
                }
                "Remap Scalar" | "remap scalar" => {
                    ops.push(OpDef::RemapScalar {
                        in_field: op.get_i32("input field", 3),
                        in_min: op.get_f32("input minimum", 0.0),
                        in_max: op.get_f32("input maximum", 1.0),
                        out_field: op.get_i32("output field", 10),
                        out_min: op.get_f32("output minimum", 0.0),
                        out_max: op.get_f32("output maximum", 1.0),
                    });
                }
                "Movement Follow CP" => {
                    ops.push(OpDef::MovementFollowCp {
                        catch_up_speed: op.get_f32("catch up speed", 100.0),
                        lerp_radius_speed: op.get_f32("lerp to CP radius speed", 0.0),
                    });
                }
                "Remap Distance to Control Point to Scalar" => {
                    ops.push(OpDef::RemapDistanceToCpScalar {
                        cp: op.get_i32("control point", 0).clamp(0, 30) as u8,
                        dist_min: op.get_f32("distance minimum", 0.0),
                        dist_max: op.get_f32("distance maximum", 128.0),
                        out_field: op.get_i32("output field", 3),
                        out_min: op.get_f32("output minimum", 0.0),
                        out_max: op.get_f32("output maximum", 1.0),
                        scale_initial: op.get_bool("output is scalar of initial random range", false),
                        active_range: op.get_bool("only active within specified distance", false),
                    });
                }
                "Remap Distance to Control Point to Vector" => {
                    ops.push(OpDef::RemapDistanceToCpVector {
                        cp: op.get_i32("control point", 0).clamp(0, 30) as u8,
                        dist_min: op.get_f32("distance minimum", 0.0),
                        dist_max: op.get_f32("distance maximum", 128.0),
                        out_field: op.get_i32("output field", 6),
                        out_min: op.get_vec3("output minimum", [0.0; 3]),
                        out_max: op.get_vec3("output maximum", [1.0; 3]),
                        active_range: op.get_bool("only active within specified distance", false),
                    });
                }
                _ => {}
            }
        }
    }

    for &idx in e.get_elem_array("forces") {
        if let Some(op) = elems.get(idx as usize) {
            let fn_name = op.get_str("functionName").unwrap_or(&op.name);
            if fn_name == "twist around axis" {
                ops.push(OpDef::TwistAroundAxis {
                    amount: op.get_f32("amount of force", 0.0),
                    axis: op.get_vec3("twist axis", [0.0, 0.0, 1.0]),
                    local_space: op.get_bool("object local space axis 0/1", false),
                });
            }
        }
    }

    let mut has_collision = false;
    let mut collision_bounce = 0.2f32;
    let has_floor_gravity = ops
        .iter()
        .any(|o| matches!(o, OpDef::MovementBasic { gravity, .. } if gravity[2] < -5000.0));
    for &idx in e.get_elem_array("constraints") {
        if let Some(op) = elems.get(idx as usize) {
            let fn_name = op.get_str("functionName").unwrap_or(&op.name);
            if fn_name == "Collision via traces" {
                let mode = op.get_i32("collision mode", 0);
                let bounce = op.get_f32("amount of bounce", 0.0);
                let slide = op.get_f32("amount of slide", 0.0);
                let cp_ofs = op.get_vec3("control point offset for fast collisions", [0.0; 3]);
                if mode == 1 && bounce == 0.0 && slide == 0.0 && has_floor_gravity {
                    ops.push(OpDef::FloorTraceClamp {
                        cp_offset_z: cp_ofs[2].max(32.0),
                    });
                } else {
                    has_collision = true;
                    collision_bounce = bounce;
                }
            } else if fn_name == "Constrain distance to path between two control points" {
                ops.push(OpDef::ConstrainDistanceToPath {
                    path: PathParams {
                        start_cp: op.get_i32("start control point number", 0).clamp(0, 1) as u8,
                        end_cp: op.get_i32("end control point number", 0).clamp(0, 1) as u8,
                        mid_point: op.get_f32("mid point position", 0.5),
                        bulge: op.get_f32("random bulge", 0.0),
                        bulge_control: op
                            .get_i32(
                                "bulge control 0=random 1=orientation of start pnt 2=orientation of end point",
                                0,
                            )
                            .clamp(0, 2) as u8,
                    },
                    min_dist: op.get_f32("minimum distance", 0.0),
                    max_dist0: op.get_f32("maximum distance", 100.0),
                    max_dist_mid: op.get_f32("maximum distance middle", -1.0),
                    max_dist1: op.get_f32("maximum distance end", -1.0),
                    travel_time: op.get_f32("travel time", 10.0),
                });
            }
        }
    }

    let mut renderers = Vec::new();
    for &idx in e.get_elem_array("renderers") {
        if let Some(op) = elems.get(idx as usize) {
            let fn_name = op.get_str("functionName").unwrap_or(&op.name);
            match fn_name {
                "render_animated_sprites" => {
                    renderers.push(RenderDef::AnimatedSprites {
                        anim_rate: op.get_f32("animation rate", 0.1),
                        use_fps: op.get_bool("use animation rate as FPS", false),
                        fit_lifetime: op.get_bool("animation_fit_lifetime", false),
                        orientation_type: op.get_i32("orientation_type", 0).clamp(0, 2) as u8,
                    });
                }
                "render_sprite_trail" => {
                    renderers.push(RenderDef::SpriteTrail {
                        min_length: op.get_f32("min length", 0.0),
                        max_length: op.get_f32("max length", 2000.0),
                        length_fade_in: op.get_f32("length fade in time", 0.0),
                    });
                }
                _ => {}
            }
        }
    }

    out_systems.push(ParticleSystemDef {
        name: e.name.to_owned(),
        mat_idx,
        max_particles,
        default_radius,
        default_color,
        default_alpha,
        sort_particles,
        emitters,
        inits,
        ops,
        renderers,
        has_collision,
        collision_bounce,
        children: Vec::new(),
    });

    let mut children = Vec::new();
    for &ch_idx in e.get_elem_array("children") {
        if let Some(ch_elem) = elems.get(ch_idx as usize) {
            if let Some(target_elem_idx) = ch_elem.get_elem("child") {
                if target_elem_idx < elems.len() {
                    let delay = ch_elem.get_f32("delay", 0.0);
                    let child_sys_idx = compile_system_recursive(
                        elems,
                        target_elem_idx,
                        resolve_vmt,
                        out_systems,
                        by_name,
                    );
                    children.push((child_sys_idx, delay));
                }
            }
        }
    }
    out_systems[sys_idx].children = children;
    sys_idx
}

/// Restore untouched vanilla TF2 `particles/burningplayer.pcf` (`burningplayer_red` &
/// `burningplayer_blue` + ALL authentic Valve child systems) whenever a local TF2 VPK has been
/// stripped by an FPS particle pack / preloader (`max_particles <= 10`, shrunk radius, or missing children).
///
/// Every parameter matches Valve's untouched stock `particles/burningplayer.pcf` 1:1:
/// - `burningplayer_red` (`255/s`, `max 280`, `Position on Model Random` + `Movement Lock to Bone 0.6..0.9`)
///   + `burningplayer_smoke` (dark rising plume above head, `effects/softglow_translucent.vmt`)
///   + `burningplayer_glow` (warm orange horizontal ground fire pool, `effects/sc_softglow.vmt`, `orient=2`)
///   + `burningplayer_flyingbits` (`32/s`, spinning upward flame tongues peeling off upper hitboxes)
/// - `burningplayer_blue` (`200/s`, `max 280`, `Position on Model Random` + `Movement Lock to Bone 0.6..0.9`)
///   + `burningplayer_smoke_blue` (cool-charcoal rising smoke above head)
///   + `burningplayer_blueglow` (`155/s`, `max 280`, vivid electric-blue lower-body aura locked 100% to bones!)
///   + `burningplayer_flyingbits` (shared curling flame tongues)
///   + `burningplayer_glow_blue` (vivid blue horizontal ground glow pool, `effects/sc_softglow.vmt`, `orient=2`)
fn ensure_vanilla_burning_player<F: FnMut(&str) -> usize>(
    systems: &mut Vec<ParticleSystemDef>,
    by_name: &mut FxHashMap<String, usize>,
    resolve_vmt: &mut F,
) {
    let needs_any = ["burningplayer_red", "burningplayer_blue"].iter().any(|&nm| {
        match by_name.get(nm) {
            None => true,
            Some(&idx) => {
                let d = &systems[idx];
                let tiny_rad = d
                    .inits
                    .iter()
                    .any(|i| matches!(i, InitDef::RadiusRandom { max, .. } if *max < 1.0));
                d.max_particles <= 10 || tiny_rad || d.children.is_empty()
            }
        }
    });
    if !needs_any {
        return;
    }

    let fire_mat = resolve_vmt("particle/flamethrowerfire/flamethrowerfire102.vmt");
    let smoke_mat = resolve_vmt("effects/softglow_translucent.vmt");
    let glow_mat = resolve_vmt("effects/sc_softglow.vmt");

    let make_smoke = |name: &str, fade_rgb: [f32; 3]| ParticleSystemDef {
        name: name.into(),
        mat_idx: smoke_mat,
        max_particles: 60,
        default_radius: 3.0,
        default_color: [1.0, 1.0, 1.0],
        default_alpha: 1.0,
        sort_particles: true,
        emitters: vec![EmitterDef::Continuous {
            rate: 48.0,
            start_time: 0.0,
            duration: 0.0,
        }],
        inits: vec![
            InitDef::LifetimeRandom {
                min: 0.5,
                max: 1.5,
                exp: 1.0,
            },
            InitDef::PositionWithinSphere {
                dist_min: 4.0,
                dist_max: 8.0,
                dist_bias: [1.0, 1.0, 1.0],
                speed_min: 0.0,
                speed_max: 0.0,
                speed_exp: 0.5,
                local_speed_min: [0.0, 0.0, 0.0],
                local_speed_max: [0.0, 0.0, 111.0],
                local_coords: false,
            },
            InitDef::RotationRandom {
                initial: 0.0,
                off_min: -22.0,
                off_max: 22.0,
                exp: 1.0,
            },
            InitDef::TrailLengthRandom {
                min: 0.05,
                max: 0.1,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [255.0 / 255.0, 125.0 / 255.0, 10.0 / 255.0],
                c2: [245.0 / 255.0, 203.0 / 255.0, 59.0 / 255.0],
            },
            InitDef::AlphaRandom {
                min: 32.0 / 255.0,
                max: 64.0 / 255.0,
                exp: 1.0,
            },
            InitDef::PositionModifyOffset {
                min: [0.0, 0.0, 72.0],
                max: [0.0, 0.0, 86.0],
                local_space: false,
            },
            InitDef::RadiusRandom {
                min: 1.0,
                max: 2.0,
                exp: 1.0,
            },
        ],
        ops: vec![
            OpDef::MovementBasic {
                gravity: [0.0, 10.0, 150.0],
                drag: 0.1,
            },
            OpDef::ColorFade {
                target: fade_rgb,
                start_time: 0.0,
                end_time: 0.2,
                ease_in_out: false,
            },
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 0.5,
                start_scale: 5.0,
                end_scale: 16.0,
                bias: 0.5,
                ease_in_out: false,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 0.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.2,
                start_fade_out: 0.2,
                end_fade_out: 1.0,
            },
        ],
        renderers: vec![RenderDef::AnimatedSprites {
            anim_rate: 0.5,
            use_fps: false,
            fit_lifetime: true,
            orientation_type: 0,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: Vec::new(),
    };

    let make_floor_glow =
        |name: &str, c1: [f32; 3], c2: [f32; 3], fade_rgb: [f32; 3], a_min: f32, a_max: f32, end_scale: f32| {
            ParticleSystemDef {
                name: name.into(),
                mat_idx: glow_mat,
                max_particles: 15,
                default_radius: 3.0,
                default_color: [1.0, 1.0, 1.0],
                default_alpha: 1.0,
                sort_particles: true,
                emitters: vec![EmitterDef::Continuous {
                    rate: 5.0,
                    start_time: 0.0,
                    duration: 0.0,
                }],
                inits: vec![
                    InitDef::LifetimeRandom {
                        min: 0.3,
                        max: 1.5,
                        exp: 1.0,
                    },
                    InitDef::RotationRandom {
                        initial: 0.0,
                        off_min: 0.0,
                        off_max: 360.0,
                        exp: 1.0,
                    },
                    InitDef::ColorRandom { c1, c2 },
                    InitDef::AlphaRandom {
                        min: a_min,
                        max: a_max,
                        exp: 1.0,
                    },
                    InitDef::RadiusRandom {
                        min: 2.0,
                        max: 4.0,
                        exp: 1.0,
                    },
                    InitDef::PositionWithinSphere {
                        dist_min: 0.0,
                        dist_max: 0.0,
                        dist_bias: [1.0, 1.0, 1.0],
                        speed_min: 0.0,
                        speed_max: 0.0,
                        speed_exp: 1.0,
                        local_speed_min: [0.0; 3],
                        local_speed_max: [0.0; 3],
                        local_coords: false,
                    },
                ],
                ops: vec![
                    OpDef::MovementBasic {
                        gravity: [0.0, 0.0, -55000.0],
                        drag: 0.0,
                    },
                    OpDef::ColorFade {
                        target: fade_rgb,
                        start_time: 0.0,
                        end_time: 0.5,
                        ease_in_out: true,
                    },
                    OpDef::RadiusScale {
                        start_time: 0.0,
                        end_time: 0.5,
                        start_scale: 15.0,
                        end_scale,
                        bias: 0.15,
                        ease_in_out: false,
                    },
                    OpDef::AlphaFadeAndDecay {
                        start_alpha: 0.0,
                        end_alpha: 0.0,
                        start_fade_in: 0.0,
                        end_fade_in: 0.7,
                        start_fade_out: 0.7,
                        end_fade_out: 1.0,
                    },
                    OpDef::MovementLockToCp {
                        start_fadeout_min: 1.0,
                        start_fadeout_max: 1.0,
                        end_fadeout_min: 1.0,
                        end_fadeout_max: 1.0,
                        lock_rotation: false,
                    },
                    OpDef::FloorTraceClamp { cp_offset_z: 120.0 },
                ],
                renderers: vec![RenderDef::AnimatedSprites {
                    anim_rate: 1.0,
                    use_fps: false,
                    fit_lifetime: true,
                    orientation_type: 2,
                }],
                has_collision: false,
                collision_bounce: 0.0,
                children: Vec::new(),
            }
        };

    let smoke_red_idx = systems.len();
    systems.push(make_smoke(
        "burningplayer_smoke",
        [33.0 / 255.0, 30.0 / 255.0, 28.0 / 255.0],
    ));
    let smoke_blue_idx = systems.len();
    systems.push(make_smoke(
        "burningplayer_smoke_blue",
        [33.0 / 255.0, 32.0 / 255.0, 36.0 / 255.0],
    ));

    let glow_red_idx = systems.len();
    systems.push(make_floor_glow(
        "burningplayer_glow",
        [255.0 / 255.0, 162.0 / 255.0, 0.0],
        [255.0 / 255.0, 111.0 / 255.0, 6.0 / 255.0],
        [178.0 / 255.0, 80.0 / 255.0, 0.0],
        64.0 / 255.0,
        128.0 / 255.0,
        12.0,
    ));
    let glow_blue_idx = systems.len();
    systems.push(make_floor_glow(
        "burningplayer_glow_blue",
        [0.0, 78.0 / 255.0, 255.0 / 255.0],
        [6.0 / 255.0, 59.0 / 255.0, 255.0 / 255.0],
        [70.0 / 255.0, 99.0 / 255.0, 250.0 / 255.0],
        130.0 / 255.0,
        200.0 / 255.0,
        15.0,
    ));

    let flyingbits_idx = systems.len();
    systems.push(ParticleSystemDef {
        name: "burningplayer_flyingbits".into(),
        mat_idx: fire_mat,
        max_particles: 280,
        default_radius: 3.0,
        default_color: [1.0, 1.0, 1.0],
        default_alpha: 1.0,
        sort_particles: true,
        emitters: vec![EmitterDef::Continuous {
            rate: 32.0,
            start_time: 0.0,
            duration: 0.0,
        }],
        inits: vec![
            InitDef::LifetimeRandom {
                min: 0.3,
                max: 1.5,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [231.0 / 255.0, 143.0 / 255.0, 81.0 / 255.0],
                c2: [214.0 / 255.0, 158.0 / 255.0, 118.0 / 255.0],
            },
            InitDef::AlphaRandom {
                min: 55.0 / 255.0,
                max: 85.0 / 255.0,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 1.0,
                max: 1.5,
                exp: 1.0,
            },
            InitDef::PositionOnModel {
                hitbox_scale: 1.0,
                dir_bias: [0.0, 0.0, 1.0],
                force_inside: 0,
            },
            InitDef::LifetimeFromSequence { fps: 30.0 },
            InitDef::SequenceRandom { min: 0, max: 4 },
        ],
        ops: vec![
            OpDef::MovementBasic {
                gravity: [0.0, 50.0, 300.0],
                drag: 0.15,
            },
            OpDef::ColorFade {
                target: [242.0 / 255.0, 101.0 / 255.0, 0.0],
                start_time: 0.0,
                end_time: 0.5,
                ease_in_out: true,
            },
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 0.5,
                start_scale: 15.0,
                end_scale: 4.0,
                bias: 0.75,
                ease_in_out: false,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 0.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.33,
                start_fade_out: 0.99,
                end_fade_out: 1.0,
            },
            OpDef::MovementLockToBone {
                fade_start: 0.1,
                fade_end: 0.5,
            },
            OpDef::RotationSpinRoll {
                spin_deg_min: 0.0,
                spin_deg: 32.0,
            },
        ],
        renderers: vec![RenderDef::AnimatedSprites {
            anim_rate: 30.0,
            use_fps: true,
            fit_lifetime: true,
            orientation_type: 0,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: Vec::new(),
    });

    // Iconic BLU-team electric-blue lower-body fire aura (`burningplayer_blueglow`)
    let blueglow_idx = systems.len();
    systems.push(ParticleSystemDef {
        name: "burningplayer_blueglow".into(),
        mat_idx: glow_mat,
        max_particles: 280,
        default_radius: 3.0,
        default_color: [1.0, 1.0, 1.0],
        default_alpha: 1.0,
        sort_particles: true,
        emitters: vec![EmitterDef::Continuous {
            rate: 155.0,
            start_time: 0.0,
            duration: 0.0,
        }],
        inits: vec![
            InitDef::LifetimeRandom {
                min: 0.4,
                max: 0.4,
                exp: 0.5,
            },
            InitDef::ColorRandom {
                c1: [35.0 / 255.0, 145.0 / 255.0, 192.0 / 255.0],
                c2: [0.0, 90.0 / 255.0, 251.0 / 255.0],
            },
            InitDef::AlphaRandom {
                min: 200.0 / 255.0,
                max: 222.0 / 255.0,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 11.0,
                max: 11.0,
                exp: 1.0,
            },
            InitDef::PositionOnModel {
                hitbox_scale: 1.0,
                dir_bias: [0.0, 0.0, -1.0],
                force_inside: 0,
            },
        ],
        ops: vec![
            OpDef::MovementBasic {
                gravity: [0.0, 0.0, -110.0],
                drag: 0.0,
            },
            OpDef::ColorFade {
                target: [34.0 / 255.0, 0.0, 242.0 / 255.0],
                start_time: 0.0,
                end_time: 1.0,
                ease_in_out: true,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 0.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.3,
                start_fade_out: 0.3,
                end_fade_out: 1.0,
            },
            OpDef::MovementLockToBone {
                fade_start: 0.0,
                fade_end: 0.0,
            },
        ],
        renderers: vec![RenderDef::AnimatedSprites {
            anim_rate: 30.0,
            use_fps: true,
            fit_lifetime: true,
            orientation_type: 0,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: Vec::new(),
    });

    let red_def = ParticleSystemDef {
        name: "burningplayer_red".into(),
        mat_idx: fire_mat,
        max_particles: 280,
        default_radius: 3.0,
        default_color: [1.0, 1.0, 1.0],
        default_alpha: 1.0,
        sort_particles: true,
        emitters: vec![EmitterDef::Continuous {
            rate: 255.0,
            start_time: 0.0,
            duration: 0.0,
        }],
        inits: vec![
            InitDef::LifetimeRandom {
                min: 0.3,
                max: 1.5,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [231.0 / 255.0, 143.0 / 255.0, 81.0 / 255.0],
                c2: [214.0 / 255.0, 158.0 / 255.0, 118.0 / 255.0],
            },
            InitDef::AlphaRandom {
                min: 55.0 / 255.0,
                max: 85.0 / 255.0,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 1.0,
                max: 1.5,
                exp: 1.0,
            },
            InitDef::PositionOnModel {
                hitbox_scale: 1.0,
                dir_bias: [0.0, 0.0, 0.2],
                force_inside: 0,
            },
            InitDef::LifetimeFromSequence { fps: 30.0 },
            InitDef::SequenceRandom { min: 0, max: 4 },
        ],
        ops: vec![
            OpDef::MovementBasic {
                gravity: [0.0, 50.0, 200.0],
                drag: 0.15,
            },
            OpDef::ColorFade {
                target: [242.0 / 255.0, 101.0 / 255.0, 0.0],
                start_time: 0.0,
                end_time: 0.5,
                ease_in_out: true,
            },
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 0.5,
                start_scale: 15.0,
                end_scale: 4.0,
                bias: 0.75,
                ease_in_out: false,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 0.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.33,
                start_fade_out: 0.99,
                end_fade_out: 1.0,
            },
            OpDef::MovementLockToBone {
                fade_start: 0.6,
                fade_end: 0.9,
            },
        ],
        renderers: vec![RenderDef::AnimatedSprites {
            anim_rate: 30.0,
            use_fps: true,
            fit_lifetime: true,
            orientation_type: 0,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: vec![
            (smoke_red_idx, 0.0),
            (glow_red_idx, 0.0),
            (flyingbits_idx, 0.0),
        ],
    };

    let blue_def = ParticleSystemDef {
        name: "burningplayer_blue".into(),
        mat_idx: fire_mat,
        max_particles: 280,
        default_radius: 3.0,
        default_color: [1.0, 1.0, 1.0],
        default_alpha: 1.0,
        sort_particles: true,
        emitters: vec![EmitterDef::Continuous {
            rate: 200.0,
            start_time: 0.0,
            duration: 0.0,
        }],
        inits: vec![
            InitDef::LifetimeRandom {
                min: 0.3,
                max: 1.5,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [214.0 / 255.0, 158.0 / 255.0, 118.0 / 255.0],
                c2: [231.0 / 255.0, 143.0 / 255.0, 81.0 / 255.0],
            },
            InitDef::AlphaRandom {
                min: 55.0 / 255.0,
                max: 85.0 / 255.0,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 1.0,
                max: 1.5,
                exp: 1.0,
            },
            InitDef::PositionOnModel {
                hitbox_scale: 1.0,
                dir_bias: [0.0, 0.0, 0.2],
                force_inside: 0,
            },
            InitDef::LifetimeFromSequence { fps: 30.0 },
            InitDef::SequenceRandom { min: 0, max: 4 },
        ],
        ops: vec![
            OpDef::MovementBasic {
                gravity: [0.0, 50.0, 200.0],
                drag: 0.15,
            },
            OpDef::ColorFade {
                target: [242.0 / 255.0, 101.0 / 255.0, 0.0],
                start_time: 0.0,
                end_time: 1.0,
                ease_in_out: true,
            },
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 0.5,
                start_scale: 15.0,
                end_scale: 4.0,
                bias: 0.75,
                ease_in_out: false,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 0.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.33,
                start_fade_out: 0.99,
                end_fade_out: 1.0,
            },
            OpDef::MovementLockToBone {
                fade_start: 0.6,
                fade_end: 0.9,
            },
        ],
        renderers: vec![RenderDef::AnimatedSprites {
            anim_rate: 30.0,
            use_fps: true,
            fit_lifetime: true,
            orientation_type: 0,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: vec![
            (smoke_blue_idx, 0.0),
            (blueglow_idx, 0.0),
            (flyingbits_idx, 0.0),
            (glow_blue_idx, 0.0),
        ],
    };

    for (nm, def) in [("burningplayer_red", red_def), ("burningplayer_blue", blue_def)] {
        let needs_restore = match by_name.get(nm) {
            None => true,
            Some(&idx) => {
                let d = &systems[idx];
                let tiny_rad = d
                    .inits
                    .iter()
                    .any(|i| matches!(i, InitDef::RadiusRandom { max, .. } if *max < 1.0));
                d.max_particles <= 10 || tiny_rad || d.children.is_empty()
            }
        };
        if !needs_restore {
            continue;
        }
        if let Some(&idx) = by_name.get(nm) {
            systems[idx] = def;
        } else {
            let idx = systems.len();
            systems.push(def);
            by_name.insert(nm.into(), idx);
        }
    }
}

/// Restore full vanilla TF2 `rockettrail` billowing smoke + exhaust fire if stripped by an FPS pack.
fn ensure_vanilla_rocket_trail<F: FnMut(&str) -> usize>(
    systems: &mut Vec<ParticleSystemDef>,
    by_name: &mut FxHashMap<String, usize>,
    resolve_vmt: &mut F,
) {
    let needs_restore = match by_name.get("rockettrail") {
        None => true,
        Some(&idx) => systems[idx].max_particles <= 12,
    };
    if !needs_restore {
        return;
    }
    let smoke_mat = resolve_vmt("effects/rocketrailsmoke.vmt");
    let glow_mat = resolve_vmt("effects/sc_brightglow_y_nomodel.vmt");

    let fire_child = systems.len();
    systems.push(ParticleSystemDef {
        name: "rockettrail_fire_vanilla".into(),
        mat_idx: glow_mat,
        max_particles: 16,
        default_radius: 10.0,
        default_color: [1.0, 0.72, 0.22],
        default_alpha: 1.0,
        sort_particles: false,
        emitters: vec![EmitterDef::Continuous {
            rate: 45.0,
            start_time: 0.0,
            duration: 0.0,
        }],
        inits: vec![
            InitDef::LifetimeRandom {
                min: 0.05,
                max: 0.11,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 7.0,
                max: 12.0,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [1.0, 0.78, 0.28],
                c2: [1.0, 0.42, 0.08],
            },
            InitDef::AlphaRandom {
                min: 0.65,
                max: 0.95,
                exp: 1.0,
            },
        ],
        ops: vec![
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 1.0,
                start_scale: 1.0,
                end_scale: 0.25,
                bias: 0.5,
                ease_in_out: false,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 1.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.1,
                start_fade_out: 0.2,
                end_fade_out: 1.0,
            },
        ],
        renderers: vec![RenderDef::AnimatedSprites {
            anim_rate: 0.1,
            use_fps: false,
            fit_lifetime: false,
            orientation_type: 0,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: Vec::new(),
    });

    let def = ParticleSystemDef {
        name: "rockettrail".into(),
        mat_idx: smoke_mat,
        max_particles: 64,
        default_radius: 10.0,
        default_color: [1.0, 1.0, 1.0],
        default_alpha: 1.0,
        sort_particles: true,
        emitters: vec![EmitterDef::Continuous {
            rate: 60.0,
            start_time: 0.0,
            duration: 0.0,
        }],
        inits: vec![
            InitDef::PositionWithinSphere {
                dist_min: 0.0,
                dist_max: 2.0,
                dist_bias: [1.0, 1.0, 1.0],
                speed_min: 1.0,
                speed_max: 8.0,
                speed_exp: 1.0,
                local_speed_min: [0.0, 0.0, -10.0],
                local_speed_max: [0.0, 0.0, -10.0],
                local_coords: false,
            },
            InitDef::RotationRandom {
                initial: -45.0,
                off_min: 0.0,
                off_max: 90.0,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [247.0 / 255.0, 194.0 / 255.0, 117.0 / 255.0],
                c2: [251.0 / 255.0, 142.0 / 255.0, 0.0],
            },
            InitDef::LifetimeRandom {
                min: 0.75,
                max: 1.15,
                exp: 1.0,
            },
            InitDef::SequenceRandom { min: 0, max: 3 },
            InitDef::AlphaRandom {
                min: 96.0 / 255.0,
                max: 132.0 / 255.0,
                exp: 1.0,
            },
        ],
        ops: vec![
            OpDef::MovementBasic {
                gravity: [0.0, 0.0, 8.0],
                drag: 0.05,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 1.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.06,
                start_fade_out: 0.12,
                end_fade_out: 1.0,
            },
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 1.0,
                start_scale: 0.25,
                end_scale: 1.85,
                bias: 0.5,
                ease_in_out: false,
            },
            OpDef::ColorFade {
                target: [195.0 / 255.0, 190.0 / 255.0, 202.0 / 255.0],
                start_time: 0.0,
                end_time: 0.14,
                ease_in_out: false,
            },
        ],
        renderers: vec![RenderDef::AnimatedSprites {
            anim_rate: 3.0,
            use_fps: true,
            fit_lifetime: false,
            orientation_type: 0,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: vec![(fire_child, 0.0)],
    };
    if let Some(&idx) = by_name.get("rockettrail") {
        systems[idx] = def;
    } else {
        let idx = systems.len();
        systems.push(def);
        by_name.insert("rockettrail".into(), idx);
    }
}

fn ensure_vanilla_pyro_blast<F: FnMut(&str) -> usize>(
    systems: &mut Vec<ParticleSystemDef>,
    by_name: &mut FxHashMap<String, usize>,
    resolve_vmt: &mut F,
) {
    let needs_restore = match by_name.get("pyro_blast") {
        None => true,
        Some(&idx) => systems[idx].max_particles <= 10,
    };
    if !needs_restore {
        return;
    }
    let smoke_mat = resolve_vmt("effects/smokelit2/smoke2lit.vmt");
    let def = ParticleSystemDef {
        name: "pyro_blast".into(),
        mat_idx: smoke_mat,
        max_particles: 24,
        default_radius: 6.0,
        default_color: [0.95, 0.96, 1.0],
        default_alpha: 1.0,
        sort_particles: true,
        emitters: vec![EmitterDef::Instantaneous {
            num_to_emit: 14,
            start_time: 0.0,
        }],
        inits: vec![
            InitDef::PositionWithinSphere {
                dist_min: 2.0,
                dist_max: 10.0,
                dist_bias: [1.0, 1.0, 1.0],
                speed_min: 0.0,
                speed_max: 0.0,
                speed_exp: 1.0,
                local_speed_min: [520.0, -220.0, -220.0],
                local_speed_max: [900.0, 220.0, 220.0],
                local_coords: true,
            },
            InitDef::LifetimeRandom {
                min: 0.16,
                max: 0.28,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 5.0,
                max: 9.0,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [0.92, 0.95, 1.0],
                c2: [0.76, 0.84, 0.94],
            },
            InitDef::AlphaRandom {
                min: 0.35,
                max: 0.58,
                exp: 1.0,
            },
            InitDef::RotationRandom {
                initial: 0.0,
                off_min: -180.0,
                off_max: 180.0,
                exp: 1.0,
            },
            InitDef::SequenceRandom { min: 0, max: 4 },
        ],
        ops: vec![
            OpDef::MovementBasic {
                gravity: [0.0, 0.0, 0.0],
                drag: 0.25,
            },
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 1.0,
                start_scale: 0.8,
                end_scale: 4.5,
                bias: 0.65,
                ease_in_out: false,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 1.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.15,
                start_fade_out: 0.35,
                end_fade_out: 1.0,
            },
        ],
        renderers: vec![RenderDef::AnimatedSprites {
            anim_rate: 0.1,
            use_fps: false,
            fit_lifetime: false,
            orientation_type: 0,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: Vec::new(),
    };
    if let Some(&idx) = by_name.get("pyro_blast") {
        systems[idx] = def;
    } else {
        let idx = systems.len();
        systems.push(def);
        by_name.insert("pyro_blast".into(), idx);
    }
}

/// Restore authentic untouched vanilla TF2 `particles/muzzle_flash.pcf` definitions when a local
/// TF2 install has had `muzzle_flash.pcf` stripped by an FPS config / preloader (detected via
/// missing systems or `max_particles <= 2` / zero emitters & children). Uses TF2's real VMTs/VTFs!
fn ensure_vanilla_muzzle_flashes<F: FnMut(&str) -> usize>(
    systems: &mut Vec<ParticleSystemDef>,
    by_name: &mut FxHashMap<String, usize>,
    resolve_vmt: &mut F,
) {
    let needs_restore = |name: &str, systems: &[ParticleSystemDef], by_name: &FxHashMap<String, usize>| {
        by_name
            .get(name)
            .and_then(|&i| systems.get(i))
            .map(|s| s.max_particles <= 2 && s.children.is_empty() || (s.emitters.is_empty() && s.children.is_empty()))
            .unwrap_or(true)
    };
    if !needs_restore("muzzle_scattergun", systems, by_name)
        && !needs_restore("muzzle_pistol", systems, by_name)
        && !needs_restore("muzzle_minigun_constant", systems, by_name)
    {
        return;
    }

    let star_mat = resolve_vmt("effects/starflash01.vmt");
    let glow_mat = resolve_vmt("effects/brightglow_y_nomodel.vmt");
    let soft_mat = resolve_vmt("effects/softglow.vmt");
    let soft_tr_mat = resolve_vmt("effects/softglow_translucent.vmt");
    let wispy_mat = resolve_vmt("effects/wispy_smoke.vmt");
    let smokelit_mat = resolve_vmt("effects/smoke/smokelit.vmt");

    let put_sys = |systems: &mut Vec<ParticleSystemDef>,
                   by_name: &mut FxHashMap<String, usize>,
                   name: &str,
                   def: ParticleSystemDef|
     -> usize {
        if let Some(&idx) = by_name.get(name) {
            systems[idx] = def;
            idx
        } else {
            let idx = systems.len();
            systems.push(def);
            by_name.insert(name.to_string(), idx);
            idx
        }
    };

    let anim_sprite = || {
        vec![RenderDef::AnimatedSprites {
            anim_rate: 0.1,
            use_fps: false,
            fit_lifetime: false,
            orientation_type: 0,
        }]
    };

    // Shared children: tapered cone flash (`muzzle_scattergun_flash`), sparks, & wispy gunsmoke
    let cone_flash_idx = put_sys(
        systems,
        by_name,
        "muzzle_scattergun_flash",
        ParticleSystemDef {
            name: "muzzle_scattergun_flash".into(),
            mat_idx: star_mat,
            max_particles: 32,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 512.0,
                start_time: 0.0,
                duration: 0.05,
            }],
            inits: vec![
                InitDef::AlphaRandom {
                    min: 32.0 / 255.0,
                    max: 32.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 32.0,
                    max: 32.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [255.0 / 255.0, 223.0 / 255.0, 94.0 / 255.0],
                    c2: [218.0 / 255.0, 157.0 / 255.0, 77.0 / 255.0],
                },
                InitDef::RotationRandom {
                    initial: 0.0,
                    off_min: -15.0,
                    off_max: 15.0,
                    exp: 1.0,
                },
                InitDef::RemapScalarToVector {
                    start_time: -1.0,
                    end_time: -1.0,
                    in_field: 8,
                    in_min: 0.0,
                    in_max: 0.05,
                    out_field: 0,
                    out_min: [2.0, 0.0, 0.0],
                    out_max: [24.0, 0.0, 0.0],
                    scale_initial: false,
                    local_coords: true,
                },
                InitDef::RemapInitialScalar {
                    start_time: -1.0,
                    end_time: -1.0,
                    in_field: 8,
                    in_min: 0.0,
                    in_max: 0.05,
                    out_field: 1,
                    out_min: 0.10,
                    out_max: 0.05,
                    scale_initial: false,
                    active_range: false,
                },
                InitDef::RemapInitialScalar {
                    start_time: 0.0,
                    end_time: 0.015,
                    in_field: 8,
                    in_min: 0.0,
                    in_max: 0.015,
                    out_field: 3,
                    out_min: 8.0,
                    out_max: 5.0,
                    scale_initial: false,
                    active_range: false,
                },
                InitDef::RemapInitialScalar {
                    start_time: 0.015,
                    end_time: 0.06,
                    in_field: 8,
                    in_min: 0.015,
                    in_max: 0.05,
                    out_field: 3,
                    out_min: 3.0,
                    out_max: 0.5,
                    scale_initial: false,
                    active_range: false,
                },
                InitDef::RemapInitialScalar {
                    start_time: -1.0,
                    end_time: -1.0,
                    in_field: 8,
                    in_min: 0.0,
                    in_max: 0.05,
                    out_field: 7,
                    out_min: 0.6,
                    out_max: 0.0,
                    scale_initial: false,
                    active_range: false,
                },
            ],
            ops: vec![
                OpDef::MovementBasic {
                    gravity: [0.0; 3],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 0.0,
                    bias: 0.5,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [255.0 / 255.0, 131.0 / 255.0, 11.0 / 255.0],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.5,
                    start_fade_out: 0.5,
                    end_fade_out: 1.0,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 0.5,
                    start_fadeout_max: 0.5,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
            ],
            renderers: anim_sprite(),
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let sg_sparks_idx = put_sys(
        systems,
        by_name,
        "muzzle_shotgun_sparks",
        ParticleSystemDef {
            name: "muzzle_shotgun_sparks".into(),
            mat_idx: glow_mat,
            max_particles: 12,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Instantaneous {
                num_to_emit: 8,
                start_time: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 1.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [151.0, -40.0, -40.0],
                    local_speed_max: [451.0, 40.0, 40.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 1.0,
                    max: 1.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 1.0, 1.0],
                    c2: [1.0, 1.0, 1.0],
                },
                InitDef::RadiusRandom {
                    min: 1.0,
                    max: 2.0,
                    exp: 1.0,
                },
                InitDef::TrailLengthRandom {
                    min: 0.1,
                    max: 0.1,
                    exp: 1.0,
                },
                InitDef::LifetimeRandom {
                    min: 0.1,
                    max: 0.3,
                    exp: 1.0,
                },
                InitDef::PositionModifyOffset {
                    min: [4.0, 0.0, 0.0],
                    max: [6.0, 0.0, 0.0],
                    local_space: true,
                },
            ],
            ops: vec![
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, -30.0],
                    drag: 0.2,
                },
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.0,
                    start_fade_out: 0.1,
                    end_fade_out: 1.0,
                },
                OpDef::ColorFade {
                    target: [1.0, 121.0 / 255.0, 1.0 / 255.0],
                    start_time: 0.0,
                    end_time: 0.5,
                    ease_in_out: true,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.4,
                    end_scale: 0.0,
                    bias: 0.5,
                    ease_in_out: false,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 0.0,
                max_length: 4.0,
                length_fade_in: 0.1,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let sg_smoke_idx = put_sys(
        systems,
        by_name,
        "muzzle_shotgun_smoke",
        ParticleSystemDef {
            name: "muzzle_shotgun_smoke".into(),
            mat_idx: soft_tr_mat,
            max_particles: 40,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Instantaneous {
                num_to_emit: 5,
                start_time: 0.0,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 0.6,
                    max: 1.3,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 12.0,
                    speed_exp: 1.0,
                    local_speed_min: [10.0, -10.0, -10.0],
                    local_speed_max: [10.0, 10.0, 10.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 1.0 / 255.0,
                    max: 12.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 7.0,
                    max: 16.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 1.0, 1.0],
                    c2: [138.0 / 255.0, 130.0 / 255.0, 119.0 / 255.0],
                },
                InitDef::RotationRandom {
                    initial: 0.0,
                    off_min: -25.0,
                    off_max: 25.0,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 0.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, 54.0],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.3,
                    end_scale: 0.5,
                    bias: 1.0,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [212.0 / 255.0; 3],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
            ],
            renderers: anim_sprite(),
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let p_sparks_idx = put_sys(
        systems,
        by_name,
        "muzzle_pistol_sparks",
        ParticleSystemDef {
            name: "muzzle_pistol_sparks".into(),
            mat_idx: glow_mat,
            max_particles: 24,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Instantaneous {
                num_to_emit: 4,
                start_time: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 1.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [0.0, -4.0, -4.0],
                    local_speed_max: [451.0, 4.0, 4.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 1.0,
                    max: 1.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 1.0, 1.0],
                    c2: [1.0, 1.0, 1.0],
                },
                InitDef::RadiusRandom {
                    min: 1.0,
                    max: 2.0,
                    exp: 1.0,
                },
                InitDef::TrailLengthRandom {
                    min: 0.1,
                    max: 0.1,
                    exp: 1.0,
                },
                InitDef::LifetimeRandom {
                    min: 0.1,
                    max: 0.3,
                    exp: 1.0,
                },
                InitDef::PositionModifyOffset {
                    min: [3.0, 0.0, 0.0],
                    max: [4.0, 0.0, 0.0],
                    local_space: true,
                },
            ],
            ops: vec![
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, -30.0],
                    drag: 0.2,
                },
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.0,
                    start_fade_out: 0.1,
                    end_fade_out: 1.0,
                },
                OpDef::ColorFade {
                    target: [1.0, 121.0 / 255.0, 1.0 / 255.0],
                    start_time: 0.0,
                    end_time: 0.5,
                    ease_in_out: true,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.4,
                    end_scale: 0.0,
                    bias: 0.5,
                    ease_in_out: false,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 0.0,
                max_length: 4.0,
                length_fade_in: 0.1,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let p_smoke_idx = put_sys(
        systems,
        by_name,
        "muzzle_pistol_smoke",
        ParticleSystemDef {
            name: "muzzle_pistol_smoke".into(),
            mat_idx: wispy_mat,
            max_particles: 64,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 25.0,
                start_time: 0.0,
                duration: 0.1,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 0.6,
                    max: 1.3,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [10.0, -10.0, -10.0],
                    local_speed_max: [10.0, 10.0, 10.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 32.0 / 255.0,
                    max: 64.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 4.0,
                    max: 8.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 1.0, 1.0],
                    c2: [138.0 / 255.0, 130.0 / 255.0, 119.0 / 255.0],
                },
                InitDef::RotationRandom {
                    initial: 0.0,
                    off_min: 25.0,
                    off_max: 360.0,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 0.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, 54.0],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.8,
                    end_scale: 0.1,
                    bias: 0.5,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [212.0 / 255.0; 3],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::RotationSpinRoll {
                    spin_deg_min: 0.0,
                    spin_deg: 32.0,
                },
            ],
            renderers: anim_sprite(),
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    // 1. `muzzle_scattergun` & `muzzle_shotgun`
    let make_shotgun_root = |name: &str, max_p: usize, num: u32, lock_cp: bool| ParticleSystemDef {
        name: name.into(),
        mat_idx: star_mat,
        max_particles: max_p,
        default_radius: 5.0,
        default_color: [1.0, 1.0, 1.0],
        default_alpha: 1.0,
        sort_particles: false,
        emitters: vec![EmitterDef::Instantaneous {
            num_to_emit: num,
            start_time: 0.0,
        }],
        inits: vec![
            InitDef::LifetimeRandom {
                min: 0.1,
                max: 0.2,
                exp: 1.0,
            },
            InitDef::PositionWithinSphere {
                dist_min: 0.0,
                dist_max: 0.0,
                dist_bias: [1.0; 3],
                speed_min: 0.0,
                speed_max: 12.0,
                speed_exp: 1.0,
                local_speed_min: [10.0, -30.0, -30.0],
                local_speed_max: [210.0, 30.0, 30.0],
                local_coords: false,
            },
            InitDef::AlphaRandom {
                min: 1.0 / 255.0,
                max: 1.0,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 1.0,
                max: 1.0,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [253.0 / 255.0, 251.0 / 255.0, 135.0 / 255.0],
                c2: [1.0, 229.0 / 255.0, 192.0 / 255.0],
            },
            InitDef::PositionModifyOffset {
                min: [0.0, 0.0, 0.0],
                max: [10.0, 0.0, 0.0],
                local_space: true,
            },
        ],
        ops: {
            let mut ops = vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0; 3],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 0.0,
                    bias: 0.5,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [205.0 / 255.0, 87.0 / 255.0, 0.0],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
            ];
            if lock_cp {
                ops.push(OpDef::MovementLockToCp {
                    start_fadeout_min: 1.0,
                    start_fadeout_max: 1.0,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                });
            }
            ops
        },
        renderers: anim_sprite(),
        has_collision: false,
        collision_bounce: 0.0,
        children: vec![
            (sg_sparks_idx, 0.0),
            (sg_smoke_idx, 0.0),
            (cone_flash_idx, 0.0),
        ],
    };

    put_sys(
        systems,
        by_name,
        "muzzle_scattergun",
        make_shotgun_root("muzzle_scattergun", 40, 24, true),
    );
    put_sys(
        systems,
        by_name,
        "muzzle_shotgun",
        make_shotgun_root("muzzle_shotgun", 76, 64, true),
    );
    put_sys(
        systems,
        by_name,
        "muzzle_bignasty",
        make_shotgun_root("muzzle_bignasty", 48, 32, true),
    );

    // 2. `muzzle_pistol`, `muzzle_revolver`, `muzzle_smg`, `muzzle_sniperrifle`, `muzzle_syringe`
    let make_pistol_root = |name: &str, alpha_max: f32, children: Vec<(usize, f32)>| ParticleSystemDef {
        name: name.into(),
        mat_idx: star_mat,
        max_particles: 40,
        default_radius: 5.0,
        default_color: [1.0, 1.0, 1.0],
        default_alpha: 1.0,
        sort_particles: false,
        emitters: vec![EmitterDef::Instantaneous {
            num_to_emit: 32,
            start_time: 0.0,
        }],
        inits: vec![
            InitDef::LifetimeRandom {
                min: 0.05,
                max: 0.10,
                exp: 1.0,
            },
            InitDef::PositionWithinSphere {
                dist_min: 0.0,
                dist_max: 0.0,
                dist_bias: [1.0; 3],
                speed_min: 0.0,
                speed_max: 12.0,
                speed_exp: 1.0,
                local_speed_min: [60.0, -3.0, -3.0],
                local_speed_max: [110.0, 3.0, 3.0],
                local_coords: false,
            },
            InitDef::AlphaRandom {
                min: 1.0 / 255.0,
                max: alpha_max,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 2.0,
                max: 3.0,
                exp: 1.0,
            },
            InitDef::ColorRandom {
                c1: [253.0 / 255.0, 218.0 / 255.0, 135.0 / 255.0],
                c2: [1.0, 165.0 / 255.0, 38.0 / 255.0],
            },
            InitDef::PositionModifyOffset {
                min: [0.0, 0.0, 0.0],
                max: [10.0, 0.0, 0.0],
                local_space: true,
            },
        ],
        ops: vec![
            OpDef::AlphaFadeAndDecay {
                start_alpha: 1.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.3,
                start_fade_out: 0.3,
                end_fade_out: 1.0,
            },
            OpDef::MovementBasic {
                gravity: [0.0; 3],
                drag: 0.1,
            },
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 1.0,
                start_scale: 1.0,
                end_scale: 0.0,
                bias: 0.5,
                ease_in_out: false,
            },
            OpDef::ColorFade {
                target: [205.0 / 255.0, 87.0 / 255.0, 0.0],
                start_time: 0.0,
                end_time: 1.0,
                ease_in_out: true,
            },
            OpDef::MovementLockToCp {
                start_fadeout_min: 1.0,
                start_fadeout_max: 1.0,
                end_fadeout_min: 1.0,
                end_fadeout_max: 1.0,
                lock_rotation: true,
            },
        ],
        renderers: anim_sprite(),
        has_collision: false,
        collision_bounce: 0.0,
        children,
    };

    put_sys(
        systems,
        by_name,
        "muzzle_pistol",
        make_pistol_root("muzzle_pistol", 1.0, vec![(p_sparks_idx, 0.0), (p_smoke_idx, 0.0)]),
    );
    put_sys(
        systems,
        by_name,
        "muzzle_revolver",
        make_pistol_root("muzzle_revolver", 1.0, vec![(p_sparks_idx, 0.0), (p_smoke_idx, 0.0)]),
    );
    put_sys(
        systems,
        by_name,
        "muzzle_smg",
        make_pistol_root(
            "muzzle_smg",
            1.0,
            vec![(p_smoke_idx, 0.0), (cone_flash_idx, 0.0), (p_sparks_idx, 0.0)],
        ),
    );
    put_sys(
        systems,
        by_name,
        "muzzle_sniperrifle",
        make_pistol_root(
            "muzzle_sniperrifle",
            1.0,
            vec![(p_smoke_idx, 0.0), (cone_flash_idx, 0.0)],
        ),
    );
    put_sys(
        systems,
        by_name,
        "muzzle_syringe",
        make_pistol_root("muzzle_syringe", 21.0 / 255.0, Vec::new()),
    );

    // 3. `muzzle_grenadelauncher` & `muzzle_pipelauncher` (local +Z barrel axis!)
    let gl_core_idx = put_sys(
        systems,
        by_name,
        "muzzle_grenadelauncher_core",
        ParticleSystemDef {
            name: "muzzle_grenadelauncher_core".into(),
            mat_idx: glow_mat,
            max_particles: 20,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 255.0,
                start_time: 0.0,
                duration: 0.05,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 0.1,
                    max: 0.1,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [0.0, 0.0, 710.0],
                    local_speed_max: [0.0, 0.0, 910.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 24.0 / 255.0,
                    max: 64.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 16.0,
                    max: 16.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 180.0 / 255.0, 49.0 / 255.0],
                    c2: [1.0, 200.0 / 255.0, 152.0 / 255.0],
                },
                InitDef::PositionModifyOffset {
                    min: [-3.0, -3.0, 0.0],
                    max: [3.0, 3.0, 0.0],
                    local_space: true,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0; 3],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 0.1,
                    bias: 0.8,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [161.0 / 255.0; 3],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 1.0,
                    start_fadeout_max: 1.0,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 0.0,
                max_length: 43.0,
                length_fade_in: 0.1,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let gl_embers_idx = put_sys(
        systems,
        by_name,
        "muzzle_grenadelauncher_embers",
        ParticleSystemDef {
            name: "muzzle_grenadelauncher_embers".into(),
            mat_idx: glow_mat,
            max_particles: 16,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 255.0,
                start_time: 0.0,
                duration: 0.05,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 0.1,
                    max: 1.0,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [0.0, 0.0, 30.0],
                    local_speed_max: [0.0, 0.0, 160.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 1.0,
                    max: 1.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 0.1,
                    max: 0.5,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 180.0 / 255.0, 49.0 / 255.0],
                    c2: [1.0, 200.0 / 255.0, 152.0 / 255.0],
                },
                InitDef::PositionModifyOffset {
                    min: [-1.0, -1.0, 0.0],
                    max: [1.0, 1.0, 0.0],
                    local_space: true,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, -111.0],
                    drag: 0.0,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 0.1,
                    bias: 0.8,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [161.0 / 255.0; 3],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 0.0,
                    start_fadeout_max: 0.1,
                    end_fadeout_min: 0.6,
                    end_fadeout_max: 0.7,
                    lock_rotation: false,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 1.0,
                max_length: 4.0,
                length_fade_in: 0.0,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    put_sys(
        systems,
        by_name,
        "muzzle_grenadelauncher",
        ParticleSystemDef {
            name: "muzzle_grenadelauncher".into(),
            mat_idx: smokelit_mat,
            max_particles: 36,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Instantaneous {
                num_to_emit: 6,
                start_time: 0.0,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 0.6,
                    max: 1.3,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 12.0,
                    speed_exp: 1.0,
                    local_speed_min: [10.0, -20.0, -20.0],
                    local_speed_max: [10.0, 20.0, 20.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 1.0 / 255.0,
                    max: 12.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 7.0,
                    max: 16.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 1.0, 1.0],
                    c2: [138.0 / 255.0, 130.0 / 255.0, 119.0 / 255.0],
                },
                InitDef::RotationRandom {
                    initial: 0.0,
                    off_min: -25.0,
                    off_max: 25.0,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 0.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, 54.0],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.3,
                    end_scale: 0.5,
                    bias: 1.0,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [212.0 / 255.0; 3],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
            ],
            renderers: anim_sprite(),
            has_collision: false,
            collision_bounce: 0.0,
            children: vec![(gl_core_idx, 0.0), (gl_embers_idx, 0.0)],
        },
    );

    put_sys(
        systems,
        by_name,
        "muzzle_pipelauncher",
        ParticleSystemDef {
            name: "muzzle_pipelauncher".into(),
            mat_idx: soft_tr_mat,
            max_particles: 40,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Instantaneous {
                num_to_emit: 7,
                start_time: 0.0,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 0.6,
                    max: 1.3,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 12.0,
                    speed_exp: 1.0,
                    local_speed_min: [10.0, -30.0, -30.0],
                    local_speed_max: [10.0, 30.0, 30.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 1.0 / 255.0,
                    max: 12.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 7.0,
                    max: 16.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 1.0, 1.0],
                    c2: [138.0 / 255.0, 130.0 / 255.0, 119.0 / 255.0],
                },
                InitDef::RotationRandom {
                    initial: 0.0,
                    off_min: -25.0,
                    off_max: 25.0,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 0.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, 54.0],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.3,
                    end_scale: 0.5,
                    bias: 1.0,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [212.0 / 255.0; 3],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
            ],
            renderers: anim_sprite(),
            has_collision: false,
            collision_bounce: 0.0,
            children: vec![(gl_embers_idx, 0.0), (gl_core_idx, 0.0)],
        },
    );

    // 4. `muzzle_minigun_constant` (continuous Heavy Minigun fire while `m_iWeaponState == 2`)
    let mg_core_idx = put_sys(
        systems,
        by_name,
        "muzzle_minigun_constant_core",
        ParticleSystemDef {
            name: "muzzle_minigun_constant_core".into(),
            mat_idx: glow_mat,
            max_particles: 24,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 120.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 0.10,
                    max: 0.15,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [710.0, 0.0, 0.0],
                    local_speed_max: [910.0, 0.0, 0.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 64.0 / 255.0,
                    max: 128.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 400.0,
                    max: 400.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 250.0 / 255.0, 200.0 / 255.0],
                    c2: [1.0, 222.0 / 255.0, 152.0 / 255.0],
                },
                InitDef::PositionModifyOffset {
                    min: [0.0, -3.0, -3.0],
                    max: [0.0, 3.0, 3.0],
                    local_space: true,
                },
                InitDef::TrailLengthRandom {
                    min: 0.1,
                    max: 0.1,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.4,
                    start_fade_out: 0.4,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0; 3],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 0.02,
                    bias: 0.9,
                    ease_in_out: false,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 1.0,
                    start_fadeout_max: 1.0,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
                OpDef::RemapScalar {
                    in_field: 3,
                    in_min: 0.0,
                    in_max: 250.0,
                    out_field: 10,
                    out_min: 0.2,
                    out_max: 0.1,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 0.0,
                max_length: 50.0,
                length_fade_in: 0.1,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let mg_flare_idx = put_sys(
        systems,
        by_name,
        "muzzle_minigun_constant_flare",
        ParticleSystemDef {
            name: "muzzle_minigun_constant_flare".into(),
            mat_idx: star_mat,
            max_particles: 32,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 128.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 1.0,
                    dist_max: 1.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [500.0, 0.0, 0.0],
                    local_speed_max: [900.0, 0.0, 0.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 70.0 / 255.0,
                    max: 70.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 16.0,
                    max: 22.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 223.0 / 255.0, 94.0 / 255.0],
                    c2: [218.0 / 255.0, 157.0 / 255.0, 77.0 / 255.0],
                },
                InitDef::RotationRandom {
                    initial: 0.0,
                    off_min: -15.0,
                    off_max: 15.0,
                    exp: 1.0,
                },
                InitDef::LifetimeRandom {
                    min: 0.08,
                    max: 0.08,
                    exp: 1.0,
                },
                InitDef::PositionModifyOffset {
                    min: [0.0, 0.0, 0.0],
                    max: [10.0, 0.0, 0.0],
                    local_space: true,
                },
            ],
            ops: vec![
                OpDef::MovementBasic {
                    gravity: [0.0; 3],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 0.1,
                    bias: 0.7,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [1.0, 131.0 / 255.0, 11.0 / 255.0],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 1.0,
                    start_fadeout_max: 1.0,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.5,
                    start_fade_out: 0.5,
                    end_fade_out: 1.0,
                },
            ],
            renderers: anim_sprite(),
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let mg_star_idx = put_sys(
        systems,
        by_name,
        "muzzle_minigun_constant_starflash",
        ParticleSystemDef {
            name: "muzzle_minigun_constant_starflash".into(),
            mat_idx: soft_mat,
            max_particles: 32,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 256.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 0.1,
                    max: 0.1,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [-125.0, -300.0, -300.0],
                    local_speed_max: [-125.0, 300.0, 300.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 128.0 / 255.0,
                    max: 200.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 8.0,
                    max: 8.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 159.0 / 255.0, 46.0 / 255.0],
                    c2: [244.0 / 255.0, 144.0 / 255.0, 0.0],
                },
                InitDef::TrailLengthRandom {
                    min: 0.5,
                    max: 0.5,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0; 3],
                    drag: 0.3,
                },
                OpDef::ColorFade {
                    target: [205.0 / 255.0, 87.0 / 255.0, 0.0],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 1.0,
                    start_fadeout_max: 1.0,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 0.0,
                max_length: 24.0,
                length_fade_in: 0.1,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let mg_sparks_idx = put_sys(
        systems,
        by_name,
        "muzzle_minigun_constant_sparks",
        ParticleSystemDef {
            name: "muzzle_minigun_constant_sparks".into(),
            mat_idx: glow_mat,
            max_particles: 5,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 100.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 1.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [151.0, -40.0, -40.0],
                    local_speed_max: [851.0, 40.0, 40.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 1.0,
                    max: 1.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 1.0,
                    max: 2.0,
                    exp: 1.0,
                },
                InitDef::TrailLengthRandom {
                    min: 0.1,
                    max: 0.1,
                    exp: 1.0,
                },
                InitDef::LifetimeRandom {
                    min: 0.3,
                    max: 0.6,
                    exp: 1.0,
                },
                InitDef::PositionModifyOffset {
                    min: [8.0, 0.0, 0.0],
                    max: [10.0, 0.0, 0.0],
                    local_space: true,
                },
            ],
            ops: vec![
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, -330.0],
                    drag: 0.2,
                },
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.0,
                    start_fade_out: 0.1,
                    end_fade_out: 1.0,
                },
                OpDef::ColorFade {
                    target: [1.0, 121.0 / 255.0, 1.0 / 255.0],
                    start_time: 0.0,
                    end_time: 0.5,
                    ease_in_out: true,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.4,
                    end_scale: 0.0,
                    bias: 0.5,
                    ease_in_out: false,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 0.0,
                max_length: 4.0,
                length_fade_in: 0.1,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let mg_smoke_idx = put_sys(
        systems,
        by_name,
        "muzzle_minigun_constant_smoke",
        ParticleSystemDef {
            name: "muzzle_minigun_constant_smoke".into(),
            mat_idx: wispy_mat,
            max_particles: 25,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 12.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::LifetimeRandom {
                    min: 2.0,
                    max: 3.0,
                    exp: 1.0,
                },
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 5.0,
                    speed_exp: 1.0,
                    local_speed_min: [10.0, -10.0, -10.0],
                    local_speed_max: [10.0, 10.0, 10.0],
                    local_coords: false,
                },
                InitDef::AlphaRandom {
                    min: 32.0 / 255.0,
                    max: 32.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 13.0,
                    max: 17.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: [1.0, 1.0, 1.0],
                    c2: [138.0 / 255.0, 130.0 / 255.0, 119.0 / 255.0],
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 0.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.3,
                    start_fade_out: 0.3,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, 54.0],
                    drag: 0.1,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.3,
                    end_scale: 0.5,
                    bias: 1.0,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: [212.0 / 255.0; 3],
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::RotationSpinRoll {
                    spin_deg_min: 0.0,
                    spin_deg: 21.0,
                },
            ],
            renderers: anim_sprite(),
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    put_sys(
        systems,
        by_name,
        "muzzle_minigun_constant",
        ParticleSystemDef {
            name: "muzzle_minigun_constant".into(),
            mat_idx: glow_mat,
            max_particles: 0,
            default_radius: 5.0,
            default_color: [1.0, 1.0, 1.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: Vec::new(),
            inits: Vec::new(),
            ops: Vec::new(),
            renderers: Vec::new(),
            has_collision: false,
            collision_bounce: 0.0,
            children: vec![
                (mg_core_idx, 0.0),
                (mg_sparks_idx, 0.0),
                (mg_star_idx, 0.0),
                (mg_smoke_idx, 0.0),
                (mg_flare_idx, 0.0),
            ],
        },
    );
}

/// Restore untouched vanilla TF2 `particles/bullet_tracers.pcf` definitions when a local FPS
/// mod stripped `bullet_tracers.pcf`, using TF2's authentic `effects/tracer1.vmt` and
/// `effects/brightglow_y_nomodel.vmt`.
fn ensure_vanilla_bullet_tracers<F: FnMut(&str) -> usize>(
    systems: &mut Vec<ParticleSystemDef>,
    by_name: &mut FxHashMap<String, usize>,
    resolve_vmt: &mut F,
) {
    let needs_restore = |name: &str, systems: &[ParticleSystemDef], by_name: &FxHashMap<String, usize>| {
        by_name
            .get(name)
            .and_then(|&i| systems.get(i))
            .map(|s| s.emitters.is_empty() && s.children.is_empty())
            .unwrap_or(true)
    };
    if !needs_restore("bullet_tracer01_red", systems, by_name)
        && !needs_restore("bullet_scattergun_tracer01_red", systems, by_name)
        && !needs_restore("bullet_pistol_tracer01_red", systems, by_name)
    {
        return;
    }

    let tracer_mat = resolve_vmt("effects/tracer1.vmt");
    let glow_mat = resolve_vmt("effects/brightglow_y_nomodel.vmt");

    let put_sys = |systems: &mut Vec<ParticleSystemDef>,
                   by_name: &mut FxHashMap<String, usize>,
                   name: &str,
                   def: ParticleSystemDef|
     -> usize {
        if let Some(&idx) = by_name.get(name) {
            systems[idx] = def;
            idx
        } else {
            let idx = systems.len();
            systems.push(def);
            by_name.insert(name.to_string(), idx);
            idx
        }
    };

    let make_streak = |name: &str,
                       speed_min: f32,
                       speed_max: f32,
                       rad_min: f32,
                       rad_max: f32,
                       max_len: f32,
                       alpha: f32,
                       c1: [f32; 3],
                       c2: [f32; 3],
                       children: Vec<(usize, f32)>| ParticleSystemDef {
        name: name.into(),
        mat_idx: tracer_mat,
        max_particles: 2,
        default_radius: 5.0,
        default_color: [1.0; 3],
        default_alpha: 1.0,
        sort_particles: false,
        emitters: vec![EmitterDef::Instantaneous {
            num_to_emit: 1,
            start_time: 0.0,
        }],
        inits: vec![
            InitDef::MoveBetweenPoints {
                speed_min,
                speed_max,
                end_spread: 0.0,
                start_offset: 0.0,
            },
            InitDef::AlphaRandom {
                min: alpha,
                max: alpha,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: rad_min,
                max: rad_max,
                exp: 1.0,
            },
            InitDef::ColorRandom { c1, c2 },
        ],
        ops: vec![OpDef::MovementBasic {
            gravity: [0.0; 3],
            drag: 0.0,
        }],
        renderers: vec![RenderDef::SpriteTrail {
            min_length: 0.0,
            max_length: max_len,
            length_fade_in: 0.1,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children,
    };

    let sg_impact_idx = put_sys(
        systems,
        by_name,
        "bullet_scattergun_impact01",
        ParticleSystemDef {
            name: "bullet_scattergun_impact01".into(),
            mat_idx: glow_mat,
            max_particles: 24,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Instantaneous {
                num_to_emit: 8,
                start_time: 0.0,
            }],
            inits: vec![
                InitDef::ColorRandom {
                    c1: [253.0 / 255.0, 209.0 / 255.0, 1.0 / 255.0],
                    c2: [176.0 / 255.0, 106.0 / 255.0, 5.0 / 255.0],
                },
                InitDef::PositionWithinSphereCp1 {
                    dist_min: 12.0,
                    dist_max: 24.0,
                    dist_bias: [1.0; 3],
                    speed_min: 64.0,
                    speed_max: 144.0,
                    speed_exp: 1.0,
                    local_coords: false,
                },
                InitDef::LifetimeRandom {
                    min: 0.1,
                    max: 1.0,
                    exp: 1.0,
                },
                InitDef::RadiusRandom {
                    min: 0.1,
                    max: 0.3,
                    exp: 1.0,
                },
                InitDef::TrailLengthRandom {
                    min: 0.1,
                    max: 0.1,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, -300.0],
                    drag: 0.0,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 32.0,
                    end_scale: 1.0,
                    bias: 0.98,
                    ease_in_out: false,
                },
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.5,
                    start_fade_out: 0.5,
                    end_fade_out: 1.0,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 2.0,
                max_length: 5.0,
                length_fade_in: 0.2,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    let make_crit_impact = |name: &str, c1: [f32; 3], c2: [f32; 3]| ParticleSystemDef {
        name: name.into(),
        mat_idx: glow_mat,
        max_particles: 32,
        default_radius: 5.0,
        default_color: [1.0; 3],
        default_alpha: 1.0,
        sort_particles: false,
        emitters: vec![EmitterDef::Instantaneous {
            num_to_emit: 12,
            start_time: 0.0,
        }],
        inits: vec![
            InitDef::ColorRandom { c1, c2 },
            InitDef::PositionWithinSphereCp1 {
                dist_min: 0.0,
                dist_max: 0.0,
                dist_bias: [1.0; 3],
                speed_min: 24.0,
                speed_max: 95.0,
                speed_exp: 1.0,
                local_coords: false,
            },
            InitDef::LifetimeRandom {
                min: 0.1,
                max: 0.65,
                exp: 1.0,
            },
            InitDef::RadiusRandom {
                min: 0.1,
                max: 0.5,
                exp: 1.0,
            },
        ],
        ops: vec![
            OpDef::MovementBasic {
                gravity: [0.0, 0.0, -200.0],
                drag: 0.03,
            },
            OpDef::RadiusScale {
                start_time: 0.0,
                end_time: 1.0,
                start_scale: 32.0,
                end_scale: 1.0,
                bias: 0.98,
                ease_in_out: false,
            },
            OpDef::AlphaFadeAndDecay {
                start_alpha: 1.0,
                end_alpha: 0.0,
                start_fade_in: 0.0,
                end_fade_in: 0.5,
                start_fade_out: 0.5,
                end_fade_out: 1.0,
            },
        ],
        renderers: vec![RenderDef::SpriteTrail {
            min_length: 0.0,
            max_length: 2.0,
            length_fade_in: 0.1,
        }],
        has_collision: false,
        collision_bounce: 0.0,
        children: Vec::new(),
    };

    let imp_red_idx = put_sys(
        systems,
        by_name,
        "bullet_impact1_red_crit",
        make_crit_impact(
            "bullet_impact1_red_crit",
            [253.0 / 255.0, 126.0 / 255.0, 1.0 / 255.0],
            [176.0 / 255.0, 65.0 / 255.0, 5.0 / 255.0],
        ),
    );
    let imp_blu_idx = put_sys(
        systems,
        by_name,
        "bullet_impact1_blue_crit",
        make_crit_impact(
            "bullet_impact1_blue_crit",
            [64.0 / 255.0, 140.0 / 255.0, 1.0],
            [10.0 / 255.0, 60.0 / 255.0, 220.0 / 255.0],
        ),
    );

    let gold1 = [255.0 / 255.0, 201.0 / 255.0, 138.0 / 255.0];
    let gold2 = [255.0 / 255.0, 234.0 / 255.0, 151.0 / 255.0];
    let crit_r1 = [1.0, 0.0, 24.0 / 255.0];
    let crit_r2 = [1.0, 2.0 / 255.0, 2.0 / 255.0];
    let crit_b1 = [0.0, 30.0 / 255.0, 1.0];
    let crit_b2 = [2.0 / 255.0, 38.0 / 255.0, 1.0];

    let core_idx = put_sys(
        systems,
        by_name,
        "bullet_tracer01",
        make_streak("bullet_tracer01", 5000.0, 5000.0, 3.0, 3.0, 5000.0, 1.0, gold1, gold2, Vec::new()),
    );
    put_sys(
        systems,
        by_name,
        "bullet_tracer01_red",
        make_streak("bullet_tracer01_red", 5000.0, 5000.0, 2.0, 2.0, 5000.0, 1.0, gold1, gold2, Vec::new()),
    );
    put_sys(
        systems,
        by_name,
        "bullet_tracer01_blue",
        make_streak("bullet_tracer01_blue", 5000.0, 5000.0, 3.0, 3.0, 5000.0, 1.0, gold1, gold2, Vec::new()),
    );
    put_sys(
        systems,
        by_name,
        "bullet_tracer01_red_crit",
        make_streak("bullet_tracer01_red_crit", 5000.0, 5000.0, 7.0, 7.0, 5000.0, 200.0 / 255.0, crit_r1, crit_r2, vec![(core_idx, 0.0), (imp_red_idx, 0.0)]),
    );
    put_sys(
        systems,
        by_name,
        "bullet_tracer01_blue_crit",
        make_streak("bullet_tracer01_blue_crit", 5000.0, 5000.0, 7.0, 7.0, 5000.0, 200.0 / 255.0, crit_b1, crit_b2, vec![(core_idx, 0.0), (imp_blu_idx, 0.0)]),
    );

    let sg_r = put_sys(
        systems,
        by_name,
        "bullet_scattergun_tracer01_red",
        make_streak("bullet_scattergun_tracer01_red", 3000.0, 6000.0, 1.0, 2.0, 500.0, 1.0, gold1, gold2, vec![(sg_impact_idx, 0.0)]),
    );
    let sg_b = put_sys(
        systems,
        by_name,
        "bullet_scattergun_tracer01_blue",
        make_streak("bullet_scattergun_tracer01_blue", 3000.0, 6000.0, 2.0, 3.0, 500.0, 1.0, gold1, gold2, vec![(sg_impact_idx, 0.0)]),
    );
    put_sys(
        systems,
        by_name,
        "bullet_scattergun_tracer01_red_crit",
        make_streak("bullet_scattergun_tracer01_red_crit", 3000.0, 6000.0, 3.0, 6.0, 700.0, 1.0, [1.0, 0.0, 0.0], [1.0, 0.4, 0.0], vec![(sg_r, 0.0), (imp_red_idx, 0.0)]),
    );
    put_sys(
        systems,
        by_name,
        "bullet_scattergun_tracer01_blue_crit",
        make_streak("bullet_scattergun_tracer01_blue_crit", 3000.0, 6000.0, 3.0, 6.0, 700.0, 1.0, crit_b1, crit_b2, vec![(sg_b, 0.0), (imp_blu_idx, 0.0)]),
    );

    let sh_r = put_sys(
        systems,
        by_name,
        "bullet_shotgun_tracer01_red",
        make_streak("bullet_shotgun_tracer01_red", 6000.0, 8000.0, 2.0, 2.0, 5000.0, 1.0, gold1, gold2, Vec::new()),
    );
    let sh_b = put_sys(
        systems,
        by_name,
        "bullet_shotgun_tracer01_blue",
        make_streak("bullet_shotgun_tracer01_blue", 6000.0, 8000.0, 3.0, 3.0, 5000.0, 1.0, gold1, gold2, Vec::new()),
    );
    put_sys(
        systems,
        by_name,
        "bullet_shotgun_tracer01_red_crit",
        make_streak("bullet_shotgun_tracer01_red_crit", 6000.0, 8000.0, 6.0, 6.0, 5000.0, 1.0, [1.0, 0.0, 0.0], [247.0 / 255.0, 114.0 / 255.0, 6.0 / 255.0], vec![(sh_r, 0.0), (imp_red_idx, 0.0)]),
    );
    put_sys(
        systems,
        by_name,
        "bullet_shotgun_tracer01_blue_crit",
        make_streak("bullet_shotgun_tracer01_blue_crit", 6000.0, 8000.0, 6.0, 6.0, 5000.0, 1.0, crit_b1, crit_b2, vec![(sh_b, 0.0), (imp_blu_idx, 0.0)]),
    );

    let p_r = put_sys(
        systems,
        by_name,
        "bullet_pistol_tracer01_red",
        make_streak("bullet_pistol_tracer01_red", 8000.0, 8000.0, 2.0, 2.0, 5000.0, 1.0, gold1, gold2, Vec::new()),
    );
    let p_b = put_sys(
        systems,
        by_name,
        "bullet_pistol_tracer01_blue",
        make_streak("bullet_pistol_tracer01_blue", 8000.0, 8000.0, 3.0, 3.0, 5000.0, 1.0, gold1, gold2, Vec::new()),
    );
    put_sys(
        systems,
        by_name,
        "bullet_pistol_tracer01_red_crit",
        make_streak("bullet_pistol_tracer01_red_crit", 8000.0, 8000.0, 6.0, 6.0, 5000.0, 1.0, [1.0, 0.0, 0.0], [247.0 / 255.0, 114.0 / 255.0, 6.0 / 255.0], vec![(p_r, 0.0), (imp_red_idx, 0.0)]),
    );
    put_sys(
        systems,
        by_name,
        "bullet_pistol_tracer01_blue_crit",
        make_streak("bullet_pistol_tracer01_blue_crit", 8000.0, 8000.0, 6.0, 6.0, 5000.0, 1.0, crit_b1, crit_b2, vec![(p_b, 0.0), (imp_blu_idx, 0.0)]),
    );
}

/// Restore untouched vanilla TF2 `particles/medicgun_beam.pcf` & `particles/medicgun_attrib.pcf`
/// whenever a local FPS mod / preloader stripped `medicgun_beam.pcf` (detected by `medicgun_beam_red`
/// having `< 7` children or `medicgun_beam_red_trail_stage1.max_particles <= 32`).
/// Every parameter matches Valve's untouched stock `.pcf` 1:1 and uses TF2's authentic VMTs/VTFs:
/// `effects/medicbeam_curl.vmt` (`srgb?$overbrightfactor 3`), `effects/healsign.vmt`,
/// `effects/sc_softglow.vmt` (`$maxsize .35`), `effects/sc_electric1.vmt`, and `effects/glowdrip.vmt`.
fn ensure_vanilla_medicgun_beam<F: FnMut(&str) -> usize>(
    systems: &mut Vec<ParticleSystemDef>,
    by_name: &mut FxHashMap<String, usize>,
    resolve_vmt: &mut F,
) {
    let beam_stripped = by_name
        .get("medicgun_beam_red")
        .and_then(|&i| systems.get(i))
        .is_none_or(|s| s.children.len() < 7)
        || by_name
            .get("medicgun_beam_red_trail_stage1")
            .and_then(|&i| systems.get(i))
            .is_none_or(|s| s.max_particles <= 32)
        || by_name
            .get("medicgun_beam_red_invun")
            .and_then(|&i| systems.get(i))
            .is_none_or(|s| s.children.len() < 8);
    let attrib_stripped = by_name
        .get("medicgun_beam_attrib_overheal_red")
        .and_then(|&i| systems.get(i))
        .is_none_or(|s| s.max_particles <= 4);

    if !beam_stripped && !attrib_stripped {
        return;
    }

    let put_sys = |systems: &mut Vec<ParticleSystemDef>,
                   by_name: &mut FxHashMap<String, usize>,
                   key: &str,
                   def: ParticleSystemDef|
     -> usize {
        if let Some(&idx) = by_name.get(key) {
            systems[idx] = def;
            idx
        } else {
            let idx = systems.len();
            systems.push(def);
            by_name.insert(key.to_string(), idx);
            idx
        }
    };

    let rgb = |r: u8, g: u8, b: u8| [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];
    let sprite0 = || {
        vec![RenderDef::AnimatedSprites {
            anim_rate: 0.1,
            use_fps: false,
            fit_lifetime: false,
            orientation_type: 0,
        }]
    };

    if beam_stripped {
        let curl_mat = resolve_vmt("effects/medicbeam_curl.vmt");
        let heal_mat = resolve_vmt("effects/healsign.vmt");
        let glow_mat = resolve_vmt("effects/sc_softglow.vmt");
        let elec_mat = resolve_vmt("effects/sc_electric1.vmt");

        let make_drips = |name: &str, c1: [f32; 3], c2: [f32; 3], fade: [f32; 3], bulge: f32| {
            ParticleSystemDef {
                name: name.into(),
                mat_idx: heal_mat,
                max_particles: 8,
                default_radius: 5.0,
                default_color: [1.0; 3],
                default_alpha: 1.0,
                sort_particles: true,
                emitters: vec![EmitterDef::Continuous {
                    rate: 5.0,
                    start_time: 0.0,
                    duration: 0.0,
                }],
                inits: vec![
                    InitDef::LifetimeRandom { min: 1.0, max: 1.0, exp: 1.0 },
                    InitDef::AlphaRandom { min: 1.0, max: 1.0, exp: 1.0 },
                    InitDef::RadiusRandom { min: 0.5, max: 1.0, exp: 1.0 },
                    InitDef::ColorRandom { c1, c2 },
                    InitDef::TrailLengthRandom { min: 0.2, max: 0.2, exp: 1.0 },
                    InitDef::PositionAlongPathRandom {
                        path: PathParams {
                            start_cp: 0,
                            end_cp: 1,
                            mid_point: 0.1,
                            bulge,
                            bulge_control: 1,
                        },
                        max_dist: 0.0,
                    },
                ],
                ops: vec![
                    OpDef::MovementBasic { gravity: [0.0; 3], drag: 0.0 },
                    OpDef::RadiusScale {
                        start_time: 0.0,
                        end_time: 1.0,
                        start_scale: 7.0,
                        end_scale: 1.0,
                        bias: 0.6,
                        ease_in_out: false,
                    },
                    OpDef::AlphaFadeAndDecay {
                        start_alpha: 0.0,
                        end_alpha: 0.0,
                        start_fade_in: 0.0,
                        end_fade_in: 0.2,
                        start_fade_out: 0.2,
                        end_fade_out: 1.0,
                    },
                    OpDef::ColorFade {
                        target: fade,
                        start_time: 0.0,
                        end_time: 1.0,
                        ease_in_out: true,
                    },
                ],
                renderers: sprite0(),
                has_collision: false,
                collision_bounce: 0.0,
                children: Vec::new(),
            }
        };

        let make_muzzle =
            |name: &str, c1: [f32; 3], c2: [f32; 3], fade: [f32; 3], a_min: f32, a_max: f32| {
                ParticleSystemDef {
                    name: name.into(),
                    mat_idx: glow_mat,
                    max_particles: 40,
                    default_radius: 5.0,
                    default_color: [1.0; 3],
                    default_alpha: 1.0,
                    sort_particles: true,
                    emitters: vec![EmitterDef::Continuous {
                        rate: 32.0,
                        start_time: 0.0,
                        duration: 0.0,
                    }],
                    inits: vec![
                        InitDef::PositionWithinSphere {
                            dist_min: 0.0,
                            dist_max: 0.0,
                            dist_bias: [1.0; 3],
                            speed_min: 6.0,
                            speed_max: 9.0,
                            speed_exp: 1.0,
                            local_speed_min: [0.0; 3],
                            local_speed_max: [0.0; 3],
                            local_coords: false,
                        },
                        InitDef::LifetimeRandom { min: 0.5, max: 1.0, exp: 0.0 },
                        InitDef::RadiusRandom { min: 1.0, max: 2.0, exp: 1.0 },
                        InitDef::ColorRandom { c1, c2 },
                        InitDef::AlphaRandom { min: a_min, max: a_max, exp: 1.0 },
                    ],
                    ops: vec![
                        OpDef::MovementBasic { gravity: [0.0; 3], drag: 0.0 },
                        OpDef::ColorFade {
                            target: fade,
                            start_time: 0.0,
                            end_time: 1.0,
                            ease_in_out: true,
                        },
                        OpDef::AlphaFadeAndDecay {
                            start_alpha: 0.5,
                            end_alpha: 0.0,
                            start_fade_in: 0.0,
                            end_fade_in: 0.5,
                            start_fade_out: 0.6,
                            end_fade_out: 1.0,
                        },
                        OpDef::RadiusScale {
                            start_time: 0.0,
                            end_time: 1.0,
                            start_scale: 3.0,
                            end_scale: 1.0,
                            bias: 0.05,
                            ease_in_out: false,
                        },
                        OpDef::MovementLockToCp {
                            start_fadeout_min: 1.0,
                            start_fadeout_max: 1.0,
                            end_fadeout_min: 1.0,
                            end_fadeout_max: 1.0,
                            lock_rotation: false,
                        },
                    ],
                    renderers: sprite0(),
                    has_collision: false,
                    collision_bounce: 0.0,
                    children: Vec::new(),
                }
            };

        let make_healing = |name: &str, c1: [f32; 3], c2: [f32; 3], fade: [f32; 3]| {
            ParticleSystemDef {
                name: name.into(),
                mat_idx: glow_mat,
                max_particles: 12,
                default_radius: 5.0,
                default_color: [1.0; 3],
                default_alpha: 1.0,
                sort_particles: true,
                emitters: vec![EmitterDef::Continuous {
                    rate: 5.0,
                    start_time: 0.0,
                    duration: 0.0,
                }],
                inits: vec![
                    InitDef::PositionWithinSphereCp1 {
                        dist_min: 0.0,
                        dist_max: 0.0,
                        dist_bias: [1.0; 3],
                        speed_min: 3.0,
                        speed_max: 9.0,
                        speed_exp: 1.0,
                        local_coords: false,
                    },
                    InitDef::LifetimeRandom { min: 2.0, max: 2.0, exp: 0.0 },
                    InitDef::RadiusRandom { min: 2.0, max: 4.0, exp: 1.0 },
                    InitDef::ColorRandom { c1, c2 },
                    InitDef::AlphaRandom {
                        min: 64.0 / 255.0,
                        max: 78.0 / 255.0,
                        exp: 1.0,
                    },
                ],
                ops: vec![
                    OpDef::MovementBasic {
                        gravity: [0.0, 0.0, 5.0],
                        drag: 0.0,
                    },
                    OpDef::ColorFade {
                        target: fade,
                        start_time: 0.0,
                        end_time: 1.0,
                        ease_in_out: true,
                    },
                    OpDef::AlphaFadeAndDecay {
                        start_alpha: 0.0,
                        end_alpha: 0.0,
                        start_fade_in: 0.0,
                        end_fade_in: 0.5,
                        start_fade_out: 0.6,
                        end_fade_out: 1.0,
                    },
                    OpDef::RadiusScale {
                        start_time: 0.0,
                        end_time: 1.0,
                        start_scale: 5.0,
                        end_scale: 1.0,
                        bias: 0.05,
                        ease_in_out: false,
                    },
                    OpDef::MovementLockToCp1 {
                        start_fadeout_min: 1.0,
                        start_fadeout_max: 1.0,
                        end_fadeout_min: 1.0,
                        end_fadeout_max: 1.0,
                        lock_rotation: false,
                    },
                ],
                renderers: sprite0(),
                has_collision: false,
                collision_bounce: 0.0,
                children: Vec::new(),
            }
        };

        let make_pluses = |name: &str,
                           max_p: usize,
                           rate: f32,
                           rmin: f32,
                           rmax: f32,
                           c1: [f32; 3],
                           c2: [f32; 3],
                           fade: [f32; 3],
                           max_d: f32,
                           bulge: f32| {
            ParticleSystemDef {
                name: name.into(),
                mat_idx: heal_mat,
                max_particles: max_p,
                default_radius: 5.0,
                default_color: [1.0; 3],
                default_alpha: 1.0,
                sort_particles: true,
                emitters: vec![EmitterDef::Continuous {
                    rate,
                    start_time: 0.0,
                    duration: 0.0,
                }],
                inits: vec![
                    InitDef::PositionWithinSphere {
                        dist_min: 3.0,
                        dist_max: 4.0,
                        dist_bias: [1.0; 3],
                        speed_min: 0.0,
                        speed_max: 0.0,
                        speed_exp: 1.0,
                        local_speed_min: [0.0; 3],
                        local_speed_max: [0.0; 3],
                        local_coords: true,
                    },
                    InitDef::LifetimeRandom { min: 1.5, max: 1.5, exp: 1.0 },
                    InitDef::AlphaRandom { min: 1.0, max: 1.0, exp: 1.0 },
                    InitDef::RadiusRandom { min: rmin, max: rmax, exp: 1.0 },
                    InitDef::ColorRandom { c1, c2 },
                    InitDef::TrailLengthRandom { min: 0.05, max: 0.05, exp: 1.0 },
                ],
                ops: vec![
                    OpDef::MovementBasic { gravity: [0.0; 3], drag: 0.0 },
                    OpDef::RadiusScale {
                        start_time: 0.0,
                        end_time: 1.0,
                        start_scale: 7.0,
                        end_scale: 1.0,
                        bias: 0.6,
                        ease_in_out: false,
                    },
                    OpDef::AlphaFadeAndDecay {
                        start_alpha: 0.0,
                        end_alpha: 0.0,
                        start_fade_in: 0.0,
                        end_fade_in: 0.2,
                        start_fade_out: 0.2,
                        end_fade_out: 1.0,
                    },
                    OpDef::ColorFade {
                        target: fade,
                        start_time: 0.0,
                        end_time: 1.0,
                        ease_in_out: true,
                    },
                    OpDef::TwistAroundAxis {
                        amount: 512.0,
                        axis: [1.0, 0.0, 0.0],
                        local_space: false,
                    },
                    OpDef::ConstrainDistanceToPath {
                        path: PathParams {
                            start_cp: 0,
                            end_cp: 1,
                            mid_point: 0.1,
                            bulge,
                            bulge_control: 1,
                        },
                        min_dist: 1.0,
                        max_dist0: max_d,
                        max_dist_mid: -1.0,
                        max_dist1: -1.0,
                        travel_time: 1.0,
                    },
                ],
                renderers: sprite0(),
                has_collision: false,
                collision_bounce: 0.0,
                children: Vec::new(),
            }
        };

        #[allow(clippy::too_many_arguments)]
        let make_trail = |name: &str,
                          max_p: usize,
                          rate: f32,
                          dur: f32,
                          life: f32,
                          rad: f32,
                          c1: [f32; 3],
                          c2: [f32; 3],
                          fade: [f32; 3],
                          drag: f32,
                          end_scale: f32,
                          end_fade_in: f32,
                          remap_max: Option<f32>,
                          spin_deg: f32,
                          twist: f32,
                          bulge: f32,
                          travel: f32| {
            let mut ops = vec![
                OpDef::MovementBasic { gravity: [0.0; 3], drag },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 6.0,
                    end_scale,
                    bias: 0.6,
                    ease_in_out: false,
                },
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in,
                    start_fade_out: 0.9,
                    end_fade_out: 1.0,
                },
                OpDef::ColorFade {
                    target: fade,
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
            ];
            if let Some(rm) = remap_max {
                ops.push(OpDef::RemapScalar {
                    in_field: 8,
                    in_min: 0.0,
                    in_max: rm,
                    out_field: 7,
                    out_min: 0.8,
                    out_max: 0.0,
                });
            }
            if spin_deg > 0.0 {
                ops.push(OpDef::RotationSpinRoll {
                    spin_deg_min: 0.0,
                    spin_deg,
                });
            }
            ops.push(OpDef::TwistAroundAxis {
                amount: twist,
                axis: [1.0, 0.0, 0.0],
                local_space: false,
            });
            ops.push(OpDef::ConstrainDistanceToPath {
                path: PathParams {
                    start_cp: 0,
                    end_cp: 1,
                    mid_point: 0.1,
                    bulge,
                    bulge_control: 1,
                },
                min_dist: 16.0,
                max_dist0: 16.0,
                max_dist_mid: -1.0,
                max_dist1: -1.0,
                travel_time: travel,
            });
            ParticleSystemDef {
                name: name.into(),
                mat_idx: curl_mat,
                max_particles: max_p,
                default_radius: 5.0,
                default_color: [1.0; 3],
                default_alpha: 1.0,
                sort_particles: true,
                emitters: vec![EmitterDef::Continuous {
                    rate,
                    start_time: 0.0,
                    duration: dur,
                }],
                inits: vec![
                    InitDef::PositionWithinSphereCp1 {
                        dist_min: 0.1,
                        dist_max: 0.1,
                        dist_bias: [1.0, 0.0, 1.0],
                        speed_min: 111.0,
                        speed_max: 111.0,
                        speed_exp: 1.0,
                        local_coords: true,
                    },
                    InitDef::LifetimeRandom { min: life, max: life, exp: 1.0 },
                    InitDef::AlphaRandom {
                        min: 200.0 / 255.0,
                        max: 200.0 / 255.0,
                        exp: 1.0,
                    },
                    InitDef::RadiusRandom { min: rad, max: rad, exp: 1.0 },
                    InitDef::ColorRandom { c1, c2 },
                    InitDef::TrailLengthRandom { min: 0.05, max: 0.05, exp: 1.0 },
                    InitDef::RemapInitialScalar {
                        start_time: -1.0,
                        end_time: -1.0,
                        in_field: 8,
                        in_min: 0.0,
                        in_max: 1000.0,
                        out_field: 4,
                        out_min: 0.0,
                        out_max: 8000.0,
                        scale_initial: false,
                        active_range: false,
                    },
                ],
                ops,
                renderers: sprite0(),
                has_collision: false,
                collision_bounce: 0.0,
                children: Vec::new(),
            }
        };

        let make_invunglow =
            |name: &str, max_p: usize, c1: [f32; 3], c2: [f32; 3], fade: [f32; 3]| {
                ParticleSystemDef {
                    name: name.into(),
                    mat_idx: glow_mat,
                    max_particles: max_p,
                    default_radius: 5.0,
                    default_color: [1.0; 3],
                    default_alpha: 1.0,
                    sort_particles: true,
                    emitters: vec![EmitterDef::Continuous {
                        rate: 32.0,
                        start_time: 0.0,
                        duration: 0.0,
                    }],
                    inits: vec![
                        InitDef::PositionWithinSphereCp1 {
                            dist_min: 0.1,
                            dist_max: 0.1,
                            dist_bias: [1.0, 0.0, 1.0],
                            speed_min: 111.0,
                            speed_max: 111.0,
                            speed_exp: 1.0,
                            local_coords: true,
                        },
                        InitDef::LifetimeRandom { min: 1.3, max: 1.3, exp: 1.0 },
                        InitDef::AlphaRandom { min: 1.0, max: 1.0, exp: 1.0 },
                        InitDef::RadiusRandom { min: 0.5, max: 0.5, exp: 1.0 },
                        InitDef::ColorRandom { c1, c2 },
                        InitDef::TrailLengthRandom { min: 0.1, max: 0.2, exp: 1.0 },
                    ],
                    ops: vec![
                        OpDef::MovementBasic { gravity: [0.0; 3], drag: 0.2 },
                        OpDef::AlphaFadeAndDecay {
                            start_alpha: 0.0,
                            end_alpha: 0.0,
                            start_fade_in: 0.0,
                            end_fade_in: 0.2,
                            start_fade_out: 0.9,
                            end_fade_out: 1.0,
                        },
                        OpDef::ColorFade {
                            target: fade,
                            start_time: 0.0,
                            end_time: 1.0,
                            ease_in_out: true,
                        },
                        OpDef::RotationSpinRoll {
                            spin_deg_min: 0.0,
                            spin_deg: 96.0,
                        },
                        OpDef::OscillateScalar {
                            field: 3,
                            rate_min: 50.0,
                            rate_max: 50.0,
                            freq_min: 1.0,
                            freq_max: 1.0,
                            proportional: false,
                            start_end_proportional: true,
                            start_time_min: 0.0,
                            start_time_max: 0.0,
                            end_time_min: 1.0,
                            end_time_max: 1.0,
                            osc_mult: 2.0,
                            osc_add: 0.5,
                        },
                        OpDef::TwistAroundAxis {
                            amount: 512.0,
                            axis: [1.0, 0.0, 0.0],
                            local_space: false,
                        },
                        OpDef::ConstrainDistanceToPath {
                            path: PathParams {
                                start_cp: 0,
                                end_cp: 1,
                                mid_point: 0.1,
                                bulge: 1.3,
                                bulge_control: 1,
                            },
                            min_dist: 16.0,
                            max_dist0: 16.0,
                            max_dist_mid: -1.0,
                            max_dist1: -1.0,
                            travel_time: 1.0,
                        },
                    ],
                    renderers: sprite0(),
                    has_collision: false,
                    collision_bounce: 0.0,
                    children: Vec::new(),
                }
            };

        let make_invulnbright = |name: &str, c1: [f32; 3], c2: [f32; 3], fade: [f32; 3]| {
            ParticleSystemDef {
                name: name.into(),
                mat_idx: glow_mat,
                max_particles: 8,
                default_radius: 5.0,
                default_color: [1.0; 3],
                default_alpha: 1.0,
                sort_particles: true,
                emitters: vec![EmitterDef::Continuous {
                    rate: 5.0,
                    start_time: 0.0,
                    duration: 0.0,
                }],
                inits: vec![
                    InitDef::ColorRandom { c1, c2 },
                    InitDef::AlphaRandom {
                        min: 128.0 / 255.0,
                        max: 64.0 / 255.0,
                        exp: 1.0,
                    },
                    InitDef::PositionWithinSphereCp1 {
                        dist_min: 0.0,
                        dist_max: 0.0,
                        dist_bias: [1.0; 3],
                        speed_min: 0.0,
                        speed_max: 0.0,
                        speed_exp: 1.0,
                        local_coords: false,
                    },
                    InitDef::RadiusRandom { min: 3.0, max: 3.0, exp: 1.0 },
                    InitDef::PositionModifyOffset {
                        min: [0.0, 0.0, -50.0],
                        max: [0.0, 0.0, -50.0],
                        local_space: false,
                    },
                    InitDef::LifetimeRandom { min: 1.0, max: 1.0, exp: 1.0 },
                ],
                ops: vec![
                    OpDef::MovementBasic { gravity: [0.0; 3], drag: 0.0 },
                    OpDef::AlphaFadeAndDecay {
                        start_alpha: 0.0,
                        end_alpha: 0.0,
                        start_fade_in: 0.0,
                        end_fade_in: 0.5,
                        start_fade_out: 0.5,
                        end_fade_out: 1.0,
                    },
                    OpDef::ColorFade {
                        target: fade,
                        start_time: 0.0,
                        end_time: 1.0,
                        ease_in_out: true,
                    },
                    OpDef::MovementLockToCp1 {
                        start_fadeout_min: 1.0,
                        start_fadeout_max: 1.0,
                        end_fadeout_min: 1.0,
                        end_fadeout_max: 1.0,
                        lock_rotation: false,
                    },
                    OpDef::RadiusScale {
                        start_time: 0.0,
                        end_time: 1.0,
                        start_scale: 8.0,
                        end_scale: 15.0,
                        bias: 0.5,
                        ease_in_out: false,
                    },
                ],
                renderers: vec![RenderDef::AnimatedSprites {
                    anim_rate: 0.1,
                    use_fps: false,
                    fit_lifetime: false,
                    orientation_type: 2,
                }],
                has_collision: false,
                collision_bounce: 0.0,
                children: Vec::new(),
            }
        };

        let make_fullcharge =
            |name: &str, c1: [f32; 3], c2: [f32; 3], fade: [f32; 3], spin_deg: f32, muzzle_child: usize| {
                let mut ops = vec![
                    OpDef::MovementBasic { gravity: [0.0; 3], drag: 0.0 },
                    OpDef::ColorFade {
                        target: fade,
                        start_time: 0.0,
                        end_time: 1.0,
                        ease_in_out: true,
                    },
                    OpDef::AlphaFadeAndDecay {
                        start_alpha: 0.0,
                        end_alpha: 0.0,
                        start_fade_in: 0.0,
                        end_fade_in: 0.1,
                        start_fade_out: 0.6,
                        end_fade_out: 1.0,
                    },
                    OpDef::RadiusScale {
                        start_time: 0.0,
                        end_time: 1.0,
                        start_scale: 4.0,
                        end_scale: 1.0,
                        bias: 0.1,
                        ease_in_out: false,
                    },
                    OpDef::MovementLockToCp {
                        start_fadeout_min: 1.0,
                        start_fadeout_max: 1.0,
                        end_fadeout_min: 1.0,
                        end_fadeout_max: 1.0,
                        lock_rotation: false,
                    },
                ];
                if spin_deg > 0.0 {
                    ops.push(OpDef::RotationSpinRoll {
                        spin_deg_min: 0.0,
                        spin_deg,
                    });
                }
                ParticleSystemDef {
                    name: name.into(),
                    mat_idx: elec_mat,
                    max_particles: 10,
                    default_radius: 5.0,
                    default_color: [1.0; 3],
                    default_alpha: 1.0,
                    sort_particles: true,
                    emitters: vec![EmitterDef::Continuous {
                        rate: 8.0,
                        start_time: 0.0,
                        duration: 0.0,
                    }],
                    inits: vec![
                        InitDef::PositionWithinSphere {
                            dist_min: 0.0,
                            dist_max: 0.0,
                            dist_bias: [1.0; 3],
                            speed_min: 12.0,
                            speed_max: 12.0,
                            speed_exp: 1.0,
                            local_speed_min: [0.0; 3],
                            local_speed_max: [0.0; 3],
                            local_coords: false,
                        },
                        InitDef::LifetimeRandom { min: 0.1, max: 1.0, exp: 0.0 },
                        InitDef::RadiusRandom { min: 2.0, max: 3.0, exp: 1.0 },
                        InitDef::ColorRandom { c1, c2 },
                        InitDef::AlphaRandom {
                            min: 43.0 / 255.0,
                            max: 1.0,
                            exp: 1.0,
                        },
                        InitDef::RotationRandom {
                            initial: 0.0,
                            off_min: 0.0,
                            off_max: 360.0,
                            exp: 1.0,
                        },
                    ],
                    ops,
                    renderers: sprite0(),
                    has_collision: false,
                    collision_bounce: 0.0,
                    children: vec![(muzzle_child, 0.0)],
                }
            };

        let make_container = |name: &str, children: Vec<(usize, f32)>| ParticleSystemDef {
            name: name.into(),
            mat_idx: heal_mat,
            max_particles: 0,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: Vec::new(),
            inits: Vec::new(),
            ops: Vec::new(),
            renderers: Vec::new(),
            has_collision: false,
            collision_bounce: 0.0,
            children,
        };

        // RED child systems
        let r_drips = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_drips",
            make_drips("medicgun_beam_red_drips", rgb(223, 0, 0), rgb(255, 102, 0), rgb(255, 90, 0), 1.0),
        );
        let r_muzzle = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_muzzle",
            make_muzzle(
                "medicgun_beam_red_muzzle",
                rgb(255, 102, 55),
                rgb(255, 50, 50),
                rgb(255, 84, 0),
                16.0 / 255.0,
                64.0 / 255.0,
            ),
        );
        let r_pluses = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_pluses",
            make_pluses(
                "medicgun_beam_red_pluses",
                24,
                12.0,
                0.1,
                1.0,
                rgb(223, 0, 0),
                rgb(255, 102, 0),
                rgb(255, 90, 0),
                16.0,
                1.0,
            ),
        );
        let r_healing = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_healing",
            make_healing("medicgun_beam_red_healing", rgb(255, 106, 106), rgb(174, 0, 0), rgb(135, 0, 0)),
        );
        let r_s1 = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_trail_stage1",
            make_trail(
                "medicgun_beam_red_trail_stage1",
                160, 750.0, 0.75, 0.2, 1.0,
                rgb(255, 90, 90), rgb(255, 126, 93), rgb(255, 90, 0),
                0.1, 1.0, 0.2, Some(0.75), 0.0, 1024.0, 1.2, 0.2,
            ),
        );
        let r_s2 = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_trail_stage2",
            make_trail(
                "medicgun_beam_red_trail_stage2",
                130, 300.0, 1.0, 0.4, 2.0,
                rgb(255, 90, 90), rgb(255, 126, 93), rgb(255, 90, 0),
                0.1, 1.0, 0.2, Some(1.0), 0.0, 512.0, 1.3, 0.5,
            ),
        );
        let r_s3 = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_trail_stage3",
            make_trail(
                "medicgun_beam_red_trail_stage3",
                166, 150.0, 0.0, 1.0, 2.0,
                rgb(255, 90, 90), rgb(255, 126, 93), rgb(255, 90, 0),
                0.5, 1.0, 0.2, None, 0.0, 512.0, 1.3, 1.0,
            ),
        );
        let r_invunglow = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_invunglow",
            make_invunglow(
                "medicgun_beam_red_invunglow",
                64,
                rgb(255, 0, 0),
                rgb(255, 96, 0),
                rgb(255, 136, 48),
            ),
        );
        let r_invulnbright = put_sys(
            systems,
            by_name,
            "medicgun_beam_red_invulnbright",
            make_invulnbright(
                "medicgun_beam_red_invulnbright",
                rgb(255, 144, 0),
                rgb(255, 42, 0),
                rgb(112, 0, 0),
            ),
        );

        put_sys(
            systems,
            by_name,
            "medicgun_beam_red",
            make_container(
                "medicgun_beam_red",
                vec![
                    (r_drips, 0.0),
                    (r_muzzle, 0.0),
                    (r_pluses, 0.0),
                    (r_healing, 0.0),
                    (r_s1, 0.0),
                    (r_s2, 0.0),
                    (r_s3, 0.0),
                ],
            ),
        );
        put_sys(
            systems,
            by_name,
            "medicgun_beam_red_invun",
            make_container(
                "medicgun_beam_red_invun",
                vec![
                    (r_drips, 0.0),
                    (r_pluses, 0.0),
                    (r_muzzle, 0.0),
                    (r_s1, 0.0),
                    (r_s2, 0.0),
                    (r_s3, 0.0),
                    (r_invulnbright, 0.0),
                    (r_invunglow, 0.0),
                ],
            ),
        );
        put_sys(
            systems,
            by_name,
            "medicgun_invulnstatus_fullcharge_red",
            make_fullcharge(
                "medicgun_invulnstatus_fullcharge_red",
                rgb(255, 108, 0),
                rgb(255, 131, 131),
                rgb(168, 0, 0),
                0.0,
                r_muzzle,
            ),
        );

        // BLU child systems
        let b_drips = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_drips",
            make_drips("medicgun_beam_blue_drips", rgb(0, 60, 255), rgb(0, 168, 255), rgb(95, 87, 255), 1.3),
        );
        let b_muzzle = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_muzzle",
            make_muzzle(
                "medicgun_beam_blue_muzzle",
                rgb(106, 141, 255),
                rgb(131, 143, 255),
                rgb(0, 120, 255),
                64.0 / 255.0,
                96.0 / 255.0,
            ),
        );
        let b_pluses = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_pluses",
            make_pluses(
                "medicgun_beam_blue_pluses",
                16,
                7.0,
                0.5,
                1.5,
                rgb(5, 99, 255),
                rgb(70, 87, 255),
                rgb(0, 114, 255),
                12.0,
                1.3,
            ),
        );
        let b_healing = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_healing",
            make_healing("medicgun_beam_blue_healing", rgb(106, 141, 255), rgb(131, 143, 255), rgb(0, 120, 255)),
        );
        let b_s1 = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_trail_stage1",
            make_trail(
                "medicgun_beam_blue_trail_stage1",
                160, 750.0, 0.75, 0.2, 1.0,
                rgb(116, 152, 255), rgb(0, 159, 165), rgb(48, 141, 255),
                0.1, 1.0, 0.2, Some(0.75), 0.0, 1024.0, 1.2, 0.2,
            ),
        );
        let b_s2 = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_trail_stage2",
            make_trail(
                "medicgun_beam_blue_trail_stage2",
                130, 300.0, 1.0, 0.4, 2.0,
                rgb(0, 159, 165), rgb(116, 152, 255), rgb(48, 141, 255),
                0.1, 1.0, 0.2, Some(1.0), 0.0, 512.0, 1.3, 0.5,
            ),
        );
        let b_s3 = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_trail_stage3",
            make_trail(
                "medicgun_beam_blue_trail_stage3",
                166, 150.0, 0.0, 1.0, 2.0,
                rgb(116, 152, 255), rgb(0, 159, 165), rgb(48, 141, 255),
                0.3, 2.5, 0.1, None, 96.0, 512.0, 1.3, 1.0,
            ),
        );
        let b_invunglow = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_invunglow",
            make_invunglow(
                "medicgun_beam_blue_invunglow",
                55,
                rgb(116, 172, 255),
                rgb(0, 108, 255),
                rgb(48, 141, 255),
            ),
        );
        let b_invulnbright = put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_invulnbright",
            make_invulnbright(
                "medicgun_beam_blue_invulnbright",
                rgb(0, 36, 255),
                rgb(52, 93, 245),
                rgb(0, 79, 168),
            ),
        );

        put_sys(
            systems,
            by_name,
            "medicgun_beam_blue",
            make_container(
                "medicgun_beam_blue",
                vec![
                    (b_healing, 0.0),
                    (b_muzzle, 0.0),
                    (b_pluses, 0.0),
                    (b_drips, 0.0),
                    (b_s1, 0.0),
                    (b_s2, 0.0),
                    (b_s3, 0.0),
                ],
            ),
        );
        put_sys(
            systems,
            by_name,
            "medicgun_beam_blue_invun",
            make_container(
                "medicgun_beam_blue_invun",
                vec![
                    (b_drips, 0.0),
                    (b_healing, 0.0),
                    (b_pluses, 0.0),
                    (b_muzzle, 0.0),
                    (b_s1, 0.0),
                    (b_s2, 0.0),
                    (b_s3, 0.0),
                    (b_invunglow, 0.0),
                    (b_invulnbright, 0.0),
                ],
            ),
        );
        put_sys(
            systems,
            by_name,
            "medicgun_invulnstatus_fullcharge_blue",
            make_fullcharge(
                "medicgun_invulnstatus_fullcharge_blue",
                rgb(106, 141, 255),
                rgb(131, 143, 255),
                rgb(0, 120, 255),
                6.0,
                b_muzzle,
            ),
        );
    }

    if attrib_stripped {
        let drip_mat = resolve_vmt("effects/glowdrip.vmt");
        let make_overheal = |name: &str, fade: [f32; 3]| ParticleSystemDef {
            name: name.into(),
            mat_idx: drip_mat,
            max_particles: 24,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: vec![EmitterDef::Continuous {
                rate: 12.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 3.0,
                    dist_max: 4.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [0.0; 3],
                    local_speed_max: [0.0; 3],
                    local_coords: true,
                },
                InitDef::LifetimeRandom { min: 1.5, max: 1.5, exp: 1.0 },
                InitDef::AlphaRandom { min: 1.0, max: 1.0, exp: 1.0 },
                InitDef::RadiusRandom { min: 0.1, max: 1.0, exp: 1.0 },
                InitDef::ColorRandom {
                    c1: rgb(223, 115, 0),
                    c2: rgb(255, 252, 0),
                },
                InitDef::TrailLengthRandom { min: 0.05, max: 0.05, exp: 1.0 },
            ],
            ops: vec![
                OpDef::MovementBasic { gravity: [0.0; 3], drag: 0.0 },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 7.0,
                    end_scale: 1.0,
                    bias: 0.6,
                    ease_in_out: false,
                },
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 0.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.2,
                    start_fade_out: 0.2,
                    end_fade_out: 1.0,
                },
                OpDef::ColorFade {
                    target: fade,
                    start_time: 0.1,
                    end_time: 0.7,
                    ease_in_out: true,
                },
                OpDef::TwistAroundAxis {
                    amount: 512.0,
                    axis: [1.0, 0.0, 0.0],
                    local_space: false,
                },
                OpDef::ConstrainDistanceToPath {
                    path: PathParams {
                        start_cp: 0,
                        end_cp: 1,
                        mid_point: 0.1,
                        bulge: 1.0,
                        bulge_control: 1,
                    },
                    min_dist: 1.0,
                    max_dist0: 16.0,
                    max_dist_mid: -1.0,
                    max_dist1: -1.0,
                    travel_time: 1.0,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 6.0,
                max_length: 6.0,
                length_fade_in: 0.0,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        };
        put_sys(
            systems,
            by_name,
            "medicgun_beam_attrib_overheal_red",
            make_overheal("medicgun_beam_attrib_overheal_red", rgb(255, 96, 0)),
        );
        put_sys(
            systems,
            by_name,
            "medicgun_beam_attrib_overheal_blue",
            make_overheal("medicgun_beam_attrib_overheal_blue", rgb(0, 156, 255)),
        );
    }
}

/// Restore untouched vanilla TF2 `particles/drg_pyro.pcf` (`drg_phlo_stream_new_flame` &
/// `drg_phlo_stream_crit_new_flame` + ALL authentic Valve child systems) whenever a local TF2
/// VPK had an FPS particle reducer mod applied (which strips `drg_phlo_stream_*` down to a single
/// 8-particle child and drops plasma/glow/electric/crit layers).
///
/// Every parameter matches Valve's untouched stock `particles/drg_pyro.pcf` 1:1 using TF2's REAL
/// VTF textures (`effects/splash_ring1.vtf`, `effects/electric1.vtf`, `effects/softglow.vtf`,
/// `effects/plasma1.vtf`, `effects/tp_crescent.vtf`, `effects/brightglow_y.vtf`).
fn ensure_vanilla_phlogistinator<F: FnMut(&str) -> usize>(
    systems: &mut Vec<ParticleSystemDef>,
    by_name: &mut FxHashMap<String, usize>,
    resolve_vmt: &mut F,
) {
    let needs_restore = {
        let base_bad = match by_name.get("drg_phlo_stream_new_flame") {
            None => true,
            Some(&idx) => systems[idx].children.len() < 5,
        };
        let crit_bad = match by_name.get("drg_phlo_stream_crit_new_flame") {
            None => true,
            Some(&idx) => systems[idx].children.len() < 6,
        };
        let main_bad = match by_name.get("phlo_stream_main_new_flame") {
            None => true,
            Some(&idx) => {
                let d = &systems[idx];
                d.max_particles <= 16 || d.children.is_empty()
            }
        };
        base_bad || crit_bad || main_bad
    };
    if !needs_restore {
        return;
    }

    let put_sys = |systems: &mut Vec<ParticleSystemDef>,
                   by_name: &mut FxHashMap<String, usize>,
                   key: &str,
                   def: ParticleSystemDef| -> usize {
        if let Some(&idx) = by_name.get(key) {
            systems[idx] = def;
            idx
        } else {
            let idx = systems.len();
            systems.push(def);
            by_name.insert(key.into(), idx);
            idx
        }
    };
    let rgb = |r: u8, g: u8, b: u8| [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];

    let ring_mat = resolve_vmt("effects/splash_ring1_depth.vmt");
    let elec_mat = resolve_vmt("effects/electric1.vmt");
    let glow_depth_mat = resolve_vmt("effects/sc_softglow2_depth.vmt");
    let glow_muzzle_mat = resolve_vmt("effects/sc_softglow2.vmt");
    let plasma_mat = resolve_vmt("effects/plasma1_depth.vmt");
    let crescent_mat = resolve_vmt("effects/tp_crescent.vmt");
    let drip_mat = resolve_vmt("effects/brightglow_y_nomodel.vmt");

    // 1. `phlo_stream_noise_sharp_new_flame` — crackling golden electric sparks near the muzzle
    //    (child of `phlo_stream_main_new_flame` via `Position From Parent Particles`)
    let noise_sharp_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_noise_sharp_new_flame",
        ParticleSystemDef {
            name: "phlo_stream_noise_sharp_new_flame".into(),
            mat_idx: elec_mat,
            max_particles: 256,
            default_radius: 16.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: vec![EmitterDef::Continuous {
                rate: 600.0,
                start_time: 0.25,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::RotationRandom {
                    initial: 0.0,
                    off_min: 0.0,
                    off_max: 360.0,
                    exp: 1.0,
                },
                InitDef::RotationYawFlipRandom { flip_pct: 0.5 },
                InitDef::ColorRandom {
                    c1: rgb(244, 222, 147),
                    c2: rgb(248, 240, 104),
                },
                InitDef::RemapInitialDistanceToCpScalar {
                    cp: 0,
                    dist_min: 0.0,
                    dist_max: 350.0,
                    out_field: 1,
                    out_min: 0.05,
                    out_max: 0.01,
                    scale_initial: false,
                    active_range: false,
                },
                InitDef::PositionFromParentParticles {
                    vel_scale: 0.0,
                    random_dist: false,
                },
                InitDef::AssignTargetCp {
                    start_cp: 0,
                    max_cp: 30,
                },
                InitDef::LifetimeFromCpLifeTime,
                InitDef::AlphaRandom {
                    min: 1.0,
                    max: 1.0,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::LifespanDecay,
                OpDef::MovementBasic {
                    gravity: [0.0; 3],
                    drag: 0.02,
                },
                OpDef::RemapDistanceToCpScalar {
                    cp: 0,
                    dist_min: 0.0,
                    dist_max: 100.0,
                    out_field: 16,
                    out_min: 0.5,
                    out_max: 0.0,
                    scale_initial: false,
                    active_range: false,
                },
                OpDef::RemapDistanceToCpScalar {
                    cp: 0,
                    dist_min: 0.0,
                    dist_max: 250.0,
                    out_field: 3,
                    out_min: 0.0,
                    out_max: 14.0,
                    scale_initial: false,
                    active_range: false,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 1.0,
                    start_fadeout_max: 1.0,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
                OpDef::AlphaFadeInRandom {
                    time_min: 0.25,
                    time_max: 0.25,
                    proportional: true,
                },
                OpDef::AlphaFadeOutRandom {
                    time_min: 0.25,
                    time_max: 0.25,
                    proportional: true,
                    ease_in_out: true,
                },
                OpDef::MovementFollowCp {
                    catch_up_speed: 0.0,
                    lerp_radius_speed: 0.0,
                },
            ],
            renderers: vec![RenderDef::AnimatedSprites {
                anim_rate: 0.1,
                use_fps: false,
                fit_lifetime: false,
                orientation_type: 0,
            }],
            has_collision: true,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    // 2. `phlo_stream_main_new_flame` — signature expanding crimson-orange energy wave rings
    let main_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_main_new_flame",
        ParticleSystemDef {
            name: "phlo_stream_main_new_flame".into(),
            mat_idx: ring_mat,
            max_particles: 100,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: vec![EmitterDef::Continuous {
                rate: 20.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [800.0, -5.0, -5.0],
                    local_speed_max: [1000.0, 5.0, 5.0],
                    local_coords: false,
                },
                InitDef::RadiusRandom {
                    min: 2.0,
                    max: 4.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: rgb(219, 106, 6),
                    c2: rgb(201, 6, 6),
                },
                InitDef::RotationYawFlipRandom { flip_pct: 0.5 },
                InitDef::RotationSpeedRandom {
                    constant: 0.0,
                    min: 50.0,
                    max: 150.0,
                    exp: 1.0,
                    randomly_flip: true,
                },
                InitDef::AlphaRandom {
                    min: 160.0 / 255.0,
                    max: 200.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::AssignTargetCp {
                    start_cp: 0,
                    max_cp: 30,
                },
                InitDef::LifetimeFromCpLifeTime,
            ],
            ops: vec![
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 20.0,
                    bias: 0.33,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: rgb(78, 0, 0),
                    start_time: 0.6,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::RotationBasic,
                OpDef::LifespanDecay,
                OpDef::AlphaFadeOutRandom {
                    time_min: 0.5,
                    time_max: 0.5,
                    proportional: true,
                    ease_in_out: true,
                },
                OpDef::RemapDotProductToScalar {
                    in_min: -1.0,
                    in_max: 1.0,
                    out_field: 12,
                    out_min: 0.0,
                    out_max: std::f32::consts::PI,
                },
                OpDef::MovementFollowCp {
                    catch_up_speed: 0.0,
                    lerp_radius_speed: 0.0,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 0.5,
                    start_fadeout_max: 0.7,
                    end_fadeout_min: 0.8,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
            ],
            renderers: vec![RenderDef::AnimatedSprites {
                anim_rate: 30.0,
                use_fps: true,
                fit_lifetime: true,
                orientation_type: 0,
            }],
            has_collision: true,
            collision_bounce: 0.0,
            children: vec![(noise_sharp_idx, 0.0)],
        },
    );

    // 3 & 4. `phlo_stream_glow_unlocked_new_flame` & `phlo_stream_glow_new_flame`
    let make_glow = |name: &str, rate: f32, smin: f32, smax: f32, emin: f32, emax: f32| {
        ParticleSystemDef {
            name: name.into(),
            mat_idx: glow_depth_mat,
            max_particles: 100,
            default_radius: 6.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: vec![EmitterDef::Continuous {
                rate,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 2.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [800.0, -45.0, -45.0],
                    local_speed_max: [1000.0, 45.0, 45.0],
                    local_coords: false,
                },
                InitDef::ColorRandom {
                    c1: rgb(243, 213, 13),
                    c2: rgb(250, 8, 8),
                },
                InitDef::AlphaRandom {
                    min: 160.0 / 255.0,
                    max: 160.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::AssignTargetCp {
                    start_cp: 0,
                    max_cp: 30,
                },
                InitDef::LifetimeFromCpLifeTime,
            ],
            ops: vec![
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 2.5,
                    end_scale: 18.0,
                    bias: 0.5,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: rgb(199, 2, 2),
                    start_time: 0.5,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: smin,
                    start_fadeout_max: smax,
                    end_fadeout_min: emin,
                    end_fadeout_max: emax,
                    lock_rotation: true,
                },
                OpDef::LifespanDecay,
                OpDef::RemapDistanceToCpScalar {
                    cp: 0,
                    dist_min: 0.0,
                    dist_max: 400.0,
                    out_field: 16,
                    out_min: 0.4,
                    out_max: 1.0,
                    scale_initial: false,
                    active_range: false,
                },
                OpDef::AlphaFadeOutRandom {
                    time_min: 0.2,
                    time_max: 0.2,
                    proportional: true,
                    ease_in_out: true,
                },
                OpDef::MovementFollowCp {
                    catch_up_speed: 0.0,
                    lerp_radius_speed: 0.0,
                },
            ],
            renderers: vec![RenderDef::AnimatedSprites {
                anim_rate: 30.0,
                use_fps: true,
                fit_lifetime: true,
                orientation_type: 0,
            }],
            has_collision: true,
            collision_bounce: 0.0,
            children: Vec::new(),
        }
    };
    let glow_unlocked_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_glow_unlocked_new_flame",
        make_glow("phlo_stream_glow_unlocked_new_flame", 10.0, 0.5, 0.5, 0.7, 0.7),
    );
    let glow_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_glow_new_flame",
        make_glow("phlo_stream_glow_new_flame", 20.0, 0.5, 0.7, 0.8, 1.0),
    );

    // 5. `phlo_stream_muzzle` — bright yellow-red plasma core glow inside the muzzle rings
    let muzzle_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_muzzle",
        ParticleSystemDef {
            name: "phlo_stream_muzzle".into(),
            mat_idx: glow_muzzle_mat,
            max_particles: 100,
            default_radius: 6.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: vec![EmitterDef::Continuous {
                rate: 20.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 1.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [0.0; 3],
                    local_speed_max: [0.0; 3],
                    local_coords: false,
                },
                InitDef::ColorRandom {
                    c1: rgb(243, 213, 13),
                    c2: rgb(250, 8, 8),
                },
                InitDef::LifetimeRandom {
                    min: 1.0,
                    max: 1.0,
                    exp: 1.0,
                },
                InitDef::AlphaRandom {
                    min: 220.0 / 255.0,
                    max: 180.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::PositionModifyOffset {
                    min: [-10.0, 0.0, 0.0],
                    max: [-10.0, 0.0, 0.0],
                    local_space: true,
                },
            ],
            ops: vec![
                OpDef::MovementBasic {
                    gravity: [0.0; 3],
                    drag: 0.115,
                },
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 0.2,
                    end_scale: 1.0,
                    bias: 0.5,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: rgb(119, 0, 0),
                    start_time: 0.5,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::LifespanDecay,
                OpDef::AlphaFadeInRandom {
                    time_min: 0.5,
                    time_max: 0.5,
                    proportional: true,
                },
                OpDef::AlphaFadeOutRandom {
                    time_min: 0.5,
                    time_max: 0.5,
                    proportional: true,
                    ease_in_out: true,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 1.0,
                    start_fadeout_max: 1.0,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
            ],
            renderers: vec![RenderDef::AnimatedSprites {
                anim_rate: 30.0,
                use_fps: true,
                fit_lifetime: true,
                orientation_type: 0,
            }],
            has_collision: true,
            collision_bounce: 0.2,
            children: Vec::new(),
        },
    );

    // 6 & 7. `phlo_stream_noise_unlocked_new_flame` & `phlo_stream_noise_new_flame` (`effects/plasma1_depth.vmt`)
    let make_noise = |name: &str, rate: f32, smin: f32, smax: f32, emin: f32, emax: f32| {
        ParticleSystemDef {
            name: name.into(),
            mat_idx: plasma_mat,
            max_particles: 100,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: vec![EmitterDef::Continuous {
                rate,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [800.0, -5.0, -5.0],
                    local_speed_max: [1000.0, 5.0, 5.0],
                    local_coords: false,
                },
                InitDef::RadiusRandom {
                    min: 2.0,
                    max: 4.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: rgb(219, 106, 6),
                    c2: rgb(201, 6, 6),
                },
                InitDef::RotationYawFlipRandom { flip_pct: 0.5 },
                InitDef::AlphaRandom {
                    min: 128.0 / 255.0,
                    max: 160.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::RotationRandom {
                    initial: 0.0,
                    off_min: 0.0,
                    off_max: 360.0,
                    exp: 1.0,
                },
                InitDef::AssignTargetCp {
                    start_cp: 0,
                    max_cp: 30,
                },
                InitDef::LifetimeFromCpLifeTime,
            ],
            ops: vec![
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 30.0,
                    bias: 0.33,
                    ease_in_out: false,
                },
                OpDef::ColorFade {
                    target: rgb(78, 0, 0),
                    start_time: 0.6,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: smin,
                    start_fadeout_max: smax,
                    end_fadeout_min: emin,
                    end_fadeout_max: emax,
                    lock_rotation: true,
                },
                OpDef::RotationBasic,
                OpDef::LifespanDecay,
                OpDef::AlphaFadeOutRandom {
                    time_min: 0.5,
                    time_max: 0.5,
                    proportional: true,
                    ease_in_out: true,
                },
                OpDef::RemapDotProductToScalar {
                    in_min: 0.0,
                    in_max: 1.0,
                    out_field: 12,
                    out_min: 0.0,
                    out_max: std::f32::consts::PI,
                },
                OpDef::MovementFollowCp {
                    catch_up_speed: 0.0,
                    lerp_radius_speed: 0.0,
                },
            ],
            renderers: vec![RenderDef::AnimatedSprites {
                anim_rate: 30.0,
                use_fps: true,
                fit_lifetime: true,
                orientation_type: 0,
            }],
            has_collision: true,
            collision_bounce: 0.0,
            children: Vec::new(),
        }
    };
    let noise_unlocked_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_noise_unlocked_new_flame",
        make_noise("phlo_stream_noise_unlocked_new_flame", 10.0, 0.5, 0.5, 0.7, 0.7),
    );
    let noise_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_noise_new_flame",
        make_noise("phlo_stream_noise_new_flame", 20.0, 0.5, 0.7, 0.8, 1.0),
    );

    // 8. `phlo_stream_crit_extras_new_flame` — spinning golden crit crescents (`effects/tp_crescent.vmt`)
    let crit_extras_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_crit_extras_new_flame",
        ParticleSystemDef {
            name: "phlo_stream_crit_extras_new_flame".into(),
            mat_idx: crescent_mat,
            max_particles: 100,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: vec![EmitterDef::Continuous {
                rate: 20.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 0.0,
                    dist_max: 0.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [800.0, -5.0, -5.0],
                    local_speed_max: [1000.0, 5.0, 5.0],
                    local_coords: false,
                },
                InitDef::RadiusRandom {
                    min: 2.0,
                    max: 4.0,
                    exp: 1.0,
                },
                InitDef::ColorRandom {
                    c1: rgb(255, 162, 0),
                    c2: rgb(248, 101, 3),
                },
                InitDef::RotationYawFlipRandom { flip_pct: 0.5 },
                InitDef::RotationSpeedRandom {
                    constant: 0.0,
                    min: 50.0,
                    max: 250.0,
                    exp: 1.0,
                    randomly_flip: true,
                },
                InitDef::AlphaRandom {
                    min: 20.0 / 255.0,
                    max: 60.0 / 255.0,
                    exp: 1.0,
                },
                InitDef::AssignTargetCp {
                    start_cp: 0,
                    max_cp: 30,
                },
                InitDef::LifetimeFromCpLifeTime,
            ],
            ops: vec![
                OpDef::RadiusScale {
                    start_time: 0.0,
                    end_time: 1.0,
                    start_scale: 1.0,
                    end_scale: 20.0,
                    bias: 0.33,
                    ease_in_out: false,
                },
                OpDef::RotationBasic,
                OpDef::LifespanDecay,
                OpDef::AlphaFadeOutRandom {
                    time_min: 0.5,
                    time_max: 0.5,
                    proportional: true,
                    ease_in_out: true,
                },
                OpDef::RemapDotProductToScalar {
                    in_min: -1.0,
                    in_max: 1.0,
                    out_field: 12,
                    out_min: 0.0,
                    out_max: std::f32::consts::PI,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 1.0,
                    start_fadeout_max: 1.0,
                    end_fadeout_min: 1.0,
                    end_fadeout_max: 1.0,
                    lock_rotation: true,
                },
                OpDef::MovementFollowCp {
                    catch_up_speed: 0.0,
                    lerp_radius_speed: 0.0,
                },
            ],
            renderers: vec![RenderDef::AnimatedSprites {
                anim_rate: 30.0,
                use_fps: true,
                fit_lifetime: true,
                orientation_type: 0,
            }],
            has_collision: true,
            collision_bounce: 0.0,
            children: Vec::new(),
        },
    );

    // 9. `phlo_stream_drips` — blazing orange crit spark trails (`effects/brightglow_y_nomodel.vmt`)
    let drips_idx = put_sys(
        systems,
        by_name,
        "phlo_stream_drips",
        ParticleSystemDef {
            name: "phlo_stream_drips".into(),
            mat_idx: drip_mat,
            max_particles: 12,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: vec![EmitterDef::Continuous {
                rate: 12.0,
                start_time: 0.0,
                duration: 0.0,
            }],
            inits: vec![
                InitDef::PositionWithinSphere {
                    dist_min: 1.0,
                    dist_max: 1.0,
                    dist_bias: [1.0; 3],
                    speed_min: 0.0,
                    speed_max: 0.0,
                    speed_exp: 1.0,
                    local_speed_min: [264.0, 0.0, 0.0],
                    local_speed_max: [710.0, 0.0, 0.0],
                    local_coords: false,
                },
                InitDef::ColorRandom {
                    c1: [0.0; 3],
                    c2: [0.0; 3],
                },
                InitDef::RadiusRandom {
                    min: 0.0,
                    max: 2.0,
                    exp: 1.0,
                },
                InitDef::AlphaRandom {
                    min: 0.0,
                    max: 1.0,
                    exp: 0.5,
                },
                InitDef::LifetimeRandom {
                    min: 0.1,
                    max: 1.0,
                    exp: 1.0,
                },
            ],
            ops: vec![
                OpDef::AlphaFadeAndDecay {
                    start_alpha: 1.0,
                    end_alpha: 0.0,
                    start_fade_in: 0.0,
                    end_fade_in: 0.5,
                    start_fade_out: 0.5,
                    end_fade_out: 1.0,
                },
                OpDef::MovementBasic {
                    gravity: [0.0, 0.0, -150.0],
                    drag: 0.1,
                },
                OpDef::ColorFade {
                    target: rgb(255, 150, 0),
                    start_time: 0.0,
                    end_time: 1.0,
                    ease_in_out: true,
                },
                OpDef::MovementLockToCp {
                    start_fadeout_min: 0.3,
                    start_fadeout_max: 0.6,
                    end_fadeout_min: 0.6,
                    end_fadeout_max: 0.8,
                    lock_rotation: false,
                },
            ],
            renderers: vec![RenderDef::SpriteTrail {
                min_length: 0.0,
                max_length: 2000.0,
                length_fade_in: 0.0,
            }],
            has_collision: true,
            collision_bounce: 0.2,
            children: Vec::new(),
        },
    );

    // 10. Root `drg_phlo_stream_new_flame`
    put_sys(
        systems,
        by_name,
        "drg_phlo_stream_new_flame",
        ParticleSystemDef {
            name: "drg_phlo_stream_new_flame".into(),
            mat_idx: 0,
            max_particles: 4,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: Vec::new(),
            inits: Vec::new(),
            ops: Vec::new(),
            renderers: Vec::new(),
            has_collision: false,
            collision_bounce: 0.0,
            children: vec![
                (main_idx, 0.0),
                (glow_unlocked_idx, 0.0),
                (glow_idx, 0.0),
                (muzzle_idx, 0.0),
                (noise_unlocked_idx, 0.0),
                (noise_idx, 0.0),
            ],
        },
    );

    // 11. Root `drg_phlo_stream_crit_new_flame`
    put_sys(
        systems,
        by_name,
        "drg_phlo_stream_crit_new_flame",
        ParticleSystemDef {
            name: "drg_phlo_stream_crit_new_flame".into(),
            mat_idx: 0,
            max_particles: 4,
            default_radius: 5.0,
            default_color: [1.0; 3],
            default_alpha: 1.0,
            sort_particles: true,
            emitters: Vec::new(),
            inits: Vec::new(),
            ops: Vec::new(),
            renderers: Vec::new(),
            has_collision: false,
            collision_bounce: 0.0,
            children: vec![
                (main_idx, 0.0),
                (noise_unlocked_idx, 0.0),
                (crit_extras_idx, 0.0),
                (muzzle_idx, 0.0),
                (drips_idx, 0.0),
                (glow_unlocked_idx, 0.0),
                (glow_idx, 0.0),
            ],
        },
    );
}

// =============================================================================
// 4. DETERMINISTIC TF2 PARTICLE SIMULATOR & WORLD MANAGER
// =============================================================================

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }

    #[inline]
    fn f01(&mut self) -> f32 {
        (self.next_u32() as f32) * (1.0 / 4_294_967_296.0)
    }

    #[inline]
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f01()
    }

    #[inline]
    fn range_exp(&mut self, a: f32, b: f32, exp: f32) -> f32 {
        let t = if (exp - 1.0).abs() < 1e-4 {
            self.f01()
        } else {
            self.f01().powf(exp.max(0.01))
        };
        a + (b - a) * t
    }
}

#[inline]
fn srgb_lut_22() -> &'static [f32; 257] {
    static LUT: OnceLock<[f32; 257]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 257];
        for i in 0..=256 {
            t[i] = (i as f32 / 256.0).powf(2.2);
        }
        t
    })
}

#[inline]
fn srgb_to_linear_lut(lut: &[f32; 257], c: f32) -> f32 {
    if c <= 0.0 {
        return 0.0;
    }
    if c >= 1.0 {
        return 1.0;
    }
    let x = c * 256.0;
    let i = (x as i32) as usize; // guaranteed 0..=255 since 0.0 < c < 1.0
    let frac = x - i as f32;
    let a = lut[i];
    a + (lut[i + 1] - a) * frac
}

#[inline]
#[allow(dead_code)]
fn srgb_to_linear_ch(c: f32) -> f32 {
    srgb_to_linear_lut(srgb_lut_22(), c)
}

#[inline]
fn bias_exponent(bias: f32) -> f32 {
    if (bias - 0.5).abs() < 1e-4 {
        1.0
    } else {
        bias.clamp(0.001, 0.999).ln() / 0.5f32.ln()
    }
}

#[inline]
fn source_bias_exp(x: f32, exp: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if (exp - 1.0).abs() < 1e-5 || x <= 0.0 || x >= 1.0 {
        return x;
    }
    x.powf(exp)
}

/// Source Engine `Bias(x, bias)` from `mathlib_base.cpp`.
#[inline]
#[allow(dead_code)]
fn source_bias(x: f32, bias: f32) -> f32 {
    source_bias_exp(x, bias_exponent(bias))
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Exact Source Engine `SinEst01SIMD` (`public/mathlib/ssemath.h:3023-3048`):
/// parabolic sine approximation with period **2.0** (`s(0)=0, s(0.5)=+1, s(1)=0, s(1.5)=-1`).
#[inline(always)]
fn sin_est_01(val: f32) -> f32 {
    let a = val.abs();
    let r = a - (a * 0.5).floor() * 2.0;
    let odd = r >= 1.0;
    let v = if odd { r - 1.0 } else { r };
    let s = v * (4.0 - 4.0 * v);
    if odd ^ (val < 0.0) { -s } else { s }
}

/// Exact Source Engine `CParticleCollection::CalculatePathValues` (`particles.cpp:2808-2855`).
#[inline]
fn calculate_path_values(
    path: PathParams,
    cp0: &ControlPoint0,
    cp1: &ControlPoint0,
    rng: &mut Rng,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let start_cp = if path.start_cp == 1 { cp1 } else { cp0 };
    let end_cp = if path.end_cp == 1 { cp1 } else { cp0 };
    let start = start_cp.pos;
    let end = end_cp.pos;
    let mut mid = [
        start[0] + (end[0] - start[0]) * path.mid_point,
        start[1] + (end[1] - start[1]) * path.mid_point,
        start[2] + (end[2] - start[2]) * path.mid_point,
    ];
    if path.bulge_control != 0 {
        let vt = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
        let fwd = if path.bulge_control == 2 {
            end_cp.fwd
        } else {
            start_cp.fwd
        };
        let len = len3(vt);
        let bulge_scale = if len > 1e-6 {
            1.0 - (dot3(vt, fwd) / len).abs()
        } else {
            0.0
        };
        let flen = len3(fwd);
        if flen > 1e-6 {
            let s = (path.bulge * len * bulge_scale) / flen;
            mid[0] += fwd[0] * s;
            mid[1] += fwd[1] * s;
            mid[2] += fwd[2] * s;
        }
    } else if path.bulge.abs() > 1e-6 {
        mid[0] += rng.range(-path.bulge, path.bulge);
        mid[1] += rng.range(-path.bulge, path.bulge);
        mid[2] += rng.range(-path.bulge, path.bulge);
    }
    (start, mid, end)
}

#[inline]
fn eval_quad_bezier(start: [f32; 3], mid: [f32; 3], end: [f32; 3], t: f32) -> [f32; 3] {
    let l0 = [
        start[0] + (mid[0] - start[0]) * t,
        start[1] + (mid[1] - start[1]) * t,
        start[2] + (mid[2] - start[2]) * t,
    ];
    let l1 = [
        mid[0] + (end[0] - mid[0]) * t,
        mid[1] + (end[1] - mid[1]) * t,
        mid[2] + (end[2] - mid[2]) * t,
    ];
    [
        l0[0] + (l1[0] - l0[0]) * t,
        l0[1] + (l1[1] - l0[1]) * t,
        l0[2] + (l1[2] - l0[2]) * t,
    ]
}

/// Control Point 0 transform in Source world space (`forward, right, up` orthonormal basis).
#[derive(Debug, Clone, Copy)]
pub struct ControlPoint0 {
    pub pos: [f32; 3],
    pub prev_pos: [f32; 3],
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub prev_fwd: [f32; 3],
    pub prev_right: [f32; 3],
    pub prev_up: [f32; 3],
}

impl ControlPoint0 {
    pub fn from_normal(pos: [f32; 3], normal: [f32; 3]) -> Self {
        let nlen = len3(normal);
        let fwd = if nlen > 1e-4 {
            [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen]
        } else {
            [1.0, 0.0, 0.0]
        };
        let ref_up = if fwd[2].abs() > 0.95 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let mut right = cross3(fwd, ref_up);
        let rl = len3(right).max(1e-5);
        right = [right[0] / rl, right[1] / rl, right[2] / rl];
        let up = cross3(right, fwd);
        Self {
            pos,
            prev_pos: pos,
            fwd,
            right,
            up,
            prev_fwd: fwd,
            prev_right: right,
            prev_up: up,
        }
    }

    pub fn from_angles(pos: [f32; 3], pitch_deg: f32, yaw_deg: f32) -> Self {
        let fwd = source_angles_forward(pitch_deg, yaw_deg);
        Self::from_normal(pos, fwd)
    }

    /// Build CP0 directly from a Source StudioMDL world attachment 3×4 matrix using exact Valve
    /// `MatrixVectors` (`mathlib_base.cpp:489-495`: `fwd=col0, right=-col1, up=col2`).
    pub fn from_matrix3x4(m: [[f32; 4]; 3]) -> Self {
        let norm3 = |v: [f32; 3], fallback: [f32; 3]| {
            let l = len3(v);
            if l > 1e-5 {
                [v[0] / l, v[1] / l, v[2] / l]
            } else {
                fallback
            }
        };
        let pos = [m[0][3], m[1][3], m[2][3]];
        let fwd = norm3([m[0][0], m[1][0], m[2][0]], [1.0, 0.0, 0.0]);
        let right = norm3([-m[0][1], -m[1][1], -m[2][1]], [0.0, -1.0, 0.0]);
        let up = norm3([m[0][2], m[1][2], m[2][2]], [0.0, 0.0, 1.0]);
        Self {
            pos,
            prev_pos: pos,
            fwd,
            right,
            up,
            prev_fwd: fwd,
            prev_right: right,
            prev_up: up,
        }
    }

    #[inline]
    fn update_transform(&mut self, next: ControlPoint0) {
        self.prev_pos = self.pos;
        self.prev_fwd = self.fwd;
        self.prev_right = self.right;
        self.prev_up = self.up;
        self.pos = next.pos;
        self.fwd = next.fwd;
        self.right = next.right;
        self.up = next.up;
    }

    /// Exact Valve `builtin_initializers.cpp:897-899`:
    /// `local.x * forward + (-local.y) * right + local.z * up`.
    #[inline]
    fn transform_local(&self, v: [f32; 3]) -> [f32; 3] {
        [
            v[0] * self.fwd[0] - v[1] * self.right[0] + v[2] * self.up[0],
            v[0] * self.fwd[1] - v[1] * self.right[1] + v[2] * self.up[1],
            v[0] * self.fwd[2] - v[1] * self.right[2] + v[2] * self.up[2],
        ]
    }
}

// =============================================================================
// 3b. POST-JUNGLE INFERNO `CTFFlameManager` / `CTFPointManager` PHYSICS
//     (`source-sdk-2013/src/game/shared/tf/tf_flame.cpp` + `tf_point_manager.cpp`
//      + `items_game.txt` `weapon_newflame` prefab)
// =============================================================================

const MAX_FLAME_POINTS: usize = 30; // `MAX_POINT_MANAGER_POINTS = 30` (`CP[1..=30]`)
const JI_FLAME_FIRE_DELAY: f32 = 0.02; // `tf_flamethrower_new_flame_fire_delay`
const JI_FLAME_SPEED: f32 = 2450.0; // `weapon_newflame` `flame_speed`
const JI_FLAME_DRAG: f32 = 8.5; // `weapon_newflame` `flame_drag`
const JI_FLAME_UP_SPEED: f32 = 50.0; // `weapon_newflame` `flame_up_speed`
const JI_FLAME_SPREAD_DEG: f32 = 2.8; // `weapon_newflame` `flame_spread_degree`
const JI_FLAME_LIFETIME: f32 = 0.60; // `weapon_newflame` `flame_lifetime`
const JI_FLAME_LIFETIME_RAND: f32 = 0.10; // `weapon_newflame` `flame_random_life_time_offset`
const JI_FLAME_BOX_RADIUS: f32 = 12.0; // `tf_flamethrower_boxsize`

/// One historical Pyro firing sample for trajectory-accurate Jungle Inferno warm-simulation
/// on paused frames, `--screenshot`, or timeline scrubs!
#[derive(Debug, Clone, Copy)]
pub struct FlameHistorySample {
    /// Seconds ago relative to current frame (`-0.65 ..= 0.0`, monotonically non-decreasing).
    pub time_offset: f32,
    pub muzzle_pos: [f32; 3],
    pub pitch: f32,
    pub yaw: f32,
    pub attacker_vel: [f32; 3],
    pub is_firing: bool,
}

#[derive(Clone, Copy, Default)]
struct FlamePoint {
    pos: [f32; 3],
    prev_pos: [f32; 3],
    vel: [f32; 3],
    attacker_vel: [f32; 3],
    age: f32,
    lifetime: f32,
    radius: f32,
    hit_wall: u8,
    active: bool,
    slot_gen: u32,
}

/// Exact live TF2 `CTFFlameManager` 30-point ring-buffer physics simulator feeding
/// `CP[1..=30]` of `new_flame` / `new_flame_crit_red` / `new_flame_crit_blue`!
struct FlameManagerSim {
    points: [FlamePoint; MAX_FLAME_POINTS],
    next_idx: usize,
    target_cp: u8, // `1..=30` (newest spawned point)
    fire_accum: f32,
    any_spawned: bool,
    gen_counter: u32,
    rng: Rng,
}

impl FlameManagerSim {
    fn new(seed: u64) -> Self {
        Self {
            points: [FlamePoint::default(); MAX_FLAME_POINTS],
            next_idx: 0,
            target_cp: 1,
            fire_accum: 0.0,
            any_spawned: false,
            gen_counter: 1,
            rng: Rng::new(seed ^ 0x4A1F_1A3E),
        }
    }

    fn spawn_point(&mut self, cp0: &ControlPoint0, attacker_vel: [f32; 3]) {
        // Exact `CShotManipulator::ApplySpread` cone perturbation (`flame_spread_degree = 2.8`)
        let spread = JI_FLAME_SPREAD_DEG.to_radians();
        let angle = self.rng.range(0.0, std::f32::consts::TAU);
        let r = self.rng.f01().sqrt() * spread;
        let (sa, ca) = angle.sin_cos();
        let mut dir = [
            cp0.fwd[0] + (cp0.right[0] * ca + cp0.up[0] * sa) * r,
            cp0.fwd[1] + (cp0.right[1] * ca + cp0.up[1] * sa) * r,
            cp0.fwd[2] + (cp0.right[2] * ca + cp0.up[2] * sa) * r,
        ];
        let dl = len3(dir).max(1e-5);
        dir = [dir[0] / dl, dir[1] / dl, dir[2] / dl];

        let slot = self.next_idx;
        self.next_idx = (self.next_idx + 1) % MAX_FLAME_POINTS;
        let slot_gen = self.gen_counter;
        self.gen_counter = self.gen_counter.wrapping_add(1).max(1);
        let lifetime =
            (JI_FLAME_LIFETIME + self.rng.range(-JI_FLAME_LIFETIME_RAND, JI_FLAME_LIFETIME_RAND))
                .max(0.2);

        self.points[slot] = FlamePoint {
            pos: cp0.pos,
            prev_pos: cp0.pos,
            vel: [
                dir[0] * JI_FLAME_SPEED,
                dir[1] * JI_FLAME_SPEED,
                dir[2] * JI_FLAME_SPEED,
            ],
            attacker_vel,
            age: 0.0,
            lifetime,
            radius: JI_FLAME_BOX_RADIUS,
            hit_wall: 0,
            active: true,
            slot_gen,
        };
        self.target_cp = (slot + 1) as u8;
        self.any_spawned = true;
    }

    fn step(
        &mut self,
        dt: f32,
        emitting: bool,
        cp0: &ControlPoint0,
        attacker_vel: [f32; 3],
        bsp_tree: Option<&BspTree>,
    ) {
        if dt <= 0.0 {
            return;
        }
        if emitting {
            if !self.any_spawned {
                self.spawn_point(cp0, attacker_vel);
            }
            self.fire_accum += dt;
            let mut spawned_this_step = 0u32;
            while self.fire_accum >= JI_FLAME_FIRE_DELAY && spawned_this_step < 4 {
                self.fire_accum -= JI_FLAME_FIRE_DELAY;
                self.spawn_point(cp0, attacker_vel);
                spawned_this_step += 1;
            }
        } else {
            self.fire_accum = 0.0;
        }

        for pt in &mut self.points {
            if !pt.active {
                continue;
            }
            pt.age += dt;
            if pt.age >= pt.lifetime {
                pt.active = false;
                continue;
            }

            // Exact `CTFFlameManager::GetAdditionalVelocity` (`tf_flame.cpp:1185-1199`):
            // projects attacker velocity onto base flame direction + upward buoyancy `50 HU/s`.
            let base_spd = len3(pt.vel);
            let base_dir = if base_spd > 1e-4 {
                [pt.vel[0] / base_spd, pt.vel[1] / base_spd, pt.vel[2] / base_spd]
            } else {
                [0.0; 3]
            };
            let atk_proj = dot3(pt.attacker_vel, base_dir);
            let add_vel = [
                base_dir[0] * atk_proj,
                base_dir[1] * atk_proj,
                JI_FLAME_UP_SPEED + base_dir[2] * atk_proj,
            ];
            let move_vel = [
                pt.vel[0] + add_vel[0],
                pt.vel[1] + add_vel[1],
                pt.vel[2] + add_vel[2],
            ];
            let mut next_pos = [
                pt.pos[0] + move_vel[0] * dt,
                pt.pos[1] + move_vel[1] * dt,
                pt.pos[2] + move_vel[2] * dt,
            ];
            let mut new_vel = pt.vel;

            // Exact `CTFFlameManager::OnPointHitWall` (`tf_flame.cpp:1064-1099`):
            // slides smoothly tangent to wall surface normal & zeroes attacker velocity!
            if let Some(tree) = bsp_tree {
                if let Some((frac, normal)) = tree.trace_brush_ray(pt.pos, next_pos) {
                    let nlen = len3(normal);
                    if frac <= 0.0 || nlen < 1e-4 {
                        new_vel = [0.0; 3];
                        pt.attacker_vel = [0.0; 3];
                        next_pos = pt.pos;
                    } else {
                        pt.hit_wall = pt.hit_wall.saturating_add(1);
                        let endpos = [
                            pt.pos[0] + (next_pos[0] - pt.pos[0]) * frac,
                            pt.pos[1] + (next_pos[1] - pt.pos[1]) * frac,
                            pt.pos[2] + (next_pos[2] - pt.pos[2]) * frac,
                        ];
                        let vn = dot3(normal, move_vel);
                        let vel_slide = [
                            move_vel[0] - vn * normal[0],
                            move_vel[1] - vn * normal[1],
                            move_vel[2] - vn * normal[2],
                        ];
                        pt.attacker_vel = [0.0; 3];
                        new_vel = vel_slide;
                        let push = JI_FLAME_BOX_RADIUS * 0.75;
                        let rem_dt = (1.0 - frac).max(0.0) * dt;
                        let candidate = [
                            endpos[0] + normal[0] * push + vel_slide[0] * rem_dt,
                            endpos[1] + normal[1] * push + vel_slide[1] * rem_dt,
                            endpos[2] + normal[2] * push + vel_slide[2] * rem_dt,
                        ];
                        // Keep inside empty space if pushed into a tight corner
                        if tree.trace_brush_los(endpos, candidate) {
                            next_pos = candidate;
                        } else {
                            next_pos = [
                                endpos[0] + normal[0] * 2.0,
                                endpos[1] + normal[1] * 2.0,
                                endpos[2] + normal[2] * 2.0,
                            ];
                        }
                    }
                }
            }

            // Exact `CTFPointManager::UpdatePoint` air drag (`flame_drag = 8.5`):
            // exponential form matches `flSpeed - flDT * flDrag * flSpeed` unconditionally across dt!
            let drag_factor = (-JI_FLAME_DRAG * dt).exp();
            pt.vel = [
                new_vel[0] * drag_factor,
                new_vel[1] * drag_factor,
                new_vel[2] * drag_factor,
            ];
            pt.prev_pos = pt.pos;
            pt.pos = next_pos;
        }
    }

    #[inline]
    fn cp_slot(&self, cp: u8) -> Option<&FlamePoint> {
        if cp == 0 || (cp as usize) > MAX_FLAME_POINTS {
            return None;
        }
        let pt = &self.points[(cp - 1) as usize];
        if pt.active { Some(pt) } else { None }
    }

    #[inline]
    fn has_active_points(&self) -> bool {
        self.points.iter().any(|p| p.active)
    }

    /// Centroid of live flame points for accurate dynamic light placement (never clips through walls!).
    fn centroid(&self) -> Option<[f32; 3]> {
        let mut sum = [0.0f32; 3];
        let mut cnt = 0.0f32;
        for pt in &self.points {
            if pt.active {
                sum[0] += pt.pos[0];
                sum[1] += pt.pos[1];
                sum[2] += pt.pos[2];
                cnt += 1.0;
            }
        }
        if cnt > 0.0 {
            Some([sum[0] / cnt, sum[1] / cnt, sum[2] / cnt])
        } else {
            None
        }
    }
}

/// One world-space animated StudioMDL hitbox (`HitboxToWorldTransforms[pBox->bone]`).
#[derive(Debug, Clone, Copy)]
pub struct HitboxWorldPose {
    pub bone_world: [[f32; 4]; 3],
    pub bbmin: [f32; 3],
    pub bbmax: [f32; 3],
}

impl HitboxWorldPose {
    #[inline]
    fn eval_uvw(&self, uvw: [f32; 3]) -> [f32; 3] {
        let lx = self.bbmin[0] + (self.bbmax[0] - self.bbmin[0]) * uvw[0];
        let ly = self.bbmin[1] + (self.bbmax[1] - self.bbmin[1]) * uvw[1];
        let lz = self.bbmin[2] + (self.bbmax[2] - self.bbmin[2]) * uvw[2];
        let m = &self.bone_world;
        [
            m[0][0] * lx + m[0][1] * ly + m[0][2] * lz + m[0][3],
            m[1][0] * lx + m[1][1] * ly + m[1][2] * lz + m[1][3],
            m[2][0] * lx + m[2][1] * ly + m[2][2] * lz + m[2][3],
        ]
    }
}

/// Current and previous-frame world-space StudioMDL hitboxes for an entity-attached particle
/// system (`Position on Model Random` & `Movement Lock to Bone`), plus optional grounded floor Z.
#[derive(Debug, Clone, Default)]
pub struct ModelHitboxSet {
    pub boxes: Vec<HitboxWorldPose>,
    pub prev_boxes: Vec<HitboxWorldPose>,
    pub grounded_floor_z: Option<f32>,
}

impl ModelHitboxSet {
    fn translate(&mut self, d: [f32; 3]) {
        for b in &mut self.boxes {
            b.bone_world[0][3] += d[0];
            b.bone_world[1][3] += d[1];
            b.bone_world[2][3] += d[2];
        }
        if let Some(ref mut gz) = self.grounded_floor_z {
            *gz += d[2];
        }
    }
}

#[derive(Clone, Copy)]
struct Particle {
    pos: [f32; 3],
    prev_pos: [f32; 3],
    creation_time: f32,
    age: f32,
    lifetime: f32,
    inv_lifetime: f32,
    init_radius: f32,
    radius: f32,
    init_color: [f32; 3], // sRGB [0..1]
    color: [f32; 3],      // sRGB [0..1]
    init_alpha: f32,
    alpha: f32,
    /// `PARTICLE_ATTRIBUTE_ALPHA2` (field 16, defaults to `1.0`, multiplied into rendered alpha!).
    alpha2: f32,
    rotation_rad: f32,
    rot_speed_rad: f32,
    cached_rot_rad: f32,
    cached_sin_rot: f32,
    cached_cos_rot: f32,
    flip_u: bool,
    first_step: bool,
    seq: u32,
    trail_length: f32,
    seed: u32,
    lock_start: f32,
    lock_end: f32,
    target_cp: u8,
    target_cp_gen: u32,
    hitbox_idx: i16,
    hitbox_uvw: [f32; 3],
}

struct SubSystemInstance {
    def_idx: usize,
    parent_sub: Option<usize>,
    parent_cursor: usize,
    cur_time: f32,
    prev_dt: f32,
    emitted_instant: bool,
    emit_accum: f32,
    rng: Rng,
    last_floor_key: ([f32; 3], u32, f32),
    last_floor_z: f32,
    particles: Vec<Particle>,
}

impl SubSystemInstance {
    fn new(
        def_idx: usize,
        parent_sub: Option<usize>,
        delay: f32,
        seed: u64,
        cap: usize,
    ) -> Self {
        Self {
            def_idx,
            parent_sub,
            parent_cursor: 0,
            cur_time: -delay,
            prev_dt: 1.0 / 60.0,
            emitted_instant: false,
            emit_accum: 0.0,
            rng: Rng::new(seed),
            last_floor_key: ([f32::NAN; 3], 0, f32::NAN),
            last_floor_z: 0.0,
            particles: Vec::with_capacity(cap.min(128)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        def: &ParticleSystemDef,
        mat: &ParticleMaterial,
        cp0: &ControlPoint0,
        cp1: &ControlPoint0,
        flame_sim: Option<&FlameManagerSim>,
        hitboxes: Option<&ModelHitboxSet>,
        parent_particles: Option<&[Particle]>,
        emitting: bool,
        dt: f32,
        scale: f32,
        color_override: Option<[f32; 3]>,
        bsp_tree: Option<&BspTree>,
    ) {
        if dt <= 0.0 {
            return;
        }
        let prev_time = self.cur_time;
        self.cur_time += dt;
        if self.cur_time < 0.0 {
            return;
        }
        let eff_dt = if prev_time < 0.0 { self.cur_time } else { dt };
        if eff_dt <= 1e-6 {
            return;
        }

        // 1. Emitters
        if emitting && def.max_particles > 0 {
            for em in &def.emitters {
                match *em {
                    EmitterDef::Instantaneous {
                        num_to_emit,
                        start_time,
                    } => {
                        if !self.emitted_instant && self.cur_time >= start_time {
                            self.emitted_instant = true;
                            let avail = def.max_particles.saturating_sub(self.particles.len());
                            let n = (num_to_emit as usize).min(avail);
                            for _ in 0..n {
                                self.spawn_one(
                                    def,
                                    mat,
                                    cp0,
                                    cp1,
                                    flame_sim,
                                    hitboxes,
                                    parent_particles,
                                    1.0,
                                    self.prev_dt.max(1e-6),
                                    start_time.max(0.0),
                                    scale,
                                    color_override,
                                );
                            }
                        }
                    }
                    EmitterDef::Continuous {
                        rate,
                        start_time,
                        duration,
                    } => {
                        // Exact Source `C_OP_ContinuousEmitter` interval overlap so ultra-short
                        // bursts like `Explosion_Flashup` (`duration=0.01s, rate=3000`) emit all
                        // particles cleanly even when `dt = 1/60s > 0.01s`!
                        let step_start = prev_time.max(start_time);
                        let step_end = if duration > 0.0 {
                            self.cur_time.min(start_time + duration)
                        } else {
                            self.cur_time
                        };
                        let emit_dt = step_end - step_start;
                        if emit_dt > 1e-6 {
                            self.emit_accum += rate * emit_dt;
                            let want = self.emit_accum.floor() as usize;
                            self.emit_accum -= want as f32;
                            let avail = def.max_particles.saturating_sub(self.particles.len());
                            let n = want.min(avail);
                            for i in 0..n {
                                // Exact Valve `C_OP_ContinuousEmitter::Emit` (`builtin_particle_emitters.cpp:531-542`):
                                // evenly distribute sub-frame timestamps across `(step_start, step_end]`
                                // so consecutive beam curls & rocket trails have zero gaps or clumping!
                                let frac = (i as f32 + 1.0) / n as f32;
                                let mut sub_cp0 = *cp0;
                                let mut sub_cp1 = *cp1;
                                for k in 0..3 {
                                    sub_cp0.pos[k] = cp0.prev_pos[k]
                                        + (cp0.pos[k] - cp0.prev_pos[k]) * frac;
                                    sub_cp1.pos[k] = cp1.prev_pos[k]
                                        + (cp1.pos[k] - cp1.prev_pos[k]) * frac;
                                }
                                let spawn_time = (step_start + emit_dt * frac).min(self.cur_time);
                                self.spawn_one(
                                    def,
                                    mat,
                                    &sub_cp0,
                                    &sub_cp1,
                                    flame_sim,
                                    hitboxes,
                                    parent_particles,
                                    frac,
                                    self.prev_dt.max(1e-6),
                                    spawn_time,
                                    scale,
                                    color_override,
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. Operators
        let cp_delta = [
            cp0.pos[0] - cp0.prev_pos[0],
            cp0.pos[1] - cp0.prev_pos[1],
            cp0.pos[2] - cp0.prev_pos[2],
        ];
        let cp1_delta = [
            cp1.pos[0] - cp1.prev_pos[0],
            cp1.pos[1] - cp1.prev_pos[1],
            cp1.pos[2] - cp1.prev_pos[2],
        ];
        let prev_dt = self.prev_dt.max(1e-6);
        if self.particles.is_empty() {
            self.prev_dt = eff_dt;
            return;
        }

        // Hoist step-invariant operator quantities out of the per-particle inner loop:
        // - `op_f32[oi]`: `MovementBasic` damped Verlet `ratio`, `RadiusScale` `bias_exp`,
        //   or `FloorTraceClamp` single floor-trace Z at CP0 (1 BSP trace/step instead of N!)
        // - `cp0_has_rot` / `cp1_has_rot`: orientation change flags
        // - `hb_delta_mats`: precomputed `(cur - prev)` hitbox 3×4 delta matrices for `MovementLockToBone`
        let mut op_f32 = [0.0f32; 16];
        let mut path_constraints: [(
            [f32; 3],
            [f32; 3],
            [f32; 3],
            f32,
            f32,
            f32,
            f32,
            f32,
        ); 2] = [([0.0; 3], [0.0; 3], [0.0; 3], 0.0, 0.0, -1.0, -1.0, 1.0); 2];
        let mut n_path_constraints = 0usize;
        let mut twist_forces: [(f32, [f32; 3]); 2] = [(0.0, [0.0, 0.0, 1.0]); 2];
        let mut n_twist_forces = 0usize;
        let mut has_lock_to_bone = false;
        let cp0_has_rot =
            dot3(cp0.fwd, cp0.prev_fwd) < 0.99999 || dot3(cp0.up, cp0.prev_up) < 0.99999;
        let cp1_has_rot =
            dot3(cp1.fwd, cp1.prev_fwd) < 0.99999 || dot3(cp1.up, cp1.prev_up) < 0.99999;
        let eff_dt_over_prev = eff_dt / prev_dt;
        let eff_dt_x30 = eff_dt * 30.0;

        for (oi, op) in def.ops.iter().enumerate() {
            match *op {
                OpDef::MovementBasic { drag, .. } => {
                    if oi < op_f32.len() {
                        let d = drag.clamp(0.0, 0.99);
                        let decay = if d <= 1e-6 {
                            1.0
                        } else {
                            (1.0 - d).powf(eff_dt_x30)
                        };
                        op_f32[oi] = eff_dt_over_prev * decay;
                    }
                }
                OpDef::RadiusScale { bias, .. } => {
                    if oi < op_f32.len() {
                        op_f32[oi] = bias_exponent(bias);
                    }
                }
                OpDef::MovementLockToBone { .. } => {
                    has_lock_to_bone = true;
                }
                OpDef::FloorTraceClamp { cp_offset_z } => {
                    if oi < op_f32.len() {
                        let grounded = hitboxes.and_then(|h| h.grounded_floor_z);
                        let g_bits = grounded.map_or(u32::MAX, f32::to_bits);
                        let floor_key = (cp0.pos, g_bits, cp_offset_z);
                        let z = if self.last_floor_key == floor_key {
                            self.last_floor_z
                        } else {
                            let mut floor_z = grounded.unwrap_or(cp0.pos[2]);
                            if let Some(tree) = bsp_tree {
                                let ray_start = [cp0.pos[0], cp0.pos[1], cp0.pos[2] + cp_offset_z];
                                let ray_end = [cp0.pos[0], cp0.pos[1], cp0.pos[2] - 512.0];
                                if let Some((frac, _)) = tree.trace_brush_ray(ray_start, ray_end) {
                                    if frac > 0.0 && frac < 1.0 {
                                        let hz = ray_start[2] + (ray_end[2] - ray_start[2]) * frac;
                                        floor_z = match grounded {
                                            Some(gz) if hz <= gz + 4.0 => hz.max(gz),
                                            Some(gz) => gz,
                                            None => hz,
                                        };
                                    }
                                }
                            }
                            let res = floor_z + 1.5;
                            self.last_floor_key = floor_key;
                            self.last_floor_z = res;
                            res
                        };
                        op_f32[oi] = z;
                    }
                }
                OpDef::TwistAroundAxis {
                    amount,
                    axis,
                    local_space,
                } => {
                    if n_twist_forces < twist_forces.len() && amount.abs() > 1e-4 {
                        let a_ws = if local_space {
                            cp0.transform_local(axis)
                        } else {
                            axis
                        };
                        let al = len3(a_ws);
                        if al > 1e-5 {
                            twist_forces[n_twist_forces] =
                                (amount, [a_ws[0] / al, a_ws[1] / al, a_ws[2] / al]);
                            n_twist_forces += 1;
                        }
                    }
                }
                OpDef::ConstrainDistanceToPath {
                    path,
                    min_dist,
                    max_dist0,
                    max_dist_mid,
                    max_dist1,
                    travel_time,
                } => {
                    if n_path_constraints < path_constraints.len() {
                        let (s, m, e) = calculate_path_values(path, cp0, cp1, &mut self.rng);
                        path_constraints[n_path_constraints] = (
                            s,
                            m,
                            e,
                            min_dist * scale,
                            max_dist0 * scale,
                            if max_dist_mid >= 0.0 {
                                max_dist_mid * scale
                            } else {
                                -1.0
                            },
                            if max_dist1 >= 0.0 {
                                max_dist1 * scale
                            } else {
                                -1.0
                            },
                            travel_time.max(0.001),
                        );
                        n_path_constraints += 1;
                    }
                }
                _ => {}
            }
        }

        const MAX_HB_CACHE: usize = 32;
        let mut hb_delta_mats: [std::mem::MaybeUninit<[[f32; 4]; 3]>; MAX_HB_CACHE] =
            [const { std::mem::MaybeUninit::uninit() }; MAX_HB_CACHE];
        let mut hb_delta_count = 0usize;
        let mut hb_any_moved = false;
        if has_lock_to_bone {
            if let Some(hb_set) = hitboxes {
                let n_hb = hb_set.boxes.len().min(hb_set.prev_boxes.len()).min(MAX_HB_CACHE);
                hb_delta_count = n_hb;
                for hbi in 0..n_hb {
                    let cm = &hb_set.boxes[hbi].bone_world;
                    let pm = &hb_set.prev_boxes[hbi].bone_world;
                    let mut dm = [[0.0f32; 4]; 3];
                    for r in 0..3 {
                        for c in 0..4 {
                            let d = cm[r][c] - pm[r][c];
                            dm[r][c] = d;
                            if d.abs() > 1e-6 {
                                hb_any_moved = true;
                            }
                        }
                    }
                    hb_delta_mats[hbi].write(dm);
                }
            }
        }

        // Pass 1: Compact expired particles once, updating `age` & `first_step`
        let cur_time = self.cur_time;
        let mut i = 0usize;
        while i < self.particles.len() {
            let p = &mut self.particles[i];
            p.first_step = p.age < 0.0;
            let age = (cur_time - p.creation_time).max(0.0);
            if age >= p.lifetime.max(1e-4) {
                self.particles.swap_remove(i);
            } else {
                p.age = age;
                i += 1;
            }
        }
        if self.particles.is_empty() {
            self.prev_dt = eff_dt;
            return;
        }

        // Pass 2: Operator-outer x Particle-inner (eliminates N_p * N_ops 21-way enum dispatch,
        // hoists per-op invariants, and unlocks AVX2 auto-vectorization over contiguous particles!)
        let dt2 = eff_dt * eff_dt;
        let particles = &mut self.particles[..];
        for (oi, op) in def.ops.iter().enumerate() {
            match *op {
                OpDef::MovementBasic { gravity, drag } => {
                    let ratio = if oi < op_f32.len() {
                        op_f32[oi]
                    } else {
                        eff_dt_over_prev * (1.0 - drag.clamp(0.0, 0.99)).powf(eff_dt_x30)
                    };
                    let base_acc = [
                        gravity[0] * scale,
                        gravity[1] * scale,
                        gravity[2] * scale,
                    ];
                    let base_acc_dt2 = [
                        base_acc[0] * dt2,
                        base_acc[1] * dt2,
                        base_acc[2] * dt2,
                    ];
                    if n_twist_forces == 0 && !def.has_collision && n_path_constraints == 0 {
                        // Ultra-tight vectorizable Verlet fast path (90% of all systems!)
                        for p in particles.iter_mut() {
                            let old_pos = p.pos;
                            p.pos = [
                                old_pos[0] + (old_pos[0] - p.prev_pos[0]) * ratio + base_acc_dt2[0],
                                old_pos[1] + (old_pos[1] - p.prev_pos[1]) * ratio + base_acc_dt2[1],
                                old_pos[2] + (old_pos[2] - p.prev_pos[2]) * ratio + base_acc_dt2[2],
                            ];
                            p.prev_pos = old_pos;
                        }
                    } else {
                        let coll_tree = if def.has_collision { bsp_tree } else { None };
                        let bounce = def.collision_bounce.clamp(0.0, 0.85);
                        for p in particles.iter_mut() {
                            let old_pos = p.pos;
                            let mut acc = base_acc;
                            for &(amount, axis_ws) in &twist_forces[..n_twist_forces] {
                                let mut ofs = [
                                    old_pos[0] - cp0.pos[0],
                                    old_pos[1] - cp0.pos[1],
                                    old_pos[2] - cp0.pos[2],
                                ];
                                let l2 = dot3(ofs, ofs);
                                if l2 > 1e-6 {
                                    let inv = 1.0 / l2.sqrt();
                                    ofs = [ofs[0] * inv, ofs[1] * inv, ofs[2] * inv];
                                    let par = dot3(ofs, axis_ws);
                                    ofs = [
                                        ofs[0] - ofs[0] * par,
                                        ofs[1] - ofs[1] * par,
                                        ofs[2] - ofs[2] * par,
                                    ];
                                    let pl2 = dot3(ofs, ofs);
                                    if pl2 > 1e-6 {
                                        let pinv = 1.0 / pl2.sqrt();
                                        ofs = [ofs[0] * pinv, ofs[1] * pinv, ofs[2] * pinv];
                                        let tang = cross3(ofs, axis_ws);
                                        let am_s = amount * scale;
                                        acc[0] += tang[0] * am_s;
                                        acc[1] += tang[1] * am_s;
                                        acc[2] += tang[2] * am_s;
                                    }
                                }
                            }
                            let mut next = [
                                old_pos[0] + (old_pos[0] - p.prev_pos[0]) * ratio + acc[0] * dt2,
                                old_pos[1] + (old_pos[1] - p.prev_pos[1]) * ratio + acc[1] * dt2,
                                old_pos[2] + (old_pos[2] - p.prev_pos[2]) * ratio + acc[2] * dt2,
                            ];
                            if let Some(tree) = coll_tree {
                                if let Some((frac, normal)) = tree.trace_brush_ray(old_pos, next) {
                                    let v = [
                                        next[0] - old_pos[0],
                                        next[1] - old_pos[1],
                                        next[2] - old_pos[2],
                                    ];
                                    if frac > 0.0 && len3(normal) > 1e-4 {
                                        let hit = [
                                            old_pos[0] + v[0] * frac + normal[0],
                                            old_pos[1] + v[1] * frac + normal[1],
                                            old_pos[2] + v[2] * frac + normal[2],
                                        ];
                                        let vn = dot3(v, normal);
                                        let refl = [
                                            v[0] - (1.0 + bounce) * vn * normal[0],
                                            v[1] - (1.0 + bounce) * vn * normal[1],
                                            v[2] - (1.0 + bounce) * vn * normal[2],
                                        ];
                                        let rem = (1.0 - frac).max(0.0);
                                        next = [
                                            hit[0] + refl[0] * rem,
                                            hit[1] + refl[1] * rem,
                                            hit[2] + refl[2] * rem,
                                        ];
                                        p.prev_pos = [
                                            next[0] - refl[0],
                                            next[1] - refl[1],
                                            next[2] - refl[2],
                                        ];
                                        p.pos = next;
                                        continue;
                                    } else {
                                        next = [
                                            old_pos[0] - v[0] * bounce,
                                            old_pos[1] - v[1] * bounce,
                                            old_pos[2] - v[2] * bounce,
                                        ];
                                    }
                                }
                            }
                            p.prev_pos = old_pos;
                            p.pos = next;
                            for &(s_pt, m_pt, e_pt, min_d, max_d0, max_dm, max_d1, travel) in
                                &path_constraints[..n_path_constraints]
                            {
                                let pt = ((cur_time - p.creation_time) / travel).clamp(0.0, 1.0);
                                let center = eval_quad_bezier(s_pt, m_pt, e_pt, pt);
                                let r_mid = if max_dm >= 0.0 { max_dm } else { max_d0 };
                                let r_end = if max_d1 >= 0.0 { max_d1 } else { r_mid };
                                let r0 = max_d0 + (r_mid - max_d0) * pt;
                                let r1 = r_mid + (r_end - r_mid) * pt;
                                let max_d = r0 + (r1 - r0) * pt;
                                let pts = [
                                    p.pos[0] - center[0],
                                    p.pos[1] - center[1],
                                    p.pos[2] - center[2],
                                ];
                                let d2 = dot3(pts, pts);
                                if d2 > max_d * max_d {
                                    let inv = max_d / d2.sqrt();
                                    p.pos = [
                                        center[0] + pts[0] * inv,
                                        center[1] + pts[1] * inv,
                                        center[2] + pts[2] * inv,
                                    ];
                                } else if d2 < min_d * min_d {
                                    if d2 > 1e-10 {
                                        let inv = min_d / d2.sqrt();
                                        p.pos = [
                                            center[0] + pts[0] * inv,
                                            center[1] + pts[1] * inv,
                                            center[2] + pts[2] * inv,
                                        ];
                                    } else {
                                        p.pos = [
                                            center[0] + cp0.fwd[0] * min_d,
                                            center[1] + cp0.fwd[1] * min_d,
                                            center[2] + cp0.fwd[2] * min_d,
                                        ];
                                    }
                                }
                            }
                        }
                    }
                }
                OpDef::RadiusScale {
                    start_time,
                    end_time,
                    start_scale,
                    end_scale,
                    bias,
                    ease_in_out,
                } => {
                    let inv_span = 1.0 / (end_time - start_time).max(1e-4);
                    let exp = if oi < op_f32.len() {
                        op_f32[oi]
                    } else {
                        bias_exponent(bias)
                    };
                    let d_scale = end_scale - start_scale;
                    let unit_exp = (exp - 1.0).abs() < 1e-4;
                    for p in particles.iter_mut() {
                        let t = p.age * p.inv_lifetime;
                        let mut u = ((t - start_time) * inv_span).clamp(0.0, 1.0);
                        if ease_in_out {
                            u = smoothstep01(u);
                        }
                        if !unit_exp {
                            u = source_bias_exp(u, exp);
                        }
                        p.radius = p.init_radius * (start_scale + d_scale * u);
                    }
                }
                OpDef::ColorFade {
                    target,
                    start_time,
                    end_time,
                    ease_in_out,
                } => {
                    let inv_span = 1.0 / (end_time - start_time).max(1e-4);
                    let tgt = color_override.unwrap_or(target);
                    for p in particles.iter_mut() {
                        let t = p.age * p.inv_lifetime;
                        let mut u = ((t - start_time) * inv_span).clamp(0.0, 1.0);
                        if ease_in_out {
                            u = smoothstep01(u);
                        }
                        p.color[0] = p.init_color[0] + (tgt[0] - p.init_color[0]) * u;
                        p.color[1] = p.init_color[1] + (tgt[1] - p.init_color[1]) * u;
                        p.color[2] = p.init_color[2] + (tgt[2] - p.init_color[2]) * u;
                    }
                }
                OpDef::AlphaFadeAndDecay {
                    start_alpha,
                    end_alpha,
                    start_fade_in,
                    end_fade_in,
                    start_fade_out,
                    end_fade_out,
                } => {
                    let has_in = end_fade_in > start_fade_in;
                    let inv_in = 1.0 / (end_fade_in - start_fade_in).max(1e-4);
                    let has_out = end_fade_out > start_fade_out;
                    let inv_out = 1.0 / (end_fade_out - start_fade_out).max(1e-4);
                    for p in particles.iter_mut() {
                        let t = p.age * p.inv_lifetime;
                        let mult = if has_in && t < end_fade_in {
                            let u = smoothstep01(((t - start_fade_in) * inv_in).clamp(0.0, 1.0));
                            start_alpha + (1.0 - start_alpha) * u
                        } else if has_out && t >= start_fade_out {
                            let u = smoothstep01(((t - start_fade_out) * inv_out).clamp(0.0, 1.0));
                            1.0 + (end_alpha - 1.0) * u
                        } else {
                            1.0
                        };
                        p.alpha = (p.init_alpha * mult).clamp(0.0, 1.0);
                    }
                }
                OpDef::AlphaFadeInRandom {
                    time_min,
                    time_max,
                    proportional,
                } => {
                    let dt_range = time_max - time_min;
                    for p in particles.iter_mut() {
                        let h = ((p.seed.wrapping_mul(2654435761)) & 0xFFFF) as f32 * (1.0 / 65535.0);
                        let ft = (time_min + dt_range * h).max(1e-4);
                        let x = if proportional { p.age * p.inv_lifetime } else { p.age };
                        if x < ft {
                            p.alpha = p.init_alpha * (x / ft).clamp(0.0, 1.0);
                        }
                    }
                }
                OpDef::AlphaFadeOutRandom {
                    time_min,
                    time_max,
                    proportional,
                    ease_in_out,
                } => {
                    let dt_range = time_max - time_min;
                    for p in particles.iter_mut() {
                        let h = ((p.seed.wrapping_mul(2246822519)) & 0xFFFF) as f32 * (1.0 / 65535.0);
                        let ft = (time_min + dt_range * h).max(1e-4);
                        let x = if proportional { p.age * p.inv_lifetime } else { p.age };
                        let start = if proportional { 1.0 - ft } else { p.lifetime.max(1e-4) - ft };
                        if x > start {
                            let mut u = ((x - start) / ft).clamp(0.0, 1.0);
                            if ease_in_out {
                                u = smoothstep01(u);
                            }
                            p.alpha = p.init_alpha * (1.0 - u);
                        }
                    }
                }
                OpDef::LifespanDecay
                | OpDef::RemapDotProductToScalar { .. }
                | OpDef::TwistAroundAxis { .. }
                | OpDef::ConstrainDistanceToPath { .. } => {}
                OpDef::RotationSpinRoll {
                    spin_deg_min,
                    spin_deg,
                } => {
                    let fallback_rate = (if spin_deg.abs() > 1e-4 {
                        spin_deg
                    } else {
                        spin_deg_min
                    })
                    .to_radians();
                    for p in particles.iter_mut() {
                        let rate = if p.rot_speed_rad.abs() > 1e-5 {
                            p.rot_speed_rad
                        } else {
                            fallback_rate
                        };
                        p.rotation_rad += rate * eff_dt;
                    }
                }
                OpDef::RotationBasic => {
                    for p in particles.iter_mut() {
                        p.rotation_rad += p.rot_speed_rad * eff_dt;
                    }
                }
                OpDef::OscillateScalar {
                    field,
                    rate_min,
                    rate_max,
                    freq_min,
                    freq_max,
                    proportional,
                    start_end_proportional,
                    start_time_min,
                    start_time_max,
                    end_time_min,
                    end_time_max,
                    osc_mult,
                    osc_add,
                } => {
                    let st_d = start_time_max - start_time_min;
                    let et_d = end_time_max - end_time_min;
                    let r_d = rate_max - rate_min;
                    let f_d = freq_max - freq_min;
                    let base_phase = osc_mult * cur_time + osc_add;
                    for p in particles.iter_mut() {
                        let t = p.age * p.inv_lifetime;
                        let h_st = ((p.seed.wrapping_mul(1103515245)) & 0xFFFF) as f32 * (1.0 / 65535.0);
                        let h_et = ((p.seed.wrapping_mul(214013)) & 0xFFFF) as f32 * (1.0 / 65535.0);
                        let st = start_time_min + st_d * h_st;
                        let et = end_time_min + et_d * h_et;
                        let op_t = if start_end_proportional { t } else { p.age };
                        if op_t >= st && op_t < et {
                            let h1 = (p.seed & 0xFFFF) as f32 * (1.0 / 65535.0);
                            let h2 = ((p.seed >> 16) & 0xFFFF) as f32 * (1.0 / 65535.0);
                            let r = rate_min + r_d * h1;
                            let f = freq_min + f_d * h2;
                            let phase = if proportional {
                                osc_mult * t * f + osc_add
                            } else {
                                base_phase * f
                            };
                            let osc = sin_est_01(phase) * r * eff_dt;
                            match field {
                                3 => p.radius += osc * scale,
                                4 => p.rotation_rad += osc,
                                7 => p.alpha = (p.alpha + osc).clamp(0.0, 1.0),
                                _ => {}
                            }
                        }
                    }
                }
                OpDef::OscillateVector {
                    rate_min,
                    rate_max,
                    freq_min,
                    freq_max,
                } => {
                    let dt12 = eff_dt * 12.0;
                    for p in particles.iter_mut() {
                        for k in 0..3 {
                            let h = (p.seed.wrapping_add((k as u32 + 1).wrapping_mul(0x9E3779B9))
                                & 0xFFFF) as f32
                                * (1.0 / 65535.0);
                            let r = rate_min[k] + (rate_max[k] - rate_min[k]) * h;
                            let f = freq_min[k] + (freq_max[k] - freq_min[k]) * h;
                            p.pos[k] += (p.age * f * std::f32::consts::TAU).sin() * r * dt12;
                        }
                    }
                }
                OpDef::MovementLockToCp { lock_rotation, .. } => {
                    let has_rot = lock_rotation && cp0_has_rot;
                    if cp_delta != [0.0; 3] || has_rot {
                        for p in particles.iter_mut() {
                            if p.first_step {
                                continue;
                            }
                            let t = p.age * p.inv_lifetime;
                            let lock = if t < p.lock_start {
                                1.0
                            } else if t < p.lock_end {
                                let span = (p.lock_end - p.lock_start).max(1e-4);
                                1.0 - ((t - p.lock_start) / span).clamp(0.0, 1.0)
                            } else {
                                continue;
                            };
                            if has_rot {
                                let apply_rigid = |pt: [f32; 3]| -> [f32; 3] {
                                    let rel = [
                                        pt[0] - cp0.prev_pos[0],
                                        pt[1] - cp0.prev_pos[1],
                                        pt[2] - cp0.prev_pos[2],
                                    ];
                                    let lx = dot3(rel, cp0.prev_fwd);
                                    let ly = -dot3(rel, cp0.prev_right);
                                    let lz = dot3(rel, cp0.prev_up);
                                    let nr = cp0.transform_local([lx, ly, lz]);
                                    let tgt = [
                                        cp0.pos[0] + nr[0],
                                        cp0.pos[1] + nr[1],
                                        cp0.pos[2] + nr[2],
                                    ];
                                    [
                                        pt[0] + (tgt[0] - pt[0]) * lock,
                                        pt[1] + (tgt[1] - pt[1]) * lock,
                                        pt[2] + (tgt[2] - pt[2]) * lock,
                                    ]
                                };
                                p.pos = apply_rigid(p.pos);
                                p.prev_pos = apply_rigid(p.prev_pos);
                            } else {
                                let dx = cp_delta[0] * lock;
                                let dy = cp_delta[1] * lock;
                                let dz = cp_delta[2] * lock;
                                p.pos[0] += dx;
                                p.pos[1] += dy;
                                p.pos[2] += dz;
                                p.prev_pos[0] += dx;
                                p.prev_pos[1] += dy;
                                p.prev_pos[2] += dz;
                            }
                        }
                    }
                }
                OpDef::MovementLockToCp1 { lock_rotation, .. } => {
                    let has_rot = lock_rotation && cp1_has_rot;
                    if cp1_delta != [0.0; 3] || has_rot {
                        for p in particles.iter_mut() {
                            if p.first_step {
                                continue;
                            }
                            let t = p.age * p.inv_lifetime;
                            let lock = if t < p.lock_start {
                                1.0
                            } else if t < p.lock_end {
                                let span = (p.lock_end - p.lock_start).max(1e-4);
                                1.0 - ((t - p.lock_start) / span).clamp(0.0, 1.0)
                            } else {
                                continue;
                            };
                            let dx = cp1_delta[0] * lock;
                            let dy = cp1_delta[1] * lock;
                            let dz = cp1_delta[2] * lock;
                            p.pos[0] += dx;
                            p.pos[1] += dy;
                            p.pos[2] += dz;
                            p.prev_pos[0] += dx;
                            p.prev_pos[1] += dy;
                            p.prev_pos[2] += dz;
                        }
                    }
                }
                OpDef::RemapScalar {
                    in_field,
                    in_min,
                    in_max,
                    out_field,
                    out_min,
                    out_max,
                } => {
                    let span = in_max - in_min;
                    let inv_span = if span.abs() > 1e-6 { 1.0 / span } else { 0.0 };
                    let out_d = out_max - out_min;
                    for p in particles.iter_mut() {
                        let in_v = match in_field {
                            1 => p.lifetime,
                            3 => p.radius,
                            4 => p.rotation_rad,
                            7 => p.alpha,
                            8 => p.creation_time,
                            10 => p.trail_length,
                            _ => p.radius,
                        };
                        let u = if inv_span != 0.0 {
                            ((in_v - in_min) * inv_span).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let out_v = out_min + out_d * u;
                        match out_field {
                            3 => p.radius = out_v.max(0.05),
                            4 => p.rotation_rad = out_v,
                            7 => p.alpha = out_v.clamp(0.0, 1.0),
                            10 => p.trail_length = out_v.max(0.005),
                            _ => {}
                        }
                    }
                }
                OpDef::MovementFollowCp {
                    catch_up_speed,
                    lerp_radius_speed,
                } => {
                    if let Some(sim) = flame_sim {
                        let catch_step = catch_up_speed * eff_dt;
                        let rad_step = lerp_radius_speed * eff_dt;
                        let inv_eff_dt = 1.0 / eff_dt.max(1e-6);
                        for p in particles.iter_mut() {
                            if let Some(pt) = sim.cp_slot(p.target_cp) {
                                if pt.slot_gen == p.target_cp_gen {
                                    let old_pos = p.pos;
                                    let step_frac = if p.first_step {
                                        (p.age * inv_eff_dt).clamp(0.0, 1.0)
                                    } else {
                                        1.0
                                    };
                                    let mut next = [
                                        old_pos[0] + (pt.pos[0] - pt.prev_pos[0]) * step_frac,
                                        old_pos[1] + (pt.pos[1] - pt.prev_pos[1]) * step_frac,
                                        old_pos[2] + (pt.pos[2] - pt.prev_pos[2]) * step_frac,
                                    ];
                                    if catch_up_speed > 1e-4 {
                                        let to_cp = [
                                            pt.pos[0] - next[0],
                                            pt.pos[1] - next[1],
                                            pt.pos[2] - next[2],
                                        ];
                                        let dist = len3(to_cp);
                                        if dist > 1e-4 {
                                            let s = catch_step.min(dist) / dist;
                                            next[0] += to_cp[0] * s;
                                            next[1] += to_cp[1] * s;
                                            next[2] += to_cp[2] * s;
                                        }
                                    }
                                    if pt.hit_wall > 0 {
                                        if let Some(tree) = bsp_tree {
                                            if let Some((frac, normal)) =
                                                tree.trace_brush_ray(old_pos, next)
                                            {
                                                if frac > 0.0 && len3(normal) > 1e-4 {
                                                    next = [
                                                        old_pos[0]
                                                            + (next[0] - old_pos[0]) * frac
                                                            + normal[0] * 4.0,
                                                        old_pos[1]
                                                            + (next[1] - old_pos[1]) * frac
                                                            + normal[1] * 4.0,
                                                        old_pos[2]
                                                            + (next[2] - old_pos[2]) * frac
                                                            + normal[2] * 4.0,
                                                    ];
                                                }
                                            }
                                        }
                                    }
                                    p.prev_pos = old_pos;
                                    p.pos = next;
                                    if lerp_radius_speed > 1e-4 {
                                        let target_r = pt.radius * scale;
                                        let dr = target_r - p.radius;
                                        let step_r = rad_step.min(dr.abs());
                                        p.radius += dr.signum() * step_r;
                                    }
                                } else {
                                    let old_pos = p.pos;
                                    p.pos[2] += JI_FLAME_UP_SPEED * eff_dt;
                                    p.prev_pos = old_pos;
                                }
                            }
                        }
                    }
                }
                OpDef::RemapDistanceToCpScalar {
                    cp,
                    dist_min,
                    dist_max,
                    out_field,
                    out_min,
                    out_max,
                    scale_initial,
                    active_range,
                } => {
                    let ref_pos = if cp == 0 {
                        cp0.pos
                    } else if let Some(pt) = flame_sim.and_then(|s| s.cp_slot(cp)) {
                        pt.pos
                    } else {
                        cp0.pos
                    };
                    let inv_span = 1.0 / (dist_max - dist_min).max(1e-4);
                    let out_d = out_max - out_min;
                    for p in particles.iter_mut() {
                        let dist = len3([
                            p.pos[0] - ref_pos[0],
                            p.pos[1] - ref_pos[1],
                            p.pos[2] - ref_pos[2],
                        ]);
                        if active_range && (dist < dist_min || dist > dist_max) {
                            continue;
                        }
                        let u = ((dist - dist_min) * inv_span).clamp(0.0, 1.0);
                        let val = out_min + out_d * u;
                        match out_field {
                            3 => p.radius = if scale_initial { p.init_radius * val } else { val },
                            7 => {
                                let clamped = val.clamp(0.0, 1.0);
                                p.alpha = if scale_initial {
                                    (p.init_alpha * clamped).clamp(0.0, 1.0)
                                } else {
                                    clamped
                                };
                            }
                            16 => {
                                let clamped = val.clamp(0.0, 1.0);
                                p.alpha2 = if scale_initial {
                                    (p.alpha2 * clamped).clamp(0.0, 1.0)
                                } else {
                                    clamped
                                };
                            }
                            _ => {}
                        }
                    }
                }
                OpDef::RemapDistanceToCpVector {
                    cp,
                    dist_min,
                    dist_max,
                    out_field,
                    out_min,
                    out_max,
                    active_range,
                } => {
                    if out_field == 6 {
                        let ref_pos = if cp == 0 {
                            cp0.pos
                        } else if let Some(pt) = flame_sim.and_then(|s| s.cp_slot(cp)) {
                            pt.pos
                        } else {
                            cp0.pos
                        };
                        let inv_span = 1.0 / (dist_max - dist_min).max(1e-4);
                        let d0 = out_max[0] - out_min[0];
                        let d1 = out_max[1] - out_min[1];
                        let d2 = out_max[2] - out_min[2];
                        for p in particles.iter_mut() {
                            let dist = len3([
                                p.pos[0] - ref_pos[0],
                                p.pos[1] - ref_pos[1],
                                p.pos[2] - ref_pos[2],
                            ]);
                            if active_range && (dist < dist_min || dist > dist_max) {
                                continue;
                            }
                            let u = ((dist - dist_min) * inv_span).clamp(0.0, 1.0);
                            p.color = [
                                (out_min[0] + d0 * u).clamp(0.0, 1.0),
                                (out_min[1] + d1 * u).clamp(0.0, 1.0),
                                (out_min[2] + d2 * u).clamp(0.0, 1.0),
                            ];
                        }
                    }
                }
                OpDef::MovementLockToBone {
                    fade_start,
                    fade_end,
                } => {
                    if hb_any_moved {
                        if let Some(hb_set) = hitboxes {
                            let age_threshold = if fade_end <= 0.0 { 1.0e20 } else { fade_end };
                            let has_fade = fade_end > fade_start;
                            let iscale = if has_fade { 1.0 / (fade_end - fade_start) } else { 0.0 };
                            for p in particles.iter_mut() {
                                if p.first_step || p.age >= age_threshold || p.hitbox_idx < 0 {
                                    continue;
                                }
                                let idx = p.hitbox_idx as usize;
                                let mut delta = if idx < hb_delta_count {
                                    let hb = &hb_set.boxes[idx];
                                    let lx = hb.bbmin[0] + (hb.bbmax[0] - hb.bbmin[0]) * p.hitbox_uvw[0];
                                    let ly = hb.bbmin[1] + (hb.bbmax[1] - hb.bbmin[1]) * p.hitbox_uvw[1];
                                    let lz = hb.bbmin[2] + (hb.bbmax[2] - hb.bbmin[2]) * p.hitbox_uvw[2];
                                    // SAFETY: `0..hb_delta_count` were initialized above when `has_lock_to_bone`.
                                    let dm = unsafe { hb_delta_mats[idx].assume_init_ref() };
                                    [
                                        dm[0][0] * lx + dm[0][1] * ly + dm[0][2] * lz + dm[0][3],
                                        dm[1][0] * lx + dm[1][1] * ly + dm[1][2] * lz + dm[1][3],
                                        dm[2][0] * lx + dm[2][1] * ly + dm[2][2] * lz + dm[2][3],
                                    ]
                                } else if let (Some(cur_hb), Some(prev_hb)) =
                                    (hb_set.boxes.get(idx), hb_set.prev_boxes.get(idx))
                                {
                                    let cur_w = cur_hb.eval_uvw(p.hitbox_uvw);
                                    let prev_w = prev_hb.eval_uvw(p.hitbox_uvw);
                                    [
                                        cur_w[0] - prev_w[0],
                                        cur_w[1] - prev_w[1],
                                        cur_w[2] - prev_w[2],
                                    ]
                                } else {
                                    continue;
                                };
                                if has_fade && p.age > fade_start {
                                    let w = (1.0 - (p.age - fade_start) * iscale).clamp(0.0, 1.0);
                                    delta[0] *= w;
                                    delta[1] *= w;
                                    delta[2] *= w;
                                }
                                p.pos[0] += delta[0];
                                p.pos[1] += delta[1];
                                p.pos[2] += delta[2];
                                p.prev_pos[0] += delta[0];
                                p.prev_pos[1] += delta[1];
                                p.prev_pos[2] += delta[2];
                            }
                        }
                    }
                }
                OpDef::FloorTraceClamp { cp_offset_z } => {
                    let z = if oi < op_f32.len() {
                        op_f32[oi]
                    } else {
                        let grounded = hitboxes.and_then(|h| h.grounded_floor_z);
                        let mut floor_z = grounded.unwrap_or(cp0.pos[2]);
                        if let Some(tree) = bsp_tree {
                            let ray_start = [cp0.pos[0], cp0.pos[1], cp0.pos[2] + cp_offset_z];
                            let ray_end = [cp0.pos[0], cp0.pos[1], cp0.pos[2] - 512.0];
                            if let Some((frac, _)) = tree.trace_brush_ray(ray_start, ray_end) {
                                if frac > 0.0 && frac < 1.0 {
                                    let hz = ray_start[2] + (ray_end[2] - ray_start[2]) * frac;
                                    floor_z = match grounded {
                                        Some(gz) if hz <= gz + 4.0 => hz.max(gz),
                                        Some(gz) => gz,
                                        None => hz,
                                    };
                                }
                            }
                        }
                        floor_z + 1.5
                    };
                    for p in particles.iter_mut() {
                        p.pos[2] = z;
                        p.prev_pos[2] = z;
                    }
                }
            }
        }

        self.prev_dt = eff_dt;
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_one(
        &mut self,
        def: &ParticleSystemDef,
        mat: &ParticleMaterial,
        cp0: &ControlPoint0,
        cp1: &ControlPoint0,
        flame_sim: Option<&FlameManagerSim>,
        hitboxes: Option<&ModelHitboxSet>,
        parent_particles: Option<&[Particle]>,
        subframe_frac: f32,
        dt: f32,
        spawn_time: f32,
        scale: f32,
        color_override: Option<[f32; 3]>,
    ) {
        let mut p = Particle {
            pos: cp0.pos,
            prev_pos: cp0.pos,
            creation_time: spawn_time,
            age: -1.0,
            lifetime: 1.0,
            inv_lifetime: 1.0,
            init_radius: def.default_radius * scale,
            radius: def.default_radius * scale,
            init_color: def.default_color,
            color: def.default_color,
            init_alpha: def.default_alpha,
            alpha: def.default_alpha,
            alpha2: 1.0,
            rotation_rad: 0.0,
            rot_speed_rad: 0.0,
            cached_rot_rad: 0.0,
            cached_sin_rot: 0.0,
            cached_cos_rot: 1.0,
            flip_u: false,
            first_step: true,
            seq: 0,
            trail_length: 0.1,
            seed: self.rng.next_u32(),
            lock_start: 1.0,
            lock_end: 1.0,
            target_cp: 0,
            target_cp_gen: 0,
            hitbox_idx: -1,
            hitbox_uvw: [0.5; 3],
        };

        let mut vel = [0.0f32; 3];
        // Exact Valve two-tier initializer order (`particles.cpp:1765-1813`):
        // pass 0 runs tier-1 initializers, pass 1 runs `InitMultipleOverride()` modifiers.
        for tier2 in [false, true] {
        for init in &def.inits {
            if init.is_tier2() != tier2 {
                continue;
            }
            match *init {
                InitDef::LifetimeRandom { min, max, exp } => {
                    p.lifetime = self.rng.range_exp(min, max, exp).max(0.02);
                }
                InitDef::LifetimeFromSequence { fps } => {
                    let span = mat.sheet.seq_frame_span(p.seq as usize);
                    p.lifetime = (span / fps.max(1.0)).max(0.05);
                }
                InitDef::RadiusRandom { min, max, exp } => {
                    let r = self.rng.range_exp(min, max, exp) * scale;
                    p.init_radius = r.max(0.05);
                    p.radius = p.init_radius;
                }
                InitDef::ColorRandom { c1, c2 } => {
                    let t = self.rng.f01();
                    p.init_color = [
                        c1[0] + (c2[0] - c1[0]) * t,
                        c1[1] + (c2[1] - c1[1]) * t,
                        c1[2] + (c2[2] - c1[2]) * t,
                    ];
                    p.color = p.init_color;
                }
                InitDef::AlphaRandom { min, max, exp } => {
                    p.init_alpha = self.rng.range_exp(min, max, exp).clamp(0.0, 1.0);
                    p.alpha = p.init_alpha;
                }
                InitDef::RotationRandom {
                    initial,
                    off_min,
                    off_max,
                    exp,
                } => {
                    let deg = initial + self.rng.range_exp(off_min, off_max, exp);
                    p.rotation_rad = deg.to_radians();
                }
                InitDef::RotationSpeedRandom {
                    constant,
                    min,
                    max,
                    exp,
                    randomly_flip,
                } => {
                    let mut spd = (constant + self.rng.range_exp(min, max, exp)).to_radians();
                    if randomly_flip && self.rng.f01() >= 0.5 {
                        spd = -spd;
                    }
                    p.rot_speed_rad += spd;
                }
                InitDef::RotationYawFlipRandom { flip_pct } => {
                    p.flip_u = self.rng.f01() < flip_pct;
                }
                InitDef::SequenceRandom { min, max } => {
                    if max >= min {
                        p.seq = min + (self.rng.next_u32() % (max - min + 1));
                    } else {
                        p.seq = min;
                    }
                }
                InitDef::TrailLengthRandom { min, max, exp } => {
                    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
                    p.trail_length = self.rng.range_exp(lo, hi, exp).max(0.005);
                }
                InitDef::PositionWithinSphere {
                    dist_min,
                    dist_max,
                    dist_bias,
                    speed_min,
                    speed_max,
                    speed_exp,
                    local_speed_min,
                    local_speed_max,
                    local_coords,
                } => {
                    // Uniform random unit direction on sphere
                    let z = self.rng.range(-1.0, 1.0);
                    let phi = self.rng.range(0.0, std::f32::consts::TAU);
                    let rxy = (1.0 - z * z).max(0.0).sqrt();
                    let dir = [rxy * phi.cos(), rxy * phi.sin(), z];

                    let (dlo, dhi) = if dist_min <= dist_max {
                        (dist_min, dist_max)
                    } else {
                        (dist_max, dist_min)
                    };
                    let dist = self.rng.range(dlo, dhi) * scale;
                    let mut ofs = [
                        dir[0] * dist * dist_bias[0],
                        dir[1] * dist * dist_bias[1],
                        dir[2] * dist * dist_bias[2],
                    ];
                    if local_coords {
                        ofs = cp0.transform_local(ofs);
                    }
                    for k in 0..3 {
                        p.pos[k] = cp0.pos[k] + ofs[k];
                    }

                    if speed_min.abs() > 1e-4 || speed_max.abs() > 1e-4 {
                        let spd = self.rng.range_exp(speed_min, speed_max, speed_exp) * scale;
                        for k in 0..3 {
                            vel[k] += dir[k] * spd;
                        }
                    }

                    let has_local_speed = local_speed_min != [0.0; 3] || local_speed_max != [0.0; 3];
                    if has_local_speed {
                        let ls = [
                            self.rng.range(local_speed_min[0], local_speed_max[0]) * scale,
                            self.rng.range(local_speed_min[1], local_speed_max[1]) * scale,
                            self.rng.range(local_speed_min[2], local_speed_max[2]) * scale,
                        ];
                        let ws = cp0.transform_local(ls);
                        for k in 0..3 {
                            vel[k] += ws[k];
                        }
                    }
                }
                InitDef::PositionWithinBox { min, max } => {
                    p.pos = [
                        cp0.pos[0] + self.rng.range(min[0], max[0]) * scale,
                        cp0.pos[1] + self.rng.range(min[1], max[1]) * scale,
                        cp0.pos[2] + self.rng.range(min[2], max[2]) * scale,
                    ];
                }
                InitDef::PositionModifyOffset {
                    min,
                    max,
                    local_space,
                } => {
                    let mut ofs = [
                        self.rng.range(min[0], max[0]) * scale,
                        self.rng.range(min[1], max[1]) * scale,
                        self.rng.range(min[2], max[2]) * scale,
                    ];
                    if local_space {
                        ofs = cp0.transform_local(ofs);
                    }
                    for k in 0..3 {
                        p.pos[k] += ofs[k];
                    }
                }
                InitDef::AssignTargetCp { start_cp, max_cp } => {
                    if let Some(sim) = flame_sim {
                        let cp = sim.target_cp.clamp(start_cp.max(1), max_cp.max(1));
                        p.target_cp = cp;
                        p.target_cp_gen = sim.cp_slot(cp).map(|pt| pt.slot_gen).unwrap_or(0);
                    }
                }
                InitDef::LifetimeFromCpLifeTime => {
                    if let Some(sim) = flame_sim {
                        let cp = if p.target_cp != 0 {
                            p.target_cp
                        } else {
                            sim.target_cp
                        };
                        if let Some(pt) = sim.cp_slot(cp) {
                            let rem = (pt.lifetime - pt.age).max(0.08);
                            p.lifetime = rem;
                        } else {
                            p.lifetime = JI_FLAME_LIFETIME;
                        }
                    } else {
                        p.lifetime = JI_FLAME_LIFETIME;
                    }
                }
                InitDef::RemapInitialScalar {
                    start_time,
                    end_time,
                    in_field,
                    in_min,
                    in_max,
                    out_field,
                    out_min,
                    out_max,
                    scale_initial,
                    active_range,
                } => {
                    if start_time != -1.0
                        && end_time != -1.0
                        && (spawn_time < start_time || spawn_time >= end_time)
                    {
                        continue;
                    }
                    let in_v = match in_field {
                        1 => p.lifetime,
                        3 => p.init_radius,
                        4 => p.rotation_rad,
                        7 => p.init_alpha,
                        8 => spawn_time,
                        10 => p.trail_length,
                        _ => spawn_time,
                    };
                    if active_range && (in_v < in_min || in_v > in_max) {
                        continue;
                    }
                    let span = in_max - in_min;
                    let u = if span.abs() > 1e-6 {
                        ((in_v - in_min) / span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let out_v = out_min + (out_max - out_min) * u;
                    match out_field {
                        1 => {
                            let v = if scale_initial { p.lifetime * out_v } else { out_v };
                            p.lifetime = v.max(0.015);
                        }
                        3 => {
                            let v = if scale_initial {
                                p.init_radius * out_v
                            } else {
                                out_v * scale
                            };
                            p.init_radius = v.max(0.05);
                            p.radius = p.init_radius;
                        }
                        4 => {
                            // `PARTICLE_ATTRIBUTE_ROTATION` (radians; used by `medicgun_beam_*_trail_stage*`
                            // to map `creation_time` [0..1000] -> [0..8000] rad spiral roll!)
                            p.rotation_rad = if scale_initial {
                                p.rotation_rad * out_v
                            } else {
                                out_v
                            };
                        }
                        7 => {
                            let v = if scale_initial { p.init_alpha * out_v } else { out_v };
                            p.init_alpha = v.clamp(0.0, 1.0);
                            p.alpha = p.init_alpha;
                        }
                        10 => {
                            let v = if scale_initial {
                                p.trail_length * out_v
                            } else {
                                out_v
                            };
                            p.trail_length = v.max(0.005);
                        }
                        _ => {}
                    }
                }
                InitDef::RemapScalarToVector {
                    start_time,
                    end_time,
                    in_field,
                    in_min,
                    in_max,
                    out_field,
                    out_min,
                    out_max,
                    scale_initial,
                    local_coords,
                } => {
                    if start_time != -1.0
                        && end_time != -1.0
                        && (spawn_time < start_time || spawn_time >= end_time)
                    {
                        continue;
                    }
                    let in_v = match in_field {
                        1 => p.lifetime,
                        3 => p.init_radius,
                        7 => p.init_alpha,
                        8 => spawn_time,
                        _ => spawn_time,
                    };
                    let span = in_max - in_min;
                    let u = if span.abs() > 1e-6 {
                        ((in_v - in_min) / span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let raw = [
                        (out_min[0] + (out_max[0] - out_min[0]) * u) * scale,
                        (out_min[1] + (out_max[1] - out_min[1]) * u) * scale,
                        (out_min[2] + (out_max[2] - out_min[2]) * u) * scale,
                    ];
                    if out_field == 0 {
                        let ofs = if local_coords {
                            cp0.transform_local(raw)
                        } else {
                            raw
                        };
                        let world_pos = [
                            cp0.pos[0] + ofs[0],
                            cp0.pos[1] + ofs[1],
                            cp0.pos[2] + ofs[2],
                        ];
                        if scale_initial {
                            for k in 0..3 {
                                p.pos[k] *= world_pos[k];
                            }
                        } else {
                            p.pos = world_pos;
                        }
                        // Exact Valve `C_INIT_RemapScalarToVector` (`builtin_initializers.cpp:3193-3194`):
                        // writes BOTH `XYZ` and `PREV_XYZ`, zeroing any prior sphere speed.
                        vel = [0.0; 3];
                    }
                }
                InitDef::PositionWithinSphereCp1 {
                    dist_min,
                    dist_max,
                    dist_bias,
                    speed_min,
                    speed_max,
                    speed_exp,
                    local_coords,
                } => {
                    // Exact Valve `C_INIT_CreateWithinSphere::InitNewParticlesScalar`
                    // (`builtin_initializers.cpp:369-447`): bias before normalize!
                    let z = self.rng.range(-1.0, 1.0);
                    let phi = self.rng.range(0.0, std::f32::consts::TAU);
                    let rxy = (1.0 - z * z).max(0.0).sqrt();
                    let raw = [
                        rxy * phi.cos() * dist_bias[0],
                        rxy * phi.sin() * dist_bias[1],
                        z * dist_bias[2],
                    ];
                    let rl = len3(raw);
                    let dir = if rl > 1e-5 {
                        [raw[0] / rl, raw[1] / rl, raw[2] / rl]
                    } else {
                        [1.0, 0.0, 0.0]
                    };

                    let (dlo, dhi) = if dist_min <= dist_max {
                        (dist_min, dist_max)
                    } else {
                        (dist_max, dist_min)
                    };
                    let dist = self.rng.range(dlo, dhi) * scale;
                    let has_bias = (dist_bias[0] - 1.0).abs() > 1e-4
                        || (dist_bias[1] - 1.0).abs() > 1e-4
                        || (dist_bias[2] - 1.0).abs() > 1e-4;
                    let mut ofs = [dir[0] * dist, dir[1] * dist, dir[2] * dist];
                    if has_bias && local_coords {
                        ofs = cp1.transform_local(ofs);
                    }
                    for k in 0..3 {
                        p.pos[k] = cp1.pos[k] + ofs[k];
                    }
                    if speed_min.abs() > 1e-4 || speed_max.abs() > 1e-4 {
                        let (slo, shi) = if speed_min <= speed_max {
                            (speed_min, speed_max)
                        } else {
                            (speed_max, speed_min)
                        };
                        let spd = self.rng.range_exp(slo, shi, speed_exp) * scale;
                        for k in 0..3 {
                            vel[k] += dir[k] * spd;
                        }
                    }
                }
                InitDef::PositionAlongPathRandom { path, max_dist } => {
                    // Exact Valve `C_INIT_CreateAlongPath` (`builtin_initializers.cpp:2376-2416`)
                    let (start_p, mid_p, end_p) =
                        calculate_path_values(path, cp0, cp1, &mut self.rng);
                    let pt = self.rng.f01();
                    let mut pos = eval_quad_bezier(start_p, mid_p, end_p, pt);
                    if max_dist > 1e-4 {
                        let md = max_dist * scale;
                        pos[0] += self.rng.range(-md, md);
                        pos[1] += self.rng.range(-md, md);
                        pos[2] += self.rng.range(-md, md);
                    }
                    p.pos = pos;
                }
                InitDef::MoveBetweenPoints {
                    speed_min,
                    speed_max,
                    end_spread,
                    start_offset,
                } => {
                    // Exact Valve `C_INIT_MoveBetweenPoints::InitNewParticlesScalar`
                    // (`builtin_initializers.cpp:2463-2522`): sets velocity along CP0->CP1 and
                    // exact lifetime = dist / speed so tracer dies the instant it hits CP1!
                    let mut target = cp1.pos;
                    if end_spread > 1e-4 {
                        let z = self.rng.range(-1.0, 1.0);
                        let phi = self.rng.range(0.0, std::f32::consts::TAU);
                        let rxy = (1.0 - z * z).max(0.0).sqrt();
                        let r = self.rng.range(0.0, end_spread);
                        target[0] += rxy * phi.cos() * r;
                        target[1] += rxy * phi.sin() * r;
                        target[2] += z * r;
                    }
                    let mut delta = [
                        target[0] - p.pos[0],
                        target[1] - p.pos[1],
                        target[2] - p.pos[2],
                    ];
                    let mut dist = len3(delta);
                    if start_offset > 0.0 && dist > start_offset + 1.0 {
                        let s = start_offset / dist;
                        for k in 0..3 {
                            p.pos[k] += delta[k] * s;
                            delta[k] = target[k] - p.pos[k];
                        }
                        dist = len3(delta);
                    }
                    let (slo, shi) = if speed_min <= speed_max {
                        (speed_min, speed_max)
                    } else {
                        (speed_max, speed_min)
                    };
                    let spd = self.rng.range(slo, shi).max(1.0);
                    if dist > 1.0 {
                        p.lifetime = (dist / spd).max(0.004);
                        let inv_d = spd / dist;
                        vel = [delta[0] * inv_d, delta[1] * inv_d, delta[2] * inv_d];
                    } else {
                        p.lifetime = 0.001;
                        vel = [0.0; 3];
                    }
                }
                InitDef::PositionOnModel {
                    hitbox_scale,
                    dir_bias,
                    force_inside,
                } => {
                    // Exact Valve `C_INIT_CreateOnModel` + `GetRandomPointsOnControllingObjectHitBox`
                    // (`source-engine/game/shared/particlesystemquery.cpp:209-293`)!
                    let has_bias = dir_bias[0].abs() + dir_bias[1].abs() + dir_bias[2].abs() > 1e-4;
                    let n_iters = (force_inside.max(0) as usize).max(if has_bias { 5 } else { 0 }) + 1;
                    if let Some(hb_set) = hitboxes.filter(|h| !h.boxes.is_empty()) {
                        let rand_max = hitbox_scale;
                        let rand_min = 1.0 - hitbox_scale;
                        let mut best_goodness = -1.0e20f32;
                        let mut best_pos = cp0.pos;
                        let mut best_uvw = [0.5; 3];
                        let mut best_idx = 0usize;
                        for _ in 0..n_iters {
                            let try_hb = (self.rng.next_u32() as usize) % hb_set.boxes.len();
                            let u = self.rng.range(rand_min, rand_max);
                            let v = self.rng.range(rand_min, rand_max);
                            let w = self.rng.range(rand_min, rand_max);
                            let try_pos = hb_set.boxes[try_hb].eval_uvw([u, v, w]);
                            let rel = [
                                try_pos[0] - cp0.pos[0],
                                try_pos[1] - cp0.pos[1],
                                try_pos[2] - cp0.pos[2],
                            ];
                            let goodness = self.rng.range(0.0, 72.0) + dot3(rel, dir_bias);
                            if goodness > best_goodness {
                                best_goodness = goodness;
                                best_pos = try_pos;
                                best_uvw = [u, v, w];
                                best_idx = try_hb;
                            }
                        }
                        p.pos = best_pos;
                        p.hitbox_idx = best_idx as i16;
                        p.hitbox_uvw = best_uvw;
                        vel = [0.0; 3];
                    } else {
                        // Fallback when no MDL hitboxes are supplied: player bounding silhouette
                        let mut best_goodness = -1.0e20f32;
                        let mut best_pos = cp0.pos;
                        for _ in 0..n_iters {
                            let rel = [
                                self.rng.range(-12.0, 12.0) * scale,
                                self.rng.range(-12.0, 12.0) * scale,
                                self.rng.range(6.0, 68.0) * scale,
                            ];
                            let goodness = self.rng.range(0.0, 72.0) + dot3(rel, dir_bias);
                            if goodness > best_goodness {
                                best_goodness = goodness;
                                best_pos = [
                                    cp0.pos[0] + rel[0],
                                    cp0.pos[1] + rel[1],
                                    cp0.pos[2] + rel[2],
                                ];
                            }
                        }
                        p.pos = best_pos;
                        vel = [0.0; 3];
                    }
                }
                InitDef::PositionFromParentParticles {
                    vel_scale,
                    random_dist,
                } => {
                    let Some(parents) = parent_particles.filter(|pp| !pp.is_empty()) else {
                        // Exact Valve `C_INIT_CreateFromParentParticles` (`builtin_initializers.cpp:4064`):
                        // when no live parent particles exist, abort spawn immediately!
                        return;
                    };
                    let n = parents.len();
                    let pidx = if random_dist {
                        (self.rng.next_u32() as usize) % n
                    } else {
                        let cur = if self.parent_cursor >= n {
                            0
                        } else {
                            self.parent_cursor
                        };
                        self.parent_cursor = cur + 1;
                        cur
                    };
                    let parent = &parents[pidx];
                    let f = subframe_frac.clamp(0.0, 1.0);
                    let pos = [
                        parent.prev_pos[0] + (parent.pos[0] - parent.prev_pos[0]) * f,
                        parent.prev_pos[1] + (parent.pos[1] - parent.prev_pos[1]) * f,
                        parent.prev_pos[2] + (parent.pos[2] - parent.prev_pos[2]) * f,
                    ];
                    p.pos = pos;
                    if vel_scale.abs() > 1e-4 && dt > 1e-6 {
                        let inv_dt = vel_scale / dt;
                        vel = [
                            (pos[0] - parent.prev_pos[0]) * inv_dt,
                            (pos[1] - parent.prev_pos[1]) * inv_dt,
                            (pos[2] - parent.prev_pos[2]) * inv_dt,
                        ];
                    } else {
                        vel = [0.0; 3];
                    }
                }
                InitDef::RemapInitialDistanceToCpScalar {
                    cp,
                    dist_min,
                    dist_max,
                    out_field,
                    out_min,
                    out_max,
                    scale_initial,
                    active_range,
                } => {
                    let ref_pos = if cp == 0 {
                        cp0.pos
                    } else if let Some(pt) = flame_sim.and_then(|s| s.cp_slot(cp)) {
                        pt.pos
                    } else {
                        cp0.pos
                    };
                    let dist = len3([
                        p.pos[0] - ref_pos[0],
                        p.pos[1] - ref_pos[1],
                        p.pos[2] - ref_pos[2],
                    ]);
                    if active_range && (dist < dist_min || dist > dist_max) {
                        continue;
                    }
                    let span = (dist_max - dist_min).max(1e-4);
                    let u = ((dist - dist_min) / span).clamp(0.0, 1.0);
                    let val = out_min + (out_max - out_min) * u;
                    match out_field {
                        1 => {
                            let v = if scale_initial { p.lifetime * val } else { val };
                            p.lifetime = v.max(0.008);
                        }
                        3 => {
                            let v = if scale_initial {
                                p.init_radius * val
                            } else {
                                val * scale
                            };
                            p.init_radius = v.max(0.05);
                            p.radius = p.init_radius;
                        }
                        7 => {
                            let clamped = val.clamp(0.0, 1.0);
                            p.init_alpha = if scale_initial {
                                (p.init_alpha * clamped).clamp(0.0, 1.0)
                            } else {
                                clamped
                            };
                            p.alpha = p.init_alpha;
                        }
                        16 => {
                            let clamped = val.clamp(0.0, 1.0);
                            p.alpha2 = if scale_initial {
                                (p.alpha2 * clamped).clamp(0.0, 1.0)
                            } else {
                                clamped
                            };
                        }
                        _ => {}
                    }
                }
            }
        }
        }

        // Apply optional crit team color tint override (for crit explosions / crit rockets)
        if let Some(co) = color_override {
            p.init_color = co;
            p.color = co;
        }

        // Initialize LockToCP random fadeout bounds per particle
        for op in &def.ops {
            if let OpDef::MovementLockToCp {
                start_fadeout_min,
                start_fadeout_max,
                end_fadeout_min,
                end_fadeout_max,
                ..
            }
            | OpDef::MovementLockToCp1 {
                start_fadeout_min,
                start_fadeout_max,
                end_fadeout_min,
                end_fadeout_max,
                ..
            } = *op
            {
                p.lock_start = self.rng.range(start_fadeout_min, start_fadeout_max);
                p.lock_end = self.rng.range(end_fadeout_min, end_fadeout_max);
            }
            if let OpDef::RotationSpinRoll {
                spin_deg_min,
                spin_deg,
            } = *op
            {
                if spin_deg_min.abs() > 1e-4 && spin_deg.abs() > 1e-4 {
                    let sign = if (p.seed & 1) == 0 { 1.0 } else { -1.0 };
                    p.rot_speed_rad = self.rng.range(spin_deg_min, spin_deg).to_radians() * sign;
                }
            }
        }

        // Precompute `inv_lifetime` once at spawn & Verlet `prev_pos` (`pos - vel * dt`)
        p.inv_lifetime = 1.0 / p.lifetime.max(1e-4);
        for k in 0..3 {
            p.prev_pos[k] = p.pos[k] - vel[k] * dt;
        }
        self.particles.push(p);
    }

    fn is_dead(&self, def: &ParticleSystemDef, emitting: bool) -> bool {
        if !self.particles.is_empty() {
            return false;
        }
        if self.cur_time < 0.0 {
            return false;
        }
        if !emitting {
            return true;
        }
        for em in &def.emitters {
            match *em {
                EmitterDef::Instantaneous { start_time, .. } => {
                    if !self.emitted_instant && self.cur_time < start_time + 0.05 {
                        return false;
                    }
                }
                EmitterDef::Continuous {
                    start_time,
                    duration,
                    ..
                } => {
                    if duration <= 0.0 || self.cur_time <= start_time + duration {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Complete live particle tree (root + all recursive children from `.pcf`).
pub struct ActiveEffect {
    subs: Vec<SubSystemInstance>,
    cp0: ControlPoint0,
    cp1: ControlPoint0,
    attacker_vel: [f32; 3],
    flame_sim: Option<Box<FlameManagerSim>>,
    hitboxes: Option<ModelHitboxSet>,
    scale: f32,
    color_override: Option<[f32; 3]>,
    emitting: bool,
    touched_frame: u64,
}

impl ActiveEffect {
    fn spawn(
        bank: &ParticleBank,
        root_def_idx: usize,
        cp0: ControlPoint0,
        seed: u64,
        scale: f32,
        color_override: Option<[f32; 3]>,
    ) -> Self {
        let mut subs = Vec::new();
        collect_sub_instances(bank, root_def_idx, None, 0.0, seed, &mut subs);
        Self {
            subs,
            cp0,
            cp1: cp0,
            attacker_vel: [0.0; 3],
            flame_sim: None,
            hitboxes: None,
            scale,
            color_override,
            emitting: true,
            touched_frame: 0,
        }
    }

    fn step(&mut self, bank: &ParticleBank, dt: f32, bsp_tree: Option<&BspTree>) {
        // Clamp to Source's `m_flMaximumTimeStep = 0.05` (60..120 Hz substeps) for smooth trails & Verlet
        const MAX_STEP: f32 = 1.0 / 60.0;
        let mut rem = dt;
        let mut steps = 0;
        while rem > 1e-5 && steps < 16 {
            let s = rem.min(MAX_STEP);
            if let Some(sim) = self.flame_sim.as_deref_mut() {
                sim.step(s, self.emitting, &self.cp0, self.attacker_vel, bsp_tree);
            }
            let sim_ref = self.flame_sim.as_deref();
            let hb_ref = self.hitboxes.as_ref();
            for sub_i in 0..self.subs.len() {
                let (before, rest) = self.subs.split_at_mut(sub_i);
                let sub = &mut rest[0];
                let parent_particles = sub
                    .parent_sub
                    .and_then(|pi| before.get(pi))
                    .map(|ps| ps.particles.as_slice());
                let def = &bank.systems[sub.def_idx];
                let mat = &bank.materials[def.mat_idx];
                sub.step(
                    def,
                    mat,
                    &self.cp0,
                    &self.cp1,
                    sim_ref,
                    hb_ref,
                    parent_particles,
                    self.emitting,
                    s,
                    self.scale,
                    self.color_override,
                    bsp_tree,
                );
            }
            self.cp0.prev_pos = self.cp0.pos;
            self.cp0.prev_fwd = self.cp0.fwd;
            self.cp0.prev_right = self.cp0.right;
            self.cp0.prev_up = self.cp0.up;
            self.cp1.prev_pos = self.cp1.pos;
            self.cp1.prev_fwd = self.cp1.fwd;
            self.cp1.prev_right = self.cp1.right;
            self.cp1.prev_up = self.cp1.up;
            rem -= s;
            steps += 1;
            // Only copy `boxes -> prev_boxes` when another substep follows in this call;
            // steady 60+ FPS frames take 1 substep and `update_continuous_on_model` swaps them next frame!
            if rem > 1e-5 && steps < 16 {
                if let Some(ref mut hb) = self.hitboxes {
                    hb.prev_boxes.clone_from(&hb.boxes);
                }
            }
        }
    }

    fn is_dead(&self, bank: &ParticleBank) -> bool {
        if let Some(sim) = self.flame_sim.as_deref() {
            if sim.has_active_points() {
                return false;
            }
        }
        self.subs
            .iter()
            .all(|sub| sub.is_dead(&bank.systems[sub.def_idx], self.emitting))
    }
}

fn collect_sub_instances(
    bank: &ParticleBank,
    def_idx: usize,
    parent_sub: Option<usize>,
    delay_acc: f32,
    seed: u64,
    out: &mut Vec<SubSystemInstance>,
) {
    let Some(def) = bank.systems.get(def_idx) else {
        return;
    };
    let mut child_parent = parent_sub;
    if def.max_particles > 0 && !def.emitters.is_empty() && !def.renderers.is_empty() {
        let my_idx = out.len();
        let sub_seed = seed.wrapping_add((my_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        out.push(SubSystemInstance::new(
            def_idx,
            parent_sub,
            delay_acc,
            sub_seed,
            def.max_particles,
        ));
        child_parent = Some(my_idx);
    }
    for &(ch_idx, ch_delay) in &def.children {
        if out.len() >= 32 {
            break;
        }
        collect_sub_instances(bank, ch_idx, child_parent, delay_acc + ch_delay, seed, out);
    }
}

/// Unique deterministic identifier for a live particle system instance across frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EffectKey {
    Explosion(usize),
    BurningPlayer(u8),
    Flamethrower(u8, u8),
    Airblast(usize),
    RocketTrail(u16, u16),
    CritRocket(u16, u16),
    CritText(usize),
    Fireball(u16, u16),
    MuzzleFlash(usize),
    MinigunMuzzle(u8),
    BulletTracer(usize, u8),
    /// `(healer_eid, target_eid, variant_bits)` — `bit0 = charge_release`, `bit1 = pov_viewmodel`
    MediBeam(u8, u8, u8),
    /// `(healer_eid, target_eid, pov_viewmodel)` — Kritzkrieg/Quick-Fix/Vaccinator `medicgun_beam_attrib_overheal_*`
    MediBeamCustom(u8, u8, u8),
    /// `(healer_eid, pov_viewmodel)` — `medicgun_invulnstatus_fullcharge_red/blue` muzzle electricity
    MediFullCharge(u8, u8),
    /// `(teleporter_eid, team, level)` — `teleporter_{red,blue}_charged_level{1..3}`
    TeleporterCharged(u16, u8, u8),
    /// `(teleporter_eid, team, mode, level)` — `teleporter_{red,blue}_{entrance,exit}_level{1..3}`
    TeleporterDir(u16, u8, u8, u8),
}

/// Compact emitted particle quad (116 B, down from 152 B) ready to convert into 6 `FxVertex` vertices.
/// `uv0_rect` / `uv1_rect` store `[u_left, v_top, u_right, v_bottom]` (already accounting for `flip_u`).
#[derive(Clone, Copy)]
pub struct EmittedSpriteQuad {
    pub corners: [[f32; 3]; 4],
    pub uv0_rect: [f32; 4],
    pub uv1_rect: [f32; 4],
    pub color: [f32; 4],  // linear RGB + alpha
    pub params: [f32; 4], // frame_blend, overbright, addself, is_additive
    pub tex_id: u32,
}

/// Persistent deterministic particle manager supporting smooth 360Hz forward playback,
/// frozen pause, AND instant forward/backward timeline scrubbing with zero particle popping.
pub struct ParticleWorldManager {
    effects: FxHashMap<EffectKey, ActiveEffect>,
    last_time: f64,
    frame_seq: u64,
    quad_scratch: Vec<EmittedSpriteQuad>,
    quad_sorted: Vec<EmittedSpriteQuad>,
    sort_keys: Vec<u64>,
    sort_scratch: Vec<u64>,
}

impl Default for ParticleWorldManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ParticleWorldManager {
    pub fn new() -> Self {
        Self {
            effects: FxHashMap::with_capacity_and_hasher(64, Default::default()),
            last_time: f64::NAN,
            frame_seq: 0,
            quad_scratch: Vec::with_capacity(2048),
            quad_sorted: Vec::with_capacity(2048),
            sort_keys: Vec::with_capacity(2048),
            sort_scratch: Vec::with_capacity(2048),
        }
    }

    pub fn clear(&mut self) {
        self.effects.clear();
        self.last_time = f64::NAN;
    }

    #[inline]
    pub fn has_effect(&self, key: EffectKey) -> bool {
        self.effects.contains_key(&key)
    }

    /// Begin a new viewer frame at `time_secs`. Returns `(dt, is_seek)`.
    /// When `is_seek` is true (backward scrub, large forward jump, or first frame), all cached
    /// effects are cleared so callers can deterministically warm-simulate active bursts/streams!
    pub fn begin_frame(&mut self, time_secs: f64) -> (f32, bool) {
        self.frame_seq = self.frame_seq.wrapping_add(1);
        if !self.last_time.is_finite() {
            self.last_time = time_secs;
            self.effects.clear();
            return (0.0, true);
        }
        let raw_dt = time_secs - self.last_time;
        self.last_time = time_secs;
        if raw_dt < -1e-4 || raw_dt > 0.25 {
            self.effects.clear();
            (0.0, true)
        } else {
            (raw_dt as f32, false)
        }
    }

    /// Ensure a one-shot burst effect (explosion, airblast, crit_text) exists and has simulated
    /// up to `age_secs` from `t = 0`. Deterministic across forward play, pause, and scrubbing!
    #[allow(clippy::too_many_arguments)]
    pub fn update_burst(
        &mut self,
        bank: &ParticleBank,
        key: EffectKey,
        sys_name: &str,
        cp0: ControlPoint0,
        age_secs: f32,
        dt: f32,
        seed: u64,
        scale: f32,
        color_override: Option<[f32; 3]>,
        bsp_tree: Option<&BspTree>,
    ) {
        if age_secs < 0.0 {
            return;
        }
        let frame_seq = self.frame_seq;
        if let Some(eff) = self.effects.get_mut(&key) {
            eff.touched_frame = frame_seq;
            eff.cp0.update_transform(cp0);
            if dt > 0.0 && !eff.is_dead(bank) {
                eff.step(bank, dt, bsp_tree);
            }
            return;
        }
        let Some(def_idx) = bank.find(sys_name) else {
            return;
        };
        let mut eff = ActiveEffect::spawn(bank, def_idx, cp0, seed, scale, color_override);
        eff.touched_frame = frame_seq;
        // Deterministically warm-simulate from t=0 to `age_secs` in 60 Hz substeps!
        let sim_target = age_secs.max(1.0 / 120.0).min(3.0);
        let mut rem = sim_target;
        let step = 1.0 / 60.0;
        while rem > 1e-5 {
            let s = rem.min(step);
            eff.step(bank, s, bsp_tree);
            rem -= s;
            if eff.is_dead(bank) {
                break;
            }
        }
        self.effects.insert(key, eff);
    }

    /// Ensure a two-control-point burst effect (e.g., `bullet_tracers.pcf` flying from CP0 muzzle
    /// to CP1 world/player impact) exists and steps deterministically. The `make_endpoints` closure
    /// runs ONLY ONCE on spawn (zero per-frame raycasts, and the tracer stays locked to its shot ray!).
    #[allow(clippy::too_many_arguments)]
    pub fn update_burst_cp1<F>(
        &mut self,
        bank: &ParticleBank,
        key: EffectKey,
        sys_name: &str,
        age_secs: f32,
        dt: f32,
        seed: u64,
        scale: f32,
        make_endpoints: F,
    ) where
        F: FnOnce() -> Option<(ControlPoint0, [f32; 3])>,
    {
        if age_secs < 0.0 {
            return;
        }
        let frame_seq = self.frame_seq;
        if let Some(eff) = self.effects.get_mut(&key) {
            eff.touched_frame = frame_seq;
            if dt > 0.0 && !eff.is_dead(bank) {
                eff.step(bank, dt, None);
            }
            return;
        }
        let Some(def_idx) = bank.find(sys_name) else {
            return;
        };
        let Some((cp0, cp1_pos)) = make_endpoints() else {
            return;
        };
        let mut eff = ActiveEffect::spawn(bank, def_idx, cp0, seed, scale, None);
        eff.cp1 = ControlPoint0::from_normal(cp1_pos, [1.0, 0.0, 0.0]);
        eff.touched_frame = frame_seq;
        let sim_target = age_secs.max(1.0 / 120.0).min(1.5);
        let mut rem = sim_target;
        let step = 1.0 / 60.0;
        while rem > 1e-5 {
            let s = rem.min(step);
            eff.step(bank, s, None);
            rem -= s;
            if eff.is_dead(bank) {
                break;
            }
        }
        self.effects.insert(key, eff);
    }

    /// Ensure a continuous entity-attached effect (flamethrower, burning player, rocket trail)
    /// exists and advances along `cp0`. On seek/first-frame, warm-simulates `warm_secs` immediately
    /// so paused screenshots and scrubs show full lush flames & smoke trails!
    #[allow(clippy::too_many_arguments)]
    pub fn update_continuous(
        &mut self,
        bank: &ParticleBank,
        key: EffectKey,
        sys_name: &str,
        cp0: ControlPoint0,
        dt: f32,
        seed: u64,
        scale: f32,
        warm_secs: f32,
        color_override: Option<[f32; 3]>,
        bsp_tree: Option<&BspTree>,
    ) {
        let frame_seq = self.frame_seq;
        if let Some(eff) = self.effects.get_mut(&key) {
            eff.touched_frame = frame_seq;
            eff.emitting = true;
            eff.cp0.update_transform(cp0);
            if dt > 0.0 {
                eff.step(bank, dt, bsp_tree);
            }
            return;
        }
        let Some(def_idx) = bank.find(sys_name) else {
            return;
        };
        let mut eff = ActiveEffect::spawn(bank, def_idx, cp0, seed, scale, color_override);
        eff.touched_frame = frame_seq;
        let mut rem = warm_secs.clamp(0.05, 1.2);
        let step = 1.0 / 60.0;
        while rem > 1e-5 {
            let s = rem.min(step);
            eff.step(bank, s, bsp_tree);
            rem -= s;
        }
        self.effects.insert(key, eff);
    }

    /// Ensure a continuous two-control-point effect (e.g. `medicgun_beam_red/blue`,
    /// `medicgun_beam_red/blue_invun`, `medicgun_beam_attrib_overheal_red/blue`) exists and advances
    /// smoothly between live `cp0` (muzzle attachment) and `cp1` (patient `origin + (0,0,50)`).
    /// On first frame / seek / screenshot, warm-simulates `warm_secs` (up to `1.6s`) so freshly
    /// attached beams show `stage1`/`stage2` lock-on bursts and steady beams show full `stage3` curls!
    #[allow(clippy::too_many_arguments)]
    pub fn update_continuous_cp1(
        &mut self,
        bank: &ParticleBank,
        key: EffectKey,
        sys_name: &str,
        cp0: ControlPoint0,
        cp1: ControlPoint0,
        dt: f32,
        seed: u64,
        scale: f32,
        warm_secs: f32,
    ) {
        let frame_seq = self.frame_seq;
        if let Some(eff) = self.effects.get_mut(&key) {
            eff.touched_frame = frame_seq;
            eff.emitting = true;
            eff.cp0.update_transform(cp0);
            eff.cp1.update_transform(cp1);
            if dt > 0.0 {
                eff.step(bank, dt, None);
            }
            return;
        }
        let Some(def_idx) = bank.find(sys_name) else {
            return;
        };
        let mut eff = ActiveEffect::spawn(bank, def_idx, cp0, seed, scale, None);
        eff.cp1 = cp1;
        eff.touched_frame = frame_seq;
        let mut rem = warm_secs.clamp(0.05, 2.2);
        let step = 1.0 / 60.0;
        while rem > 1e-5 {
            let s = rem.min(step);
            eff.step(bank, s, None);
            rem -= s;
        }
        self.effects.insert(key, eff);
    }

    /// Ensure a continuous entity-attached model effect (e.g. `burningplayer_red` / `burningplayer_blue`)
    /// exists and simulates with the player's live world-space StudioMDL hitboxes (`Position on Model
    /// Random` + `Movement Lock to Bone` + floor-projected `burningplayer_glow*`). On seek/first-frame,
    /// warm-simulates smoothly along `vel` so paused screenshots show natural bone-hugging fire,
    /// peeling wisps, rising smoke, and ground glow!
    #[allow(clippy::too_many_arguments)]
    pub fn update_continuous_on_model(
        &mut self,
        bank: &ParticleBank,
        key: EffectKey,
        sys_name: &str,
        cp0: ControlPoint0,
        vel: [f32; 3],
        boxes: &[HitboxWorldPose],
        grounded_floor_z: Option<f32>,
        dt: f32,
        seed: u64,
        scale: f32,
        warm_secs: f32,
        bsp_tree: Option<&BspTree>,
    ) {
        let frame_seq = self.frame_seq;
        if let Some(eff) = self.effects.get_mut(&key) {
            eff.touched_frame = frame_seq;
            eff.emitting = true;
            eff.cp0.update_transform(cp0);
            if let Some(ref mut hb) = eff.hitboxes {
                if hb.boxes.len() == boxes.len() {
                    std::mem::swap(&mut hb.prev_boxes, &mut hb.boxes);
                    hb.boxes.clear();
                    hb.boxes.extend_from_slice(boxes);
                } else {
                    hb.prev_boxes.clear();
                    hb.prev_boxes.extend_from_slice(boxes);
                    hb.boxes.clear();
                    hb.boxes.extend_from_slice(boxes);
                }
                hb.grounded_floor_z = grounded_floor_z;
            } else {
                eff.hitboxes = Some(ModelHitboxSet {
                    boxes: boxes.to_vec(),
                    prev_boxes: boxes.to_vec(),
                    grounded_floor_z,
                });
            }
            if dt > 0.0 {
                eff.step(bank, dt, bsp_tree);
            }
            return;
        }
        let Some(def_idx) = bank.find(sys_name) else {
            return;
        };
        let total = warm_secs.clamp(0.05, 1.2);
        // Clamp warm-sim back-projection so fast blast jumps never spawn far inside walls
        let speed = len3(vel);
        let eff_vel = if speed > 360.0 {
            let s = 360.0 / speed;
            [vel[0] * s, vel[1] * s, vel[2] * s * 0.4]
        } else {
            [vel[0], vel[1], vel[2] * 0.4]
        };
        let back = [
            -eff_vel[0] * total,
            -eff_vel[1] * total,
            -eff_vel[2] * total,
        ];
        let mut start_cp = cp0;
        for k in 0..3 {
            start_cp.pos[k] += back[k];
            start_cp.prev_pos[k] = start_cp.pos[k];
        }
        let mut start_hb = ModelHitboxSet {
            boxes: boxes.to_vec(),
            prev_boxes: Vec::with_capacity(boxes.len()),
            grounded_floor_z,
        };
        start_hb.translate(back);
        start_hb.prev_boxes.extend_from_slice(&start_hb.boxes);

        let mut eff = ActiveEffect::spawn(bank, def_idx, start_cp, seed, scale, None);
        eff.hitboxes = Some(start_hb);
        eff.touched_frame = frame_seq;

        let step = 1.0 / 60.0;
        let steps = ((total / step).ceil() as usize).max(1);
        let s = total / steps as f32;
        let step_d = [eff_vel[0] * s, eff_vel[1] * s, eff_vel[2] * s];
        for _ in 0..steps {
            eff.cp0.prev_pos = eff.cp0.pos;
            for k in 0..3 {
                eff.cp0.pos[k] += step_d[k];
            }
            if let Some(ref mut hb) = eff.hitboxes {
                hb.prev_boxes.clone_from(&hb.boxes);
                hb.translate(step_d);
            }
            eff.step(bank, s, bsp_tree);
        }
        eff.cp0.pos = cp0.pos;
        eff.cp0.prev_pos = cp0.pos;
        if let Some(ref mut hb) = eff.hitboxes {
            hb.prev_boxes.clone_from(&hb.boxes);
        }
        self.effects.insert(key, eff);
    }

    /// Variant of `update_continuous` for fast-moving projectiles (rockets/flares): on first frame
    /// or timeline scrub/pause, warm-simulates `cp0` smoothly along `trail_pts` (oldest -> newest)
    /// so paused screenshots show an authentic long billowing smoke trail instead of bunched puffs!
    #[allow(clippy::too_many_arguments)]
    pub fn update_continuous_along_trail(
        &mut self,
        bank: &ParticleBank,
        key: EffectKey,
        sys_name: &str,
        cp0: ControlPoint0,
        trail_pts: &[[f32; 3]],
        dt: f32,
        seed: u64,
        scale: f32,
        warm_secs: f32,
        color_override: Option<[f32; 3]>,
        bsp_tree: Option<&BspTree>,
    ) {
        let frame_seq = self.frame_seq;
        if let Some(eff) = self.effects.get_mut(&key) {
            eff.touched_frame = frame_seq;
            eff.emitting = true;
            eff.cp0.update_transform(cp0);
            if dt > 0.0 {
                eff.step(bank, dt, bsp_tree);
            }
            return;
        }
        let Some(def_idx) = bank.find(sys_name) else {
            return;
        };
        let n_pts = trail_pts.len();
        let mut start_cp = cp0;
        if n_pts >= 2 {
            start_cp.pos = trail_pts[0];
            start_cp.prev_pos = trail_pts[0];
        }
        let mut eff = ActiveEffect::spawn(bank, def_idx, start_cp, seed, scale, color_override);
        eff.touched_frame = frame_seq;
        let total = warm_secs.clamp(0.05, 1.2);
        let step = 1.0 / 60.0;
        let steps = ((total / step).ceil() as usize).max(1);
        let s = total / steps as f32;
        for i in 0..steps {
            if n_pts >= 2 {
                let u = ((i + 1) as f32 / steps as f32).clamp(0.0, 1.0);
                let fidx = u * (n_pts - 1) as f32;
                let lo = (fidx.floor() as usize).min(n_pts - 1);
                let hi = (lo + 1).min(n_pts - 1);
                let t = fidx - lo as f32;
                eff.cp0.prev_pos = eff.cp0.pos;
                eff.cp0.pos = [
                    trail_pts[lo][0] + (trail_pts[hi][0] - trail_pts[lo][0]) * t,
                    trail_pts[lo][1] + (trail_pts[hi][1] - trail_pts[lo][1]) * t,
                    trail_pts[lo][2] + (trail_pts[hi][2] - trail_pts[lo][2]) * t,
                ];
            }
            eff.step(bank, s, bsp_tree);
        }
        eff.cp0.pos = cp0.pos;
        eff.cp0.prev_pos = cp0.pos;
        self.effects.insert(key, eff);
    }

    /// Drive an authentic post-Jungle Inferno `CTFFlameManager` (`new_flame` / `new_flame_crit_red`
    /// / `new_flame_crit_blue`) with 30-point `CTFPointManager` physics, BSP wall-sliding curls,
    /// blue-nozzle-to-orange-fire distance gradient, and historical-trajectory warm simulation!
    /// Returns the centroid of active flame points for accurate dynamic light placement.
    #[allow(clippy::too_many_arguments)]
    pub fn update_jungle_inferno_flamethrower(
        &mut self,
        bank: &ParticleBank,
        key: EffectKey,
        sys_name: &str,
        cp0: ControlPoint0,
        attacker_vel: [f32; 3],
        history: &[FlameHistorySample],
        dt: f32,
        seed: u64,
        bsp_tree: Option<&BspTree>,
    ) -> Option<[f32; 3]> {
        let frame_seq = self.frame_seq;
        if let Some(eff) = self.effects.get_mut(&key) {
            eff.touched_frame = frame_seq;
            eff.emitting = true;
            eff.cp0.update_transform(cp0);
            eff.attacker_vel = attacker_vel;
            if dt > 0.0 {
                eff.step(bank, dt, bsp_tree);
            }
            return eff.flame_sim.as_deref().and_then(|s| s.centroid());
        }

        let def_idx = bank.find(sys_name).or_else(|| bank.find("new_flame"))?;
        let mut eff = ActiveEffect::spawn(bank, def_idx, cp0, seed, 1.0, None);
        eff.flame_sim = Some(Box::new(FlameManagerSim::new(seed)));
        eff.attacker_vel = attacker_vel;
        eff.touched_frame = frame_seq;

        // Warm-simulate over the last `0.67s` (within the 0.68s history lookback; non-multiple of
        // the 0.05s Phlogistinator 20 Hz period so near-muzzle rings & electric sparks are populated!)
        let total = 0.67f32;
        let step = 1.0 / 90.0;
        let steps = ((total / step).ceil() as usize).max(1);
        let s = total / steps as f32;

        if history.len() >= 2 {
            // Find earliest firing sample in `history` so we don't pre-emit before the Pyro pressed M1!
            let first_fire_t = history
                .iter()
                .find(|h| h.is_firing)
                .map(|h| h.time_offset)
                .unwrap_or(0.0);
            let mut initialized_cp = false;
            for i in 0..steps {
                let t = -total + (i as f32 + 0.5) * s;
                if t < first_fire_t - s {
                    continue;
                }
                // Interpolate history sample at `t`
                let hi = history
                    .partition_point(|h| h.time_offset < t)
                    .min(history.len() - 1);
                let lo = hi.saturating_sub(1);
                let a = history[lo];
                let b = history[hi];
                let span = (b.time_offset - a.time_offset).max(1e-5);
                let u = ((t - a.time_offset) / span).clamp(0.0, 1.0);
                let mpos = [
                    a.muzzle_pos[0] + (b.muzzle_pos[0] - a.muzzle_pos[0]) * u,
                    a.muzzle_pos[1] + (b.muzzle_pos[1] - a.muzzle_pos[1]) * u,
                    a.muzzle_pos[2] + (b.muzzle_pos[2] - a.muzzle_pos[2]) * u,
                ];
                let pitch = a.pitch + (b.pitch - a.pitch) * u;
                let mut dyaw = b.yaw - a.yaw;
                while dyaw > 180.0 {
                    dyaw -= 360.0;
                }
                while dyaw < -180.0 {
                    dyaw += 360.0;
                }
                let yaw = a.yaw + dyaw * u;
                let vel = [
                    a.attacker_vel[0] + (b.attacker_vel[0] - a.attacker_vel[0]) * u,
                    a.attacker_vel[1] + (b.attacker_vel[1] - a.attacker_vel[1]) * u,
                    a.attacker_vel[2] + (b.attacker_vel[2] - a.attacker_vel[2]) * u,
                ];
                let firing = if u < 0.5 { a.is_firing } else { b.is_firing };
                let step_cp = ControlPoint0::from_angles(mpos, pitch, yaw);
                if !initialized_cp {
                    eff.cp0 = step_cp;
                    initialized_cp = true;
                } else {
                    eff.cp0.update_transform(step_cp);
                }
                eff.attacker_vel = vel;
                eff.emitting = firing;
                eff.step(bank, s, bsp_tree);
            }
            // Ensure first-tick ignitions (where only the current frame is firing) still emit a live flame!
            if !eff.flame_sim.as_deref().is_some_and(|f| f.any_spawned) {
                eff.cp0 = cp0;
                eff.attacker_vel = attacker_vel;
                eff.emitting = true;
                eff.step(bank, s, bsp_tree);
            }
        } else {
            for _ in 0..steps {
                eff.emitting = true;
                eff.step(bank, s, bsp_tree);
            }
        }

        eff.cp0 = cp0;
        eff.attacker_vel = attacker_vel;
        eff.emitting = true;
        let centroid = eff.flame_sim.as_deref().and_then(|s| s.centroid());
        self.effects.insert(key, eff);
        centroid
    }

    /// Update continuous effects that stopped emitting this frame (so existing flames/smoke fade out
    /// naturally instead of vanishing abruptly!), and prune finished systems.
    pub fn finish_step(&mut self, bank: &ParticleBank, dt: f32, bsp_tree: Option<&BspTree>) {
        let cur_frame = self.frame_seq;
        self.effects.retain(|_, eff| {
            if eff.touched_frame != cur_frame {
                if eff.emitting {
                    eff.emitting = false;
                    // Freeze hitbox delta on the first untouched fade-out frame (zero residual bone motion).
                    if let Some(ref mut hb) = eff.hitboxes {
                        hb.prev_boxes.clone_from(&hb.boxes);
                    }
                }
                if dt > 0.0 {
                    eff.step(bank, dt, bsp_tree);
                }
                !eff.is_dead(bank)
            } else {
                true
            }
        });
    }

    /// Internal helper: collect visible `SpriteCard` quads into `quad_scratch` (with 4-plane
    /// conservative frustum culling, cached `sin_cos`, and single-card fast path) and sort compact
    /// 8-byte `( !dist_sq_bits << 32 | idx )` keys strictly back-to-front via O(N) 3-pass LSD radix sort!
    fn gather_and_sort_keys(
        &mut self,
        bank: &ParticleBank,
        cam_pos: [f32; 3],
        cam_fwd: Option<[f32; 3]>,
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        frustum_tan: Option<(f32, f32)>,
    ) {
        self.quad_scratch.clear();
        self.sort_keys.clear();
        let srgb_lut = srgb_lut_22();
        let frustum = cam_fwd.zip(frustum_tan).map(|(fwd, (tx, ty))| {
            let tx = tx * 1.08;
            let ty = ty * 1.08;
            let sx = 1.65 * (1.0 + tx * tx).sqrt();
            let sy = 1.65 * (1.0 + ty * ty).sqrt();
            (fwd, tx, ty, sx, sy)
        });
        let view_fwd = cam_fwd.unwrap_or_else(|| cross3(cam_up, cam_right));

        for eff in self.effects.values_mut() {
            let cp0_fwd = eff.cp0.fwd;
            for sub in &mut eff.subs {
                if sub.particles.is_empty() {
                    continue;
                }
                let def = &bank.systems[sub.def_idx];
                let mat = &bank.materials[def.mat_idx];
                if mat.tex_id == 0 {
                    continue;
                }
                let prev_dt = sub.prev_dt.max(1e-6);
                let is_additive_f = if mat.additive { 1.0 } else { 0.0 };
                let is_single_card = mat.sheet.is_single_card();
                let needs_dist = mat.min_size > 0.0
                    || mat.max_size > 0.0
                    || mat.end_fade_size > mat.start_fade_size;

                let mut sub_yaw_rad = 0.0f32;
                for op in &def.ops {
                    if let OpDef::RemapDotProductToScalar {
                        in_min,
                        in_max,
                        out_field: 12,
                        out_min,
                        out_max,
                    } = *op
                    {
                        let d = dot3(cp0_fwd, view_fwd);
                        let span = (in_max - in_min).max(1e-5);
                        let u = ((d - in_min) / span).clamp(0.0, 1.0);
                        sub_yaw_rad = out_min + (out_max - out_min) * u;
                    }
                }
                let screen_bx = if sub_yaw_rad.abs() > 1e-4 {
                    let (sy, cy) = sub_yaw_rad.sin_cos();
                    [
                        cam_right[0] * cy - view_fwd[0] * sy,
                        cam_right[1] * cy - view_fwd[1] * sy,
                        cam_right[2] * cy - view_fwd[2] * sy,
                    ]
                } else {
                    cam_right
                };

                for rend in &def.renderers {
                    match *rend {
                        RenderDef::AnimatedSprites {
                            anim_rate,
                            use_fps,
                            fit_lifetime,
                            orientation_type,
                        } => {
                            let orient = if mat.orientation != 0 {
                                mat.orientation
                            } else {
                                orientation_type
                            };
                            for p in &mut sub.particles {
                                let eff_alpha = p.alpha * p.alpha2;
                                if eff_alpha <= 0.004 || p.radius <= 0.05 {
                                    continue;
                                }
                                let dx = p.pos[0] - cam_pos[0];
                                let dy = p.pos[1] - cam_pos[1];
                                let dz = p.pos[2] - cam_pos[2];
                                let dist_sq = dx * dx + dy * dy + dz * dz;
                                if !dist_sq.is_finite() {
                                    continue;
                                }
                                let mut fwd_dot = 0.0f32;
                                if let Some(fwd) = cam_fwd {
                                    fwd_dot = dx * fwd[0] + dy * fwd[1] + dz * fwd[2];
                                    if mat.min_size == 0.0 && fwd_dot < -p.radius * 1.42 {
                                        continue;
                                    }
                                }

                                let mut rad = p.radius;
                                let mut size_fade = 1.0f32;
                                if needs_dist {
                                    let dist = dist_sq.sqrt().max(1.0);
                                    if mat.min_size > 0.0 {
                                        rad = rad.max(mat.min_size * dist);
                                    }
                                    if mat.end_fade_size > mat.start_fade_size
                                        && rad > mat.start_fade_size * dist
                                    {
                                        let denom = ((mat.end_fade_size - mat.start_fade_size)
                                            * dist)
                                            .max(1e-4);
                                        size_fade =
                                            (1.0 - (rad - mat.start_fade_size * dist) / denom)
                                                .clamp(0.0, 1.0);
                                        if size_fade <= 0.004 {
                                            continue;
                                        }
                                    }
                                    if mat.max_size > 0.0 {
                                        rad = rad.min(mat.max_size * dist);
                                    }
                                    if orient == 2 {
                                        rad = p.radius;
                                    }
                                    if cam_fwd.is_some() && mat.min_size > 0.0 && fwd_dot < -rad * 1.42
                                    {
                                        continue;
                                    }
                                }

                                // 4-plane conservative frustum cull (left/right/top/bottom)
                                if let Some((_, tx, ty, sx, sy)) = frustum {
                                    let zpos = fwd_dot.max(0.0);
                                    let r_dot = dx * cam_right[0] + dy * cam_right[1] + dz * cam_right[2];
                                    if r_dot.abs() > zpos * tx + rad * sx {
                                        continue;
                                    }
                                    let u_dot = dx * cam_up[0] + dy * cam_up[1] + dz * cam_up[2];
                                    if u_dot.abs() > zpos * ty + rad * sy {
                                        continue;
                                    }
                                }

                                let (r0, r1, frame_blend) = if is_single_card {
                                    ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.0)
                                } else if let Some(seq) = mat.sheet.get_seq(p.seq as usize) {
                                    let phase = if fit_lifetime {
                                        (p.age * p.inv_lifetime).clamp(0.0, 0.9999)
                                    } else if use_fps {
                                        (p.age * anim_rate) / seq.total_time.max(1.0)
                                    } else {
                                        p.age * anim_rate
                                    };
                                    let (a, b, raw_blend) = VtfSheet::sample_seq(seq, phase);
                                    (a, b, if mat.blend_frames { raw_blend } else { 0.0 })
                                } else {
                                    ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.0)
                                };

                                let (bx, by) = match orient {
                                    2 => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                                    1 => {
                                        let up = [0.0, 0.0, 1.0];
                                        let mut rt = cross3(up, [dx, dy, dz]);
                                        let rl = len3(rt).max(1e-5);
                                        let inv_rl = 1.0 / rl;
                                        rt = [rt[0] * inv_rl, rt[1] * inv_rl, rt[2] * inv_rl];
                                        (rt, up)
                                    }
                                    _ => (screen_bx, cam_up),
                                };
                                let (rx, uy) = if p.rotation_rad == 0.0 {
                                    (
                                        [bx[0] * rad, bx[1] * rad, bx[2] * rad],
                                        [by[0] * rad, by[1] * rad, by[2] * rad],
                                    )
                                } else {
                                    if p.rotation_rad != p.cached_rot_rad {
                                        let (s, c) = p.rotation_rad.sin_cos();
                                        p.cached_rot_rad = p.rotation_rad;
                                        p.cached_sin_rot = s;
                                        p.cached_cos_rot = c;
                                    }
                                    let sr = p.cached_sin_rot;
                                    let cr = p.cached_cos_rot;
                                    (
                                        [
                                            (bx[0] * cr - by[0] * sr) * rad,
                                            (bx[1] * cr - by[1] * sr) * rad,
                                            (bx[2] * cr - by[2] * sr) * rad,
                                        ],
                                        [
                                            (bx[0] * sr + by[0] * cr) * rad,
                                            (bx[1] * sr + by[1] * cr) * rad,
                                            (bx[2] * sr + by[2] * cr) * rad,
                                        ],
                                    )
                                };

                                let corners = [
                                    [p.pos[0] - rx[0] - uy[0], p.pos[1] - rx[1] - uy[1], p.pos[2] - rx[2] - uy[2]],
                                    [p.pos[0] + rx[0] - uy[0], p.pos[1] + rx[1] - uy[1], p.pos[2] + rx[2] - uy[2]],
                                    [p.pos[0] + rx[0] + uy[0], p.pos[1] + rx[1] + uy[1], p.pos[2] + rx[2] + uy[2]],
                                    [p.pos[0] - rx[0] + uy[0], p.pos[1] - rx[1] + uy[1], p.pos[2] - rx[2] + uy[2]],
                                ];
                                let (uv0_rect, uv1_rect) = if p.flip_u {
                                    ([r0[2], r0[1], r0[0], r0[3]], [r1[2], r1[1], r1[0], r1[3]])
                                } else {
                                    (r0, r1)
                                };

                                let col = if mat.is_unlit_generic {
                                    [
                                        p.color[0].clamp(0.0, 1.0),
                                        p.color[1].clamp(0.0, 1.0),
                                        p.color[2].clamp(0.0, 1.0),
                                        (eff_alpha * size_fade).clamp(0.0, 1.0),
                                    ]
                                } else {
                                    [
                                        srgb_to_linear_lut(srgb_lut, p.color[0]),
                                        srgb_to_linear_lut(srgb_lut, p.color[1]),
                                        srgb_to_linear_lut(srgb_lut, p.color[2]),
                                        (eff_alpha * size_fade).clamp(0.0, 1.0),
                                    ]
                                };

                                let q_idx = self.quad_scratch.len() as u32;
                                self.quad_scratch.push(EmittedSpriteQuad {
                                    corners,
                                    uv0_rect,
                                    uv1_rect,
                                    color: col,
                                    params: [
                                        frame_blend,
                                        mat.overbright,
                                        mat.addself,
                                        is_additive_f,
                                    ],
                                    tex_id: mat.tex_id,
                                });
                                self.sort_keys
                                    .push(((!dist_sq.to_bits() as u64) << 32) | (q_idx as u64));
                            }
                        }
                        RenderDef::SpriteTrail {
                            min_length,
                            max_length,
                            length_fade_in,
                        } => {
                            let inv_prev_dt = 1.0 / prev_dt;
                            for p in &sub.particles {
                                let eff_alpha = p.alpha * p.alpha2;
                                if eff_alpha <= 0.004 || p.radius <= 0.05 {
                                    continue;
                                }
                                let tx = p.prev_pos[0] - p.pos[0];
                                let ty = p.prev_pos[1] - p.pos[1];
                                let tz = p.prev_pos[2] - p.pos[2];
                                let step_len = (tx * tx + ty * ty + tz * tz).sqrt();
                                if step_len < 1e-4 {
                                    continue;
                                }
                                let fade_in = if length_fade_in > 1e-4 {
                                    (p.age / length_fade_in).clamp(0.0, 1.0)
                                } else {
                                    1.0
                                };
                                let speed = step_len * inv_prev_dt;
                                let trail_len = (fade_in * speed * p.trail_length)
                                    .clamp(min_length, max_length);
                                if trail_len < 0.25 {
                                    continue;
                                }
                                let inv_s = 1.0 / step_len;
                                let dir = [tx * inv_s, ty * inv_s, tz * inv_s];
                                let head = p.pos;
                                let tail = [
                                    head[0] + dir[0] * trail_len,
                                    head[1] + dir[1] * trail_len,
                                    head[2] + dir[2] * trail_len,
                                ];
                                let hw = (p.radius * 0.5).min(trail_len * 0.5).max(0.5);
                                let hx = head[0] - cam_pos[0];
                                let hy = head[1] - cam_pos[1];
                                let hz = head[2] - cam_pos[2];
                                let t_dx = tail[0] - cam_pos[0];
                                let t_dy = tail[1] - cam_pos[1];
                                let t_dz = tail[2] - cam_pos[2];
                                if let Some(fwd) = cam_fwd {
                                    let hd = hx * fwd[0] + hy * fwd[1] + hz * fwd[2];
                                    let td = t_dx * fwd[0] + t_dy * fwd[1] + t_dz * fwd[2];
                                    if hd < -hw && td < -hw {
                                        continue;
                                    }
                                    if let Some((_, tan_x, tan_y, sec_x, sec_y)) = frustum {
                                        let hr = hx * cam_right[0] + hy * cam_right[1] + hz * cam_right[2];
                                        let tr = t_dx * cam_right[0] + t_dy * cam_right[1] + t_dz * cam_right[2];
                                        let h_lim = hd.max(0.0) * tan_x + hw * sec_x;
                                        let t_lim = td.max(0.0) * tan_x + hw * sec_x;
                                        if (hr > h_lim && tr > t_lim) || (hr < -h_lim && tr < -t_lim) {
                                            continue;
                                        }
                                        let hu = hx * cam_up[0] + hy * cam_up[1] + hz * cam_up[2];
                                        let tu = t_dx * cam_up[0] + t_dy * cam_up[1] + t_dz * cam_up[2];
                                        let hu_lim = hd.max(0.0) * tan_y + hw * sec_y;
                                        let tu_lim = td.max(0.0) * tan_y + hw * sec_y;
                                        if (hu > hu_lim && tu > tu_lim) || (hu < -hu_lim && tu < -tu_lim) {
                                            continue;
                                        }
                                    }
                                }

                                let mx = (hx + t_dx) * 0.5;
                                let my = (hy + t_dy) * 0.5;
                                let mz = (hz + t_dz) * 0.5;
                                let dist_sq = mx * mx + my * my + mz * mz;
                                if !dist_sq.is_finite() {
                                    continue;
                                }
                                let mut side = cross3([hx, hy, hz], dir);
                                let sl = len3(side);
                                if sl < 1e-4 {
                                    side = cam_right;
                                } else {
                                    let inv_sl = 1.0 / sl;
                                    side = [side[0] * inv_sl, side[1] * inv_sl, side[2] * inv_sl];
                                }
                                let corners = [
                                    [head[0] - side[0] * hw, head[1] - side[1] * hw, head[2] - side[2] * hw],
                                    [head[0] + side[0] * hw, head[1] + side[1] * hw, head[2] + side[2] * hw],
                                    [tail[0] + side[0] * hw, tail[1] + side[1] * hw, tail[2] + side[2] * hw],
                                    [tail[0] - side[0] * hw, tail[1] - side[1] * hw, tail[2] - side[2] * hw],
                                ];
                                let r0 = if is_single_card {
                                    [0.0, 0.0, 1.0, 1.0]
                                } else {
                                    mat.sheet.sample(p.seq as usize, 0.0).0
                                };
                                let col = if mat.is_unlit_generic {
                                    [
                                        p.color[0].clamp(0.0, 1.0),
                                        p.color[1].clamp(0.0, 1.0),
                                        p.color[2].clamp(0.0, 1.0),
                                        eff_alpha.clamp(0.0, 1.0),
                                    ]
                                } else {
                                    [
                                        srgb_to_linear_lut(srgb_lut, p.color[0]),
                                        srgb_to_linear_lut(srgb_lut, p.color[1]),
                                        srgb_to_linear_lut(srgb_lut, p.color[2]),
                                        eff_alpha.clamp(0.0, 1.0),
                                    ]
                                };
                                let q_idx = self.quad_scratch.len() as u32;
                                self.quad_scratch.push(EmittedSpriteQuad {
                                    corners,
                                    uv0_rect: r0,
                                    uv1_rect: r0,
                                    color: col,
                                    params: [
                                        0.0,
                                        mat.overbright,
                                        mat.addself,
                                        is_additive_f,
                                    ],
                                    tex_id: mat.tex_id,
                                });
                                self.sort_keys
                                    .push(((!dist_sq.to_bits() as u64) << 32) | (q_idx as u64));
                            }
                        }
                    }
                }
            }
        }

        // Strict back-to-front painter's sort: since lower 32 bits `q_idx` are strictly unique,
        // `sort_unstable` produces the EXACT same total order as stable LSD radix sort while
        // avoiding 4 KiB histogram init for small/medium counts (`n < 512`)!
        let n = self.sort_keys.len();
        if n < 512 {
            self.sort_keys.sort_unstable();
        } else {
            radix_sort_upper32_u64(&mut self.sort_keys, &mut self.sort_scratch);
        }
    }

    /// Visit all visible active particle quads in strict back-to-front order (zero quad copy!).
    #[inline]
    pub fn for_each_sorted_quad<F: FnMut(&EmittedSpriteQuad)>(
        &mut self,
        bank: &ParticleBank,
        cam_pos: [f32; 3],
        cam_fwd: Option<[f32; 3]>,
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        f: F,
    ) -> usize {
        self.for_each_sorted_quad_frustum(bank, cam_pos, cam_fwd, cam_right, cam_up, None, f)
    }

    /// Same as `for_each_sorted_quad`, with optional `(tan_half_fov_x, tan_half_fov_y)` for
    /// conservative 4-plane frustum culling before sheet lookup, quad build, and sorting.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn for_each_sorted_quad_frustum<F: FnMut(&EmittedSpriteQuad)>(
        &mut self,
        bank: &ParticleBank,
        cam_pos: [f32; 3],
        cam_fwd: Option<[f32; 3]>,
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        frustum_tan: Option<(f32, f32)>,
        mut f: F,
    ) -> usize {
        self.gather_and_sort_keys(bank, cam_pos, cam_fwd, cam_right, cam_up, frustum_tan);
        for &key in &self.sort_keys {
            let idx = (key & 0xFFFF_FFFF) as usize;
            f(&self.quad_scratch[idx]);
        }
        self.sort_keys.len()
    }

    /// Gather, frustum-cull, back-to-front sort, and bulk-emit directly into `out` with a single
    /// upfront `reserve(n * 6)` and zero per-quad capacity checks!
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn emit_sorted_quads_frustum_into<V, F: FnMut(&EmittedSpriteQuad, *mut V)>(
        &mut self,
        bank: &ParticleBank,
        cam_pos: [f32; 3],
        cam_fwd: Option<[f32; 3]>,
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        frustum_tan: Option<(f32, f32)>,
        out: &mut Vec<V>,
        mut write_six: F,
    ) -> usize {
        self.gather_and_sort_keys(bank, cam_pos, cam_fwd, cam_right, cam_up, frustum_tan);
        let n = self.sort_keys.len();
        if n == 0 {
            return 0;
        }
        out.reserve(n * 6);
        let base_len = out.len();
        let quads = self.quad_scratch.as_slice();
        // SAFETY: `out.reserve(n * 6)` guarantees `n * 6` writable slots starting at `base_len`,
        // and `idx` was pushed as `self.quad_scratch.len() as u32` in `gather_and_sort_keys`.
        unsafe {
            let mut dst = out.as_mut_ptr().add(base_len);
            for &key in &self.sort_keys {
                let idx = (key & 0xFFFF_FFFF) as usize;
                write_six(quads.get_unchecked(idx), dst);
                dst = dst.add(6);
            }
            out.set_len(base_len + n * 6);
        }
        n
    }

    /// Number of visible quads from the most recent sort pass.
    #[inline]
    pub fn last_sorted_count(&self) -> usize {
        self.sort_keys.len()
    }

    /// Collect all active particles as camera-aligned / velocity-stretched `SpriteCard` quads,
    /// sorted strictly back-to-front by squared camera distance!
    pub fn collect_sorted_quads(
        &mut self,
        bank: &ParticleBank,
        cam_pos: [f32; 3],
        cam_right: [f32; 3],
        cam_up: [f32; 3],
    ) -> &[EmittedSpriteQuad] {
        self.gather_and_sort_keys(bank, cam_pos, None, cam_right, cam_up, None);
        self.quad_sorted.clear();
        self.quad_sorted.reserve(self.sort_keys.len());
        for &key in &self.sort_keys {
            let idx = (key & 0xFFFF_FFFF) as usize;
            self.quad_sorted.push(self.quad_scratch[idx]);
        }
        &self.quad_sorted
    }
}

/// 4-pass 8-bit L1-resident stable LSD radix sort (4 KiB total histograms, down from 20 KiB!)
/// on the upper 32 bits of `u64` keys, automatically skipping any constant byte pass.
fn radix_sort_upper32_u64(keys: &mut Vec<u64>, scratch: &mut Vec<u64>) {
    let n = keys.len();
    let mut h0 = [0u32; 256];
    let mut h1 = [0u32; 256];
    let mut h2 = [0u32; 256];
    let mut h3 = [0u32; 256];
    for &k in keys.iter() {
        let u = (k >> 32) as usize;
        h0[u & 0xFF] += 1;
        h1[(u >> 8) & 0xFF] += 1;
        h2[(u >> 16) & 0xFF] += 1;
        h3[u >> 24] += 1;
    }
    let prefix = |h: &mut [u32; 256]| -> bool {
        let mut sum = 0u32;
        let mut all_same = false;
        for c in h.iter_mut() {
            let v = *c;
            if v as usize == n {
                all_same = true;
            }
            *c = sum;
            sum += v;
        }
        all_same
    };
    let skip0 = prefix(&mut h0);
    let skip1 = prefix(&mut h1);
    let skip2 = prefix(&mut h2);
    let skip3 = prefix(&mut h3);

    scratch.resize(n, 0);
    let mut src_is_keys = true;

    let mut run_pass = |h: &mut [u32; 256], shift: u32, skip: bool, src_in_keys: &mut bool| {
        if skip {
            return;
        }
        if *src_in_keys {
            for &k in keys.iter() {
                let b = ((k >> shift) as usize) & 0xFF;
                let dst = h[b] as usize;
                h[b] = (dst + 1) as u32;
                scratch[dst] = k;
            }
        } else {
            for &k in scratch.iter() {
                let b = ((k >> shift) as usize) & 0xFF;
                let dst = h[b] as usize;
                h[b] = (dst + 1) as u32;
                keys[dst] = k;
            }
        }
        *src_in_keys = !*src_in_keys;
    };

    run_pass(&mut h0, 32, skip0, &mut src_is_keys);
    run_pass(&mut h1, 40, skip1, &mut src_is_keys);
    run_pass(&mut h2, 48, skip2, &mut src_is_keys);
    run_pass(&mut h3, 56, skip3, &mut src_is_keys);
    if !src_is_keys {
        std::mem::swap(keys, scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_vmt_extracts_spritecard_addself_and_srgb_overbright() {
        let vmt = r#"
            "Spritecard"
            {
                "srgb?$overbrightfactor" "5"
                "$basetexture" "particle\flameThrowerFire\flamethrowerfire102"
                $translucent 1
                "$addself" "0.5"
                $startfadesize ".3"
                $endfadesize ".5"
                $maxsize ".4"
                <dx90
                {
                    $maxsize ".15"
                }
            }
        "#;
        let p = parse_particle_vmt(vmt);
        assert_eq!(
            p.basetexture.as_deref(),
            Some("materials/particle/flamethrowerfire/flamethrowerfire102.vtf")
        );
        assert!(!p.additive);
        assert!((p.overbright - 5.0).abs() < 1e-4);
        assert!((p.addself - 0.5).abs() < 1e-4);
        assert!((p.max_size - 0.4).abs() < 1e-4, "must ignore <dx90 block");
    }

    #[test]
    fn source_bias_endpoints_and_midpoint() {
        assert!((source_bias(0.0, 0.33) - 0.0).abs() < 1e-5);
        assert!((source_bias(1.0, 0.33) - 1.0).abs() < 1e-5);
        assert!((source_bias(0.5, 0.33) - 0.33).abs() < 1e-4);
        assert!((source_bias(0.5, 0.8) - 0.8).abs() < 1e-4);
    }

    #[test]
    fn parse_vmt_distinguishes_unlitgeneric_from_spritecard() {
        let unlit = r#"
            "UnlitGeneric"
            {
                "$basetexture" "Effects/softglow"
                "$additive" 1
                "$vertexcolor" 1
                "$vertexalpha" 1
            }
        "#;
        let p = parse_particle_vmt(unlit);
        assert!(p.is_unlit_generic);
        assert!(p.additive);
        assert_eq!(
            p.basetexture.as_deref(),
            Some("materials/effects/softglow.vtf")
        );

        let sc = r#"
            "SpriteCard"
            {
                "$basetexture" "effects/smokelit2/smoke2lit"
                "$translucent" 1
            }
        "#;
        let p2 = parse_particle_vmt(sc);
        assert!(!p2.is_unlit_generic);
        assert!(!p2.additive);
    }

    #[test]
    fn continuous_emitter_short_duration_burst_emits_full_count() {
        // Mirrors `Explosion_Flashup` (`emission_rate = 3000.0`, `emission_duration = 0.01`, `max = 45`)
        let def = ParticleSystemDef {
            name: "test_flashup".into(),
            mat_idx: 0,
            max_particles: 45,
            default_radius: 5.0,
            default_color: [1.0, 0.5, 0.0],
            default_alpha: 1.0,
            sort_particles: false,
            emitters: vec![EmitterDef::Continuous {
                rate: 3000.0,
                start_time: 0.0,
                duration: 0.01,
            }],
            inits: vec![InitDef::LifetimeRandom {
                min: 0.15,
                max: 0.2,
                exp: 1.0,
            }],
            ops: Vec::new(),
            renderers: vec![RenderDef::AnimatedSprites {
                anim_rate: 1.0,
                use_fps: false,
                fit_lifetime: false,
                orientation_type: 0,
            }],
            has_collision: false,
            collision_bounce: 0.0,
            children: Vec::new(),
        };
        let mat = ParticleMaterial::default();
        let cp0 = ControlPoint0::from_normal([0.0; 3], [0.0, 0.0, 1.0]);
        let mut sub = SubSystemInstance::new(0, None, 0.0, 12345, 45);
        sub.step(&def, &mat, &cp0, &cp0, None, None, None, true, 1.0 / 60.0, 1.0, None, None);
        assert_eq!(sub.particles.len(), 30);
    }

    #[test]
    fn jungle_inferno_flame_manager_reaches_exact_drag_range_and_rises() {
        let mut sim = FlameManagerSim::new(42);
        let cp0 = ControlPoint0::from_normal([0.0, 0.0, 50.0], [1.0, 0.0, 0.0]);
        // Simulate 0.65s at 90Hz -> steady-state stream of 30 points
        let dt = 1.0 / 90.0;
        for _ in 0..60 {
            sim.step(dt, true, &cp0, [0.0; 3], None);
        }
        let max_x = sim
            .points
            .iter()
            .filter(|p| p.active)
            .map(|p| p.pos[0])
            .fold(0.0f32, f32::max);
        let max_z = sim
            .points
            .iter()
            .filter(|p| p.active)
            .map(|p| p.pos[2])
            .fold(0.0f32, f32::max);
        // Theoretical Jungle Inferno range = 2450 / 8.5 * (1 - exp(-8.5 * 0.6)) ~= 286 HU
        assert!(
            (240.0..=330.0).contains(&max_x),
            "expected Jungle Inferno ~286 HU range, got {max_x}"
        );
        // Upward buoyancy `flame_up_speed = 50 HU/s` over ~0.6s -> ~30 HU rise above z=50
        assert!(max_z > 65.0, "expected upward flame curl, got max_z={max_z}");
    }

    #[test]
    fn vanilla_muzzle_scattergun_builds_tapered_forward_cone() {
        let mut systems = Vec::new();
        let mut by_name = FxHashMap::default();
        let mut resolve_vmt = |_vmt: &str| 0usize;
        ensure_vanilla_muzzle_flashes(&mut systems, &mut by_name, &mut resolve_vmt);

        let root_idx = *by_name.get("muzzle_scattergun").expect("muzzle_scattergun missing");
        let flash_idx = *by_name
            .get("muzzle_scattergun_flash")
            .expect("muzzle_scattergun_flash missing");
        assert!(!systems[root_idx].children.is_empty());

        let mat = ParticleMaterial::default();
        let cp0 = ControlPoint0::from_matrix3x4([
            [1.0, 0.0, 0.0, 100.0],
            [0.0, 1.0, 0.0, 200.0],
            [0.0, 0.0, 1.0, 300.0],
        ]);
        let mut sub = SubSystemInstance::new(flash_idx, None, 0.0, 777, 128);
        // Step 0.045s in 3x 1/60s substeps so the cone spans ~2..22 HU along +X
        for _ in 0..3 {
            sub.step(
                &systems[flash_idx],
                &mat,
                &cp0,
                &cp0,
                None,
                None,
                None,
                true,
                0.015,
                1.0,
                None,
                None,
            );
        }
        // 512 particles/sec * 0.045s = 23.04 -> 23 particles
        assert!(sub.particles.len() >= 20, "got {} particles", sub.particles.len());
        let min_x = sub.particles.iter().map(|p| p.pos[0]).fold(f32::MAX, f32::min);
        let max_x = sub.particles.iter().map(|p| p.pos[0]).fold(f32::MIN, f32::max);
        assert!(
            min_x >= 101.5 && max_x >= 118.0 && max_x <= 125.0,
            "expected tapered +X cone 102..124, got {min_x:.2}..{max_x:.2}"
        );
        // Taper check: particles near barrel base (smaller x) should have larger init_radius than tip
        let base_r = sub
            .particles
            .iter()
            .min_by(|a, b| a.pos[0].total_cmp(&b.pos[0]))
            .unwrap()
            .init_radius;
        let tip_r = sub
            .particles
            .iter()
            .max_by(|a, b| a.pos[0].total_cmp(&b.pos[0]))
            .unwrap()
            .init_radius;
        assert!(
            base_r > tip_r * 2.0,
            "expected tapered flash cone (base_r={base_r:.2} > tip_r={tip_r:.2})"
        );
    }

    #[test]
    fn bullet_tracer_flies_at_exact_speed_and_spawns_cp1_impact_sparks() {
        let mut systems = Vec::new();
        let mut by_name = FxHashMap::default();
        let mut resolve_vmt = |_vmt: &str| 0usize;
        ensure_vanilla_bullet_tracers(&mut systems, &mut by_name, &mut resolve_vmt);

        let tr_idx = *by_name.get("bullet_tracer01_red").expect("bullet_tracer01_red missing");
        let imp_idx = *by_name
            .get("bullet_scattergun_impact01")
            .expect("bullet_scattergun_impact01 missing");

        let mat = ParticleMaterial::default();
        let cp0 = ControlPoint0::from_normal([100.0, 0.0, 50.0], [1.0, 0.0, 0.0]);
        let cp1_pos = [600.0, 0.0, 50.0]; // 500 HU downrange -> 0.10s at 5000 HU/s
        let cp1 = ControlPoint0::from_normal(cp1_pos, [1.0, 0.0, 0.0]);

        // Step at high-refresh 240Hz (`dt = 1/240s`) for 12 steps (0.05s = exact halfway -> x = 350!)
        let mut sub = SubSystemInstance::new(tr_idx, None, 0.0, 42, 4);
        let dt = 1.0 / 240.0;
        for _ in 0..12 {
            sub.step(&systems[tr_idx], &mat, &cp0, &cp1, None, None, None, true, dt, 1.0, None, None);
        }
        assert_eq!(sub.particles.len(), 1);
        let p = &sub.particles[0];
        assert!(
            (p.pos[0] - 350.0).abs() < 2.0,
            "expected bullet head at x=350 after 0.05s at 5000 HU/s (240Hz), got {:.2}",
            p.pos[0]
        );
        assert!((p.lifetime - 0.10).abs() < 1e-3);

        // Step another 14 steps -> age > 0.10s -> tracer reaches CP1 and dies cleanly
        for _ in 0..14 {
            sub.step(&systems[tr_idx], &mat, &cp0, &cp1, None, None, None, true, dt, 1.0, None, None);
        }
        assert!(sub.particles.is_empty(), "tracer should die upon reaching CP1");

        // High-FPS SpriteTrail check (1000Hz, dt = 0.001s): trail length must remain exact
        // `fade_in * speed * 0.1 = 0.5 * 5000 * 0.1 = 250 HU` at age=0.05s (no 240Hz clamp shrink!).
        let mut bank_mat = ParticleMaterial::default();
        bank_mat.tex_id = 1;
        let bank = ParticleBank {
            textures: Vec::new(),
            legacy_fx_tex_ids: [0; 6],
            decal_tex_ids: [0; 5],
            sniperdot_tex_ids: [0; 2],
            burn_tiled_tex_id: 0,
            burn_tiled_meta: 0,
            burn_screen_mask_tex_id: 0,
            materials: vec![bank_mat],
            systems: systems.clone(),
            by_name: by_name.clone(),
        };
        let mut mgr = ParticleWorldManager::new();
        mgr.begin_frame(1.0);
        mgr.update_burst_cp1(
            &bank,
            EffectKey::BulletTracer(1, 0),
            "bullet_tracer01_red",
            0.048,
            0.0,
            42,
            1.0,
            || Some((cp0, cp1_pos)),
        );
        // Step two 1000Hz frames (dt = 0.001s) -> total age = 0.050s
        for f in 1..=2 {
            let (fdt, _) = mgr.begin_frame(1.0 + f as f64 * 0.001);
            mgr.update_burst_cp1(
                &bank,
                EffectKey::BulletTracer(1, 0),
                "bullet_tracer01_red",
                0.048 + f as f32 * 0.001,
                fdt,
                42,
                1.0,
                || unreachable!("endpoints must be cached on spawn"),
            );
        }
        let quads = mgr.collect_sorted_quads(&bank, [350.0, -200.0, 50.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        assert_eq!(quads.len(), 1);
        let head = [
            0.5 * (quads[0].corners[0][0] + quads[0].corners[1][0]),
            0.5 * (quads[0].corners[0][1] + quads[0].corners[1][1]),
            0.5 * (quads[0].corners[0][2] + quads[0].corners[1][2]),
        ];
        let tail = [
            0.5 * (quads[0].corners[2][0] + quads[0].corners[3][0]),
            0.5 * (quads[0].corners[2][1] + quads[0].corners[3][1]),
            0.5 * (quads[0].corners[2][2] + quads[0].corners[3][2]),
        ];
        let trail_len = len3([head[0] - tail[0], head[1] - tail[1], head[2] - tail[2]]);
        assert!(
            (trail_len - 250.0).abs() < 6.0,
            "expected full 250 HU SpriteTrail at 1000Hz, got {trail_len:.2}"
        );

        // Impact sparks spawn at CP1 (x ~= 600), not CP0 (x = 100)!
        let mut imp = SubSystemInstance::new(imp_idx, None, 0.0, 99, 24);
        imp.step(&systems[imp_idx], &mat, &cp0, &cp1, None, None, None, true, 1.0 / 60.0, 1.0, None, None);
        assert_eq!(imp.particles.len(), 8);
        for sp in &imp.particles {
            assert!(
                (sp.pos[0] - 600.0).abs() < 40.0,
                "expected impact spark near CP1 x=600, got {:.2}",
                sp.pos[0]
            );
        }
    }

    #[test]
    fn vanilla_burning_player_uses_hitboxes_bone_lock_blueglow_and_floor_clamp() {
        let mut systems = Vec::new();
        let mut by_name = FxHashMap::default();
        let mut resolve_vmt = |_vmt: &str| 0usize;
        ensure_vanilla_burning_player(&mut systems, &mut by_name, &mut resolve_vmt);

        let red_idx = *by_name.get("burningplayer_red").expect("red missing");
        let blu_idx = *by_name.get("burningplayer_blue").expect("blue missing");
        assert_eq!(systems[red_idx].max_particles, 280);
        assert_eq!(systems[red_idx].children.len(), 3, "RED: smoke + glow + flyingbits");
        assert_eq!(
            systems[blu_idx].children.len(),
            4,
            "BLU: smoke_blue + blueglow + flyingbits + glow_blue"
        );
        let blu_child_names: Vec<&str> = systems[blu_idx]
            .children
            .iter()
            .map(|&(ci, _)| systems[ci].name.as_str())
            .collect();
        assert!(blu_child_names.contains(&"burningplayer_blueglow"));
        assert!(blu_child_names.contains(&"burningplayer_glow_blue"));
        assert!(blu_child_names.contains(&"burningplayer_smoke_blue"));
        assert!(blu_child_names.contains(&"burningplayer_flyingbits"));

        // Verify PositionOnModel + MovementLockToBone (0.0..0.0 infinite lock on blueglow!)
        let blueglow_idx = systems[blu_idx]
            .children
            .iter()
            .find(|&&(ci, _)| systems[ci].name == "burningplayer_blueglow")
            .unwrap()
            .0;
        let hb_box = HitboxWorldPose {
            bone_world: [
                [1.0, 0.0, 0.0, 100.0],
                [0.0, 1.0, 0.0, 200.0],
                [0.0, 0.0, 1.0, 40.0],
            ],
            bbmin: [-5.0, -5.0, -5.0],
            bbmax: [5.0, 5.0, 5.0],
        };
        let mut hb_set = ModelHitboxSet {
            boxes: vec![hb_box],
            prev_boxes: vec![hb_box],
            grounded_floor_z: Some(0.0),
        };
        let mat = ParticleMaterial::default();
        let cp0 = ControlPoint0::from_normal([100.0, 200.0, 0.0], [1.0, 0.0, 0.0]);
        let mut sub = SubSystemInstance::new(blueglow_idx, None, 0.0, 7, 280);
        sub.step(
            &systems[blueglow_idx],
            &mat,
            &cp0,
            &cp0,
            None,
            Some(&hb_set),
            None,
            true,
            1.0 / 60.0,
            1.0,
            None,
            None,
        );
        assert!(!sub.particles.is_empty());
        let x0 = sub.particles[0].pos[0];
        assert!((95.0..=105.0).contains(&x0), "spawned inside hitbox x={x0}");
        // Move hitbox +50 HU along X -> MovementLockToBone(0.0..0.0) must translate particle +50 HU!
        hb_set.prev_boxes = hb_set.boxes.clone();
        hb_set.boxes[0].bone_world[0][3] += 50.0;
        sub.step(
            &systems[blueglow_idx],
            &mat,
            &cp0,
            &cp0,
            None,
            Some(&hb_set),
            None,
            false,
            1.0 / 60.0,
            1.0,
            None,
            None,
        );
        assert!(
            (sub.particles[0].pos[0] - (x0 + 50.0)).abs() < 1e-3,
            "expected infinite bone lock +50 HU, got {:.3} vs {:.3}",
            sub.particles[0].pos[0],
            x0 + 50.0
        );

        // Verify FloorTraceClamp pins burningplayer_glow onto grounded floor despite -55000 gravity!
        let glow_idx = systems[red_idx]
            .children
            .iter()
            .find(|&&(ci, _)| systems[ci].name == "burningplayer_glow")
            .unwrap()
            .0;
        let mut g_sub = SubSystemInstance::new(glow_idx, None, 0.0, 11, 15);
        for _ in 0..15 {
            g_sub.step(
                &systems[glow_idx],
                &mat,
                &cp0,
                &cp0,
                None,
                Some(&hb_set),
                None,
                true,
                1.0 / 60.0,
                1.0,
                None,
                None,
            );
        }
        assert!(!g_sub.particles.is_empty());
        for p in &g_sub.particles {
            assert!(
                (p.pos[2] - 1.5).abs() < 0.1,
                "expected floor glow clamped to z=1.5, got z={:.2}",
                p.pos[2]
            );
        }

        // Verify tier-2 `LifetimeFromSequence` runs after tier-1 `SequenceRandom` even when
        // listed earlier in `burningplayer_red.inits` (matching Valve `particles.cpp:1790-1813`)!
        let mut seqs = Vec::new();
        for (sid, span) in [(0u32, 19.0f32), (1, 21.0), (2, 18.0), (3, 19.0), (4, 19.0)] {
            seqs.push(Some(crate::vtf::VtfSheetSequence {
                seq_num: sid,
                clamp: true,
                total_time: span,
                uniform_dur: span,
                frames: vec![crate::vtf::VtfSheetFrame {
                    duration: span,
                    uv0: [0.0, 0.0, 1.0, 1.0],
                }],
            }));
        }
        let mut fire_mat = ParticleMaterial::default();
        fire_mat.sheet = Arc::new(VtfSheet {
            sequences: seqs,
            first_seq: 0,
        });
        let mut r_sub = SubSystemInstance::new(red_idx, None, 0.0, 99, 280);
        for _ in 0..8 {
            r_sub.step(
                &systems[red_idx],
                &fire_mat,
                &cp0,
                &cp0,
                None,
                Some(&hb_set),
                None,
                true,
                1.0 / 60.0,
                1.0,
                None,
                None,
            );
        }
        assert!(r_sub.particles.len() >= 25);
        for p in &r_sub.particles {
            let expected = fire_mat.sheet.seq_frame_span(p.seq as usize) / 30.0;
            assert!(
                (p.lifetime - expected).abs() < 1e-4,
                "seq {} expected lifetime {:.4}s, got {:.4}s",
                p.seq,
                expected,
                p.lifetime
            );
        }
        assert!(
            r_sub.particles.iter().any(|p| p.seq == 1),
            "expected SequenceRandom to pick seq 1 (21 frames = 0.70s)"
        );
    }

    #[test]
    fn sin_est_01_matches_valve_period_two_waveform() {
        assert!((sin_est_01(0.0) - 0.0).abs() < 1e-5);
        assert!((sin_est_01(0.5) - 1.0).abs() < 1e-5);
        assert!((sin_est_01(1.0) - 0.0).abs() < 1e-5);
        assert!((sin_est_01(1.5) + 1.0).abs() < 1e-5);
        assert!((sin_est_01(2.0) - 0.0).abs() < 1e-5);
        assert!((sin_est_01(-0.5) + 1.0).abs() < 1e-5);
        // Period-2 wrap: sin_est_01(t + 2.0) == sin_est_01(t)
        assert!((sin_est_01(0.37) - sin_est_01(2.37)).abs() < 1e-5);
    }

    #[test]
    fn calculate_path_values_scales_bulge_with_muzzle_forward() {
        let params = PathParams {
            start_cp: 0,
            end_cp: 1,
            bulge: 1.3,
            mid_point: 0.1,
            bulge_control: 1,
        };
        let mut rng = Rng::new(7);
        // Straight ahead: muzzle points directly toward CP1 -> bulge dot == 1 -> mid lies along chord
        let cp0_straight = ControlPoint0::from_normal([0.0, 0.0, 50.0], [1.0, 0.0, 0.0]);
        let cp1 = ControlPoint0::from_normal([200.0, 0.0, 50.0], [1.0, 0.0, 0.0]);
        let (s0, mid_straight, e0) = calculate_path_values(params, &cp0_straight, &cp1, &mut rng);
        assert_eq!(s0, [0.0, 0.0, 50.0]);
        assert_eq!(e0, [200.0, 0.0, 50.0]);
        assert!(mid_straight[1].abs() < 1e-4, "straight aim should not curve sideways");
        assert!((mid_straight[2] - 50.0).abs() < 1e-4);

        // Perpendicular aim: muzzle points +Y while patient is at +X -> strong +Y Bezier bulge
        let cp0_perp = ControlPoint0::from_normal([0.0, 0.0, 50.0], [0.0, 1.0, 0.0]);
        let (_, mid_perp, _) = calculate_path_values(params, &cp0_perp, &cp1, &mut rng);
        assert!(
            mid_perp[1] > 100.0,
            "perpendicular aim should bulge strongly along +Y, got {:?}",
            mid_perp
        );
    }

    #[test]
    fn vanilla_medicgun_beam_simulates_curls_invun_glow_and_fullcharge() {
        let mut systems = Vec::new();
        let mut by_name = FxHashMap::default();
        let mut resolve_vmt = |_vmt: &str| 0usize;
        ensure_vanilla_medicgun_beam(&mut systems, &mut by_name, &mut resolve_vmt);

        for name in [
            "medicgun_beam_red",
            "medicgun_beam_blue",
            "medicgun_beam_red_invun",
            "medicgun_beam_blue_invun",
            "medicgun_invulnstatus_fullcharge_red",
            "medicgun_invulnstatus_fullcharge_blue",
            "medicgun_beam_attrib_overheal_red",
            "medicgun_beam_attrib_overheal_blue",
        ] {
            assert!(by_name.contains_key(name), "missing vanilla system {name}");
        }

        let mut bank_mat = ParticleMaterial::default();
        bank_mat.tex_id = 1;
        let bank = ParticleBank {
            textures: Vec::new(),
            legacy_fx_tex_ids: [0; 6],
            decal_tex_ids: [0; 5],
            sniperdot_tex_ids: [0; 2],
            burn_tiled_tex_id: 0,
            burn_tiled_meta: 0,
            burn_screen_mask_tex_id: 0,
            materials: vec![bank_mat],
            systems,
            by_name,
        };

        let cp0 = ControlPoint0::from_normal([0.0, 0.0, 55.0], [0.7071, 0.7071, 0.0]);
        let cp1 = ControlPoint0::from_normal([220.0, 0.0, 50.0], [1.0, 0.0, 0.0]);

        let mut mgr = ParticleWorldManager::new();
        // Warm-simulate an active BLU Ubercharge beam for 1.6s (past stage1/stage2 fade-out!)
        mgr.begin_frame(10.0);
        mgr.update_continuous_cp1(
            &bank,
            EffectKey::MediBeam(1, 2, 1),
            "medicgun_beam_blue_invun",
            cp0,
            cp1,
            0.0,
            1234,
            1.0,
            1.6,
        );
        mgr.update_continuous_cp1(
            &bank,
            EffectKey::MediFullCharge(1, 0),
            "medicgun_invulnstatus_fullcharge_blue",
            cp0,
            cp0,
            0.0,
            5678,
            1.0,
            1.0,
        );
        mgr.update_continuous_cp1(
            &bank,
            EffectKey::MediBeamCustom(1, 2, 0),
            "medicgun_beam_attrib_overheal_blue",
            cp0,
            cp1,
            0.0,
            9012,
            1.0,
            1.0,
        );

        let eff = mgr.effects.get(&EffectKey::MediBeam(1, 2, 1)).expect("beam effect missing");
        let find_sub = |name: &str| {
            let idx = *bank.by_name.get(name).unwrap();
            eff.subs.iter().find(|s| s.def_idx == idx).expect(name)
        };

        // Stage 3 curls should populate the Bezier curve from CP0 to CP1 with varied spiral rotation
        let s3 = find_sub("medicgun_beam_blue_trail_stage3");
        assert!(
            s3.particles.len() >= 100,
            "expected rich steady-state stage3 curl stream, got {}",
            s3.particles.len()
        );
        let min_x = s3.particles.iter().map(|p| p.pos[0]).fold(f32::MAX, f32::min);
        let max_x = s3.particles.iter().map(|p| p.pos[0]).fold(f32::MIN, f32::max);
        let max_y = s3.particles.iter().map(|p| p.pos[1]).fold(f32::MIN, f32::max);
        assert!(
            min_x < 40.0 && max_x > 180.0,
            "stage3 curls should span CP0(0)..CP1(220), got {min_x:.1}..{max_x:.1}"
        );
        // Analytical Bezier peak for 45-deg muzzle aim: 0.5 * 0.7071 * (1.3 * 220 * (1 - 0.7071)) ~= 29.6 HU
        assert!(
            (26.0..=34.0).contains(&max_y),
            "stage3 curls should follow muzzle-bulged Bezier (+Y peak ~29.6), got max_y={max_y:.1}"
        );
        let rot_span = s3.particles.iter().map(|p| p.rotation_rad).fold(f32::MIN, f32::max)
            - s3.particles.iter().map(|p| p.rotation_rad).fold(f32::MAX, f32::min);
        assert!(rot_span > 2.0, "stage3 curls should spiral smoothly, rot_span={rot_span:.2}");

        // Stage 1 and Stage 2 must fade to 0 alpha at t=1.6s (RemapScalar on creation_time)
        let s1 = find_sub("medicgun_beam_blue_trail_stage1");
        assert!(
            s1.particles.iter().all(|p| p.alpha <= 1e-3),
            "stage1 should be faded out at t=1.6s"
        );

        // Ubercharge ground glow (`invulnbright`) must sit at patient feet (z ~= 0, i.e. CP1.z - 50)
        let bright = find_sub("medicgun_beam_blue_invulnbright");
        assert!(!bright.particles.is_empty(), "invulnbright should be alive");
        for p in &bright.particles {
            assert!(
                (p.pos[0] - 220.0).abs() < 1.0 && p.pos[2].abs() < 1.0,
                "invulnbright should stay at CP1+(0,0,-50)=(220,0,0), got {:?}",
                p.pos
            );
        }

        // Ubercharge `invunglow` should be oscillating radius along the beam
        let invunglow = find_sub("medicgun_beam_blue_invunglow");
        assert!(
            invunglow.particles.len() >= 10,
            "invunglow should have active orbs, got {}",
            invunglow.particles.len()
        );

        // Quads should emit cleanly with all finite vertices
        let quads = mgr.collect_sorted_quads(
            &bank,
            [110.0, -250.0, 90.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        assert!(quads.len() >= 150, "expected >=150 quads, got {}", quads.len());
        for q in quads {
            for c in &q.corners {
                assert!(c[0].is_finite() && c[1].is_finite() && c[2].is_finite());
            }
        }
    }

    #[test]
    fn vanilla_phlogistinator_simulates_rings_parent_sparks_alpha2_and_crit_extras() {
        let mut systems = Vec::new();
        let mut by_name = FxHashMap::default();
        let mut resolve_vmt = |_vmt: &str| 0usize;
        ensure_vanilla_phlogistinator(&mut systems, &mut by_name, &mut resolve_vmt);

        for name in [
            "drg_phlo_stream_new_flame",
            "drg_phlo_stream_crit_new_flame",
            "phlo_stream_main_new_flame",
            "phlo_stream_noise_sharp_new_flame",
            "phlo_stream_glow_unlocked_new_flame",
            "phlo_stream_glow_new_flame",
            "phlo_stream_muzzle",
            "phlo_stream_noise_unlocked_new_flame",
            "phlo_stream_noise_new_flame",
            "phlo_stream_crit_extras_new_flame",
            "phlo_stream_drips",
        ] {
            assert!(by_name.contains_key(name), "missing vanilla Phlog system {name}");
        }

        let mut bank_mat = ParticleMaterial::default();
        bank_mat.tex_id = 1;
        let bank = ParticleBank {
            textures: Vec::new(),
            legacy_fx_tex_ids: [0; 6],
            decal_tex_ids: [0; 5],
            sniperdot_tex_ids: [0; 2],
            burn_tiled_tex_id: 0,
            burn_tiled_meta: 0,
            burn_screen_mask_tex_id: 0,
            materials: vec![bank_mat],
            systems,
            by_name,
        };

        let cp0 = ControlPoint0::from_normal([0.0, 0.0, 50.0], [1.0, 0.0, 0.0]);
        let mut mgr = ParticleWorldManager::new();
        mgr.begin_frame(5.0);
        let centroid = mgr.update_jungle_inferno_flamethrower(
            &bank,
            EffectKey::Flamethrower(1, 3),
            "drg_phlo_stream_new_flame",
            cp0,
            [0.0; 3],
            &[],
            0.0,
            0xF1A3,
            None,
        );
        assert!(centroid.is_some(), "expected active flame centroid");

        let eff = mgr
            .effects
            .get(&EffectKey::Flamethrower(1, 3))
            .expect("phlog normal effect missing");
        let find_sub = |name: &str| {
            let idx = *bank.by_name.get(name).unwrap();
            eff.subs.iter().find(|s| s.def_idx == idx).expect(name)
        };

        // 1. Main wave rings follow the 30-point Jungle Inferno jet & spin via RotationSpeedRandom + RotationBasic!
        let main_sub = find_sub("phlo_stream_main_new_flame");
        assert!(main_sub.particles.len() >= 8, "main rings={}", main_sub.particles.len());
        let max_x = main_sub.particles.iter().map(|p| p.pos[0]).fold(0.0f32, f32::max);
        assert!(max_x > 180.0, "main wave rings should reach downrange, got max_x={max_x:.1}");
        assert!(
            main_sub.particles.iter().any(|p| p.rotation_rad.abs() > 0.2),
            "main wave rings should spin via RotationSpeedRandom + RotationBasic"
        );

        // 2. Child `phlo_stream_noise_sharp_new_flame` links to `main_sub`, spawns via PositionFromParentParticles,
        //    gets short 0.01..0.05s lifetimes from tier-2 RemapInitialDistanceToCpScalar, and zeros `alpha2` beyond 100 HU!
        let sparks_sub = find_sub("phlo_stream_noise_sharp_new_flame");
        assert!(sparks_sub.parent_sub.is_some(), "sparks must reference parent main_sub");
        assert!(!sparks_sub.particles.is_empty(), "expected active muzzle electric sparks");
        for sp in &sparks_sub.particles {
            assert!(
                sp.lifetime <= 0.055,
                "tier-2 RemapInitialDistanceToCpScalar must cap spark lifetime <=0.05s, got {}",
                sp.lifetime
            );
            let dist = len3([sp.pos[0] - cp0.pos[0], sp.pos[1] - cp0.pos[1], sp.pos[2] - cp0.pos[2]]);
            if dist >= 100.0 {
                assert!(
                    sp.alpha2 <= 1e-4,
                    "sparks beyond 100 HU must have alpha2=0, got {} at dist={dist:.1}",
                    sp.alpha2
                );
            }
        }

        // 3. Glow layers modulate `alpha2` from 0.4..1.0 over distance 0..400 HU
        let glow_sub = find_sub("phlo_stream_glow_new_flame");
        assert!(!glow_sub.particles.is_empty());
        assert!(glow_sub.particles.iter().all(|p| (0.39..=1.01).contains(&p.alpha2)));

        // 4. Crit Phlogistinator (`drg_phlo_stream_crit_new_flame`) spawns golden crescents & trailing drips!
        mgr.update_jungle_inferno_flamethrower(
            &bank,
            EffectKey::Flamethrower(2, 4),
            "drg_phlo_stream_crit_new_flame",
            cp0,
            [0.0; 3],
            &[],
            0.0,
            0xC217,
            None,
        );
        let ceff = mgr
            .effects
            .get(&EffectKey::Flamethrower(2, 4))
            .expect("phlog crit effect missing");
        let crit_idx = *bank.by_name.get("phlo_stream_crit_extras_new_flame").unwrap();
        let drips_idx = *bank.by_name.get("phlo_stream_drips").unwrap();
        let crit_sub = ceff.subs.iter().find(|s| s.def_idx == crit_idx).expect("crit_extras");
        let drips_sub = ceff.subs.iter().find(|s| s.def_idx == drips_idx).expect("drips");
        assert!(!crit_sub.particles.is_empty(), "expected crit crescent particles");
        assert!(!drips_sub.particles.is_empty(), "expected crit drip trail particles");

        // 5. Render quads cleanly from side view (tests RemapDotProductToScalar 3D ring yaw tilt!)
        let quads = mgr.collect_sorted_quads(
            &bank,
            [120.0, -240.0, 80.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        assert!(quads.len() >= 40, "expected rich Phlogistinator quad output, got {}", quads.len());
        for q in quads {
            for c in &q.corners {
                assert!(c[0].is_finite() && c[1].is_finite() && c[2].is_finite());
            }
        }
    }

    #[test]
    fn loads_tf2_phlogistinator_particles_from_vpk() {
        let tf_dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/Steam/steamapps/common/Team Fortress 2/tf");
        if !tf_dir.join("tf2_misc_dir.vpk").exists() {
            return;
        }
        let bank = ParticleBank::load_from_tf_dir(&tf_dir);
        let base_idx = bank
            .find("drg_phlo_stream_new_flame")
            .expect("drg_phlo_stream_new_flame missing from ParticleBank");
        let crit_idx = bank
            .find("drg_phlo_stream_crit_new_flame")
            .expect("drg_phlo_stream_crit_new_flame missing from ParticleBank");
        assert!(bank.systems[base_idx].children.len() >= 6);
        assert!(bank.systems[crit_idx].children.len() >= 7);

        for name in [
            "phlo_stream_main_new_flame",
            "phlo_stream_noise_sharp_new_flame",
            "phlo_stream_glow_unlocked_new_flame",
            "phlo_stream_glow_new_flame",
            "phlo_stream_muzzle",
            "phlo_stream_noise_unlocked_new_flame",
            "phlo_stream_noise_new_flame",
            "phlo_stream_crit_extras_new_flame",
            "phlo_stream_drips",
        ] {
            let idx = bank.find(name).unwrap_or_else(|| panic!("missing {name}"));
            let mat = &bank.materials[bank.systems[idx].mat_idx];
            assert_ne!(mat.tex_id, 0, "{name}: expected real TF2 VTF texture id");
        }
    }
}
