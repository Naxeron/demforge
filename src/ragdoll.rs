//! Pure-Rust Source `.phy` parser and Rigid-Body XPBD articulated ragdoll physics solver.
//!
//! Implements:
//! - Valve `phyheader_t` / `VPHY` / `IVP_Compact_Surface` / `IVP_Compact_Ledgetree_Node` /
//!   `IVP_Compact_Ledge` binary convex-hull extraction (shared with `bsp.rs` for solid static props).
//! - Trailing `.phy` KeyValues parser (`solid`, `ragdollconstraint`, `collisionrules`).
//! - PCA-fitted capsule / dual-capsule rigid-body collision proxies (limbs get 1 capsule; wide
//!   pelvis/chest hulls get 2 parallel capsules so torsos settle flat without rolling).
//! - Sub-stepped Rigid-Body XPBD solver (Müller et al. 2020) with exact Source units (`in`, `s`,
//!   `kg`, `sv_gravity = -800 in/s²`), 1-DOF hinges (knees/elbows), swing-twist 3-DOF angular
//!   limits (hips/shoulders/spine/neck/head), Australium gold / Spy-cicle ice `fixed_constraints`,
//!   static/dynamic Coulomb friction, self-collision pairs, and anti-tunneling wall guards.
//! - Deterministic on-demand trajectory baking (`BakedRagdoll`) for O(1) `<1 ms` timeline scrubbing,
//!   pause, slow-motion, and reverse playback.

use crate::anim::{mul_mat3x4, ClassAnimSet};
use crate::bsp::{BspCapsuleScratch, BspTree, WorldContact};

/// Maximum physics solids supported per ragdoll rig (Medic has 24, all other TF2 classes 15–18).
pub const MAX_RAGDOLL_BODIES: usize = 32;

/// Source Engine `1.0 / METERS_PER_INCH` (`convert.h`).
const IVP_TO_HL_INCHES: f32 = 1.0 / 0.0254;
/// TF2 default gravity (`sv_gravity 800`, Source Z-up inches/s²).
const GRAVITY_Z: f32 = -800.0;
/// Fixed simulation tick rate (matching TF2 66 Hz tickrate).
const SIM_DT: f32 = 1.0 / 66.0;
/// XPBD substeps per 66 Hz tick (`h ≈ 2.525 ms`).
const XPBD_SUBSTEPS: usize = 6;
/// Max simulated duration before forced sleep (matches Valve `ragdoll_sleepaftertime = 5.0`).
const MAX_SIM_SECS: f32 = 5.0;
/// Valve vphysics linear & angular speed clamps (`DEFAULT_MAX_VELOCITY` / `DEFAULT_MAX_ANGULAR_VELOCITY`).
const MAX_LIN_VEL: f32 = 1600.0;
const MAX_ANG_VEL: f32 = 42.0;

// ============================================================================
// Binary `.phy` (`VPHY` / `IVP_Compact_Surface`) Extraction
// ============================================================================

#[inline]
fn i16_le(b: &[u8], o: usize) -> i16 {
    i16::from_le_bytes([b[o], b[o + 1]])
}
#[inline]
fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline]
fn i32_le(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn f32_le(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn ivp_to_hl(v: [f32; 3]) -> [f32; 3] {
    [
        v[0] * IVP_TO_HL_INCHES,
        v[2] * IVP_TO_HL_INCHES,
        -v[1] * IVP_TO_HL_INCHES,
    ]
}

struct ParsedPhySolidGeom {
    mass_center_hl: [f32; 3],
    verts_hl: Vec<[f32; 3]>,
}

/// Extract convex-ledge vertices (and optional triangle list) from one `VPHY` solid section
/// (`compactsurfaceheader_t` + `IVP_Compact_Surface`).
fn parse_vphy_solid(
    body: &[u8],
    out_verts: Option<&mut Vec<[f32; 3]>>,
    out_tris: Option<&mut Vec<([f32; 3], [f32; 3], [f32; 3])>>,
) -> Option<[f32; 3]> {
    // compactsurfaceheader_t = 28 bytes:
    //   0..4:  vphysicsID ("VPHY")
    //   4..6:  version (0x0100)
    //   6..8:  modelType (0 = COLLIDE_POLY)
    //   8..12: surfaceSize
    //   12..24: dragAxisAreas (3x f32)
    //   24..28: axisMapSize
    if body.len() < 28 + 48 || &body[0..4] != b"VPHY" {
        return None;
    }
    let model_type = i16_le(body, 6);
    if model_type != 0 {
        return None;
    }
    let cs = &body[28..];
    if cs.len() < 48 || &cs[44..48] != b"IVPS" {
        return None;
    }
    let mc_ivp = [f32_le(cs, 0), f32_le(cs, 4), f32_le(cs, 8)];
    let mc_hl = ivp_to_hl(mc_ivp);
    let off_lt = i32_le(cs, 32);
    if off_lt < 0 || (off_lt as usize) + 28 > cs.len() {
        return None;
    }

    let mut verts_out = out_verts;
    let mut tris_out = out_tris;
    let mut stack = Vec::with_capacity(64);
    stack.push(off_lt as usize);
    let mut visited = 0usize;

    while let Some(node_off) = stack.pop() {
        visited += 1;
        if visited > 4096 || node_off + 28 > cs.len() {
            break;
        }
        let off_right = i32_le(cs, node_off);
        let off_ledge = i32_le(cs, node_off + 4);
        if off_right == 0 {
            // Terminal leaf node -> points to `IVP_Compact_Ledge`
            let ledge_isize = node_off as isize + off_ledge as isize;
            if ledge_isize < 0 || (ledge_isize as usize) + 16 > cs.len() {
                continue;
            }
            let lo = ledge_isize as usize;
            let c_point_off = i32_le(cs, lo);
            let n_tris = u16_le(cs, lo + 12) as usize;
            let pt_base_isize = lo as isize + c_point_off as isize;
            if pt_base_isize < 0 || lo + 16 + n_tris * 16 > cs.len() {
                continue;
            }
            let pt_base = pt_base_isize as usize;
            let mut max_vi: Option<usize> = None;

            for t in 0..n_tris {
                let to = lo + 16 + t * 16;
                let i0 = (u32_le(cs, to + 4) & 0xFFFF) as usize;
                let i1 = (u32_le(cs, to + 8) & 0xFFFF) as usize;
                let i2 = (u32_le(cs, to + 12) & 0xFFFF) as usize;
                let m = i0.max(i1).max(i2);
                max_vi = Some(max_vi.map_or(m, |cur| cur.max(m)));

                if let Some(ref mut tris) = tris_out {
                    let o0 = pt_base + i0 * 16;
                    let o1 = pt_base + i1 * 16;
                    let o2 = pt_base + i2 * 16;
                    if o0 + 12 <= cs.len() && o1 + 12 <= cs.len() && o2 + 12 <= cs.len() {
                        let p0 = ivp_to_hl([f32_le(cs, o0), f32_le(cs, o0 + 4), f32_le(cs, o0 + 8)]);
                        let p1 = ivp_to_hl([f32_le(cs, o1), f32_le(cs, o1 + 4), f32_le(cs, o1 + 8)]);
                        let p2 = ivp_to_hl([f32_le(cs, o2), f32_le(cs, o2 + 4), f32_le(cs, o2 + 8)]);
                        if p0.iter().all(|v| v.is_finite())
                            && p1.iter().all(|v| v.is_finite())
                            && p2.iter().all(|v| v.is_finite())
                        {
                            tris.push((p0, p1, p2));
                        }
                    }
                }
            }

            if let (Some(verts), Some(mvi)) = (&mut verts_out, max_vi) {
                let count = (mvi + 1).min(4096);
                for vi in 0..count {
                    let vo = pt_base + vi * 16;
                    if vo + 12 > cs.len() {
                        break;
                    }
                    let p = ivp_to_hl([f32_le(cs, vo), f32_le(cs, vo + 4), f32_le(cs, vo + 8)]);
                    if p.iter().all(|v| v.is_finite()) {
                        verts.push(p);
                    }
                }
            }
        } else {
            // Internal node: left child is immediately at `node_off + 28`, right at `node_off + off_right`
            let left = node_off + 28;
            let right_isize = node_off as isize + off_right as isize;
            if right_isize > 0 && (right_isize as usize) + 28 <= cs.len() {
                stack.push(right_isize as usize);
            }
            if left + 28 <= cs.len() {
                stack.push(left);
            }
        }
    }

    Some(mc_hl)
}

/// Extract all collision triangles (Source local inches, outward winding) from a Source `.phy` file.
/// Used by `bsp.rs` to build exact static-prop collision meshes (handling multi-ledge archways,
/// curved stairs, rocks, crates, and fences accurately).
pub fn parse_phy_collision_tris(data: &[u8]) -> Option<Vec<([f32; 3], [f32; 3], [f32; 3])>> {
    if data.len() < 16 {
        return None;
    }
    let hdr_size = i32_le(data, 0) as usize;
    let solid_count = i32_le(data, 8);
    if hdr_size < 16 || hdr_size > data.len() || solid_count <= 0 || solid_count > 128 {
        return None;
    }
    let mut tris = Vec::with_capacity(64);
    let mut pos = hdr_size;
    for _ in 0..solid_count {
        if pos + 4 > data.len() {
            break;
        }
        let sz = i32_le(data, pos);
        pos += 4;
        if sz <= 0 || pos + (sz as usize) > data.len() {
            break;
        }
        let body = &data[pos..pos + sz as usize];
        let _ = parse_vphy_solid(body, None, Some(&mut tris));
        pos += sz as usize;
    }
    if tris.is_empty() {
        None
    } else {
        Some(tris)
    }
}

// ============================================================================
// Trailing `.phy` KeyValues Parser
// ============================================================================

#[derive(Default)]
struct KvSolid {
    index: i32,
    name: String,
    parent: String,
    mass: f32,
    damping: f32,
    rotdamping: f32,
    inertia: f32,
}

#[derive(Default)]
struct KvConstraint {
    parent: i32,
    child: i32,
    min_deg: [f32; 3],
    max_deg: [f32; 3],
    friction: [f32; 3],
}

struct ParsedPhyKv {
    solids: Vec<KvSolid>,
    constraints: Vec<KvConstraint>,
    self_collisions: bool,
    collision_pairs: Vec<(usize, usize)>,
    breaks: Vec<GibBreakSpec>,
}

/// One `break { "model" "..." "fadetime" "10" }` entry parsed from a class `.phy` file.
#[derive(Debug, Clone)]
pub struct GibBreakSpec {
    pub model_path: String,
    pub fade_time: f32,
    pub is_head: bool,
}

const HEAD_GIB_MODELS: [&str; 9] = [
    "models/player/gibs/scoutgib007.mdl",
    "models/player/gibs/snipergib005.mdl",
    "models/player/gibs/soldiergib007.mdl",
    "models/player/gibs/demogib006.mdl",
    "models/player/gibs/medicgib007.mdl",
    "models/player/gibs/heavygib007.mdl",
    "models/player/gibs/pyrogib008.mdl",
    "models/player/gibs/spygib007.mdl",
    "models/player/gibs/engineergib006.mdl",
];

fn tokenize_phy_kv(text: &str) -> Vec<&str> {
    let mut toks = Vec::with_capacity(512);
    let b = text.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'{' || b[i] == b'}' {
            toks.push(&text[i..i + 1]);
            i += 1;
        } else if b[i] == b'"' {
            i += 1;
            let start = i;
            while i < b.len() && b[i] != b'"' {
                i += 1;
            }
            toks.push(&text[start..i]);
            if i < b.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'{' && b[i] != b'}' {
                i += 1;
            }
            toks.push(&text[start..i]);
        }
    }
    toks
}

fn parse_phy_kv(text: &str) -> ParsedPhyKv {
    let toks = tokenize_phy_kv(text);
    let mut out = ParsedPhyKv {
        solids: Vec::new(),
        constraints: Vec::new(),
        self_collisions: true,
        collision_pairs: Vec::new(),
        breaks: Vec::new(),
    };
    let mut i = 0usize;
    while i < toks.len() {
        let block = toks[i];
        i += 1;
        if i >= toks.len() || toks[i] != "{" {
            continue;
        }
        i += 1; // skip '{'
        if block.eq_ignore_ascii_case("solid") {
            let mut s = KvSolid {
                index: -1,
                mass: 5.0,
                inertia: 1.0,
                ..KvSolid::default()
            };
            while i < toks.len() && toks[i] != "}" {
                let k = toks[i];
                i += 1;
                if i >= toks.len() || toks[i] == "}" {
                    break;
                }
                let v = toks[i];
                i += 1;
                if k.eq_ignore_ascii_case("index") {
                    s.index = v.parse().unwrap_or(-1);
                } else if k.eq_ignore_ascii_case("name") {
                    s.name = v.to_string();
                } else if k.eq_ignore_ascii_case("parent") {
                    s.parent = v.to_string();
                } else if k.eq_ignore_ascii_case("mass") {
                    s.mass = v.parse().unwrap_or(5.0);
                } else if k.eq_ignore_ascii_case("damping") {
                    s.damping = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("rotdamping") {
                    s.rotdamping = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("inertia") {
                    s.inertia = v.parse().unwrap_or(1.0);
                }
            }
            if i < toks.len() && toks[i] == "}" {
                i += 1;
            }
            if s.index >= 0 && !s.name.is_empty() {
                out.solids.push(s);
            }
        } else if block.eq_ignore_ascii_case("ragdollconstraint") {
            let mut c = KvConstraint {
                parent: -1,
                child: -1,
                ..KvConstraint::default()
            };
            while i < toks.len() && toks[i] != "}" {
                let k = toks[i];
                i += 1;
                if i >= toks.len() || toks[i] == "}" {
                    break;
                }
                let v = toks[i];
                i += 1;
                if k.eq_ignore_ascii_case("parent") {
                    c.parent = v.parse().unwrap_or(-1);
                } else if k.eq_ignore_ascii_case("child") {
                    c.child = v.parse().unwrap_or(-1);
                } else if k.eq_ignore_ascii_case("xmin") {
                    c.min_deg[0] = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("xmax") {
                    c.max_deg[0] = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("xfriction") {
                    c.friction[0] = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("ymin") {
                    c.min_deg[1] = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("ymax") {
                    c.max_deg[1] = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("yfriction") {
                    c.friction[1] = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("zmin") {
                    c.min_deg[2] = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("zmax") {
                    c.max_deg[2] = v.parse().unwrap_or(0.0);
                } else if k.eq_ignore_ascii_case("zfriction") {
                    c.friction[2] = v.parse().unwrap_or(0.0);
                }
            }
            if i < toks.len() && toks[i] == "}" {
                i += 1;
            }
            if c.parent >= 0 && c.child >= 0 && c.parent != c.child {
                out.constraints.push(c);
            }
        } else if block.eq_ignore_ascii_case("collisionrules") {
            while i < toks.len() && toks[i] != "}" {
                let k = toks[i];
                i += 1;
                if i >= toks.len() || toks[i] == "}" {
                    break;
                }
                let v = toks[i];
                i += 1;
                if k.eq_ignore_ascii_case("selfcollisions") {
                    out.self_collisions = v.parse::<i32>().unwrap_or(1) != 0;
                } else if k.eq_ignore_ascii_case("collisionpair") {
                    if let Some((a, b)) = v.split_once(',') {
                        if let (Ok(ia), Ok(ib)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                        {
                            out.collision_pairs.push((ia, ib));
                        }
                    }
                }
            }
            if i < toks.len() && toks[i] == "}" {
                i += 1;
            }
        } else if block.eq_ignore_ascii_case("break") {
            let mut model_raw = String::new();
            let mut fade_time = 10.0f32;
            while i < toks.len() && toks[i] != "}" {
                let k = toks[i];
                i += 1;
                if i >= toks.len() || toks[i] == "}" {
                    break;
                }
                let v = toks[i];
                i += 1;
                if k.eq_ignore_ascii_case("model") {
                    model_raw = v.to_string();
                } else if k.eq_ignore_ascii_case("fadetime") {
                    fade_time = v.parse::<f32>().unwrap_or(10.0).clamp(2.0, 20.0);
                }
            }
            if i < toks.len() && toks[i] == "}" {
                i += 1;
            }
            if !model_raw.is_empty() {
                let mut norm = model_raw
                    .replace('\\', "/")
                    .trim_start_matches('/')
                    .to_ascii_lowercase();
                if !norm.starts_with("models/") {
                    norm = format!("models/{norm}");
                }
                if !norm.ends_with(".mdl") {
                    norm.push_str(".mdl");
                }
                let is_head = HEAD_GIB_MODELS.iter().any(|&h| h == norm);
                out.breaks.push(GibBreakSpec {
                    model_path: norm,
                    fade_time,
                    is_head,
                });
            }
        } else {
            let mut depth = 1usize;
            while i < toks.len() && depth > 0 {
                if toks[i] == "{" {
                    depth += 1;
                } else if toks[i] == "}" {
                    depth -= 1;
                }
                i += 1;
            }
        }
    }
    out
}

// ============================================================================
// Rigid-Body Math Helpers (`[x, y, z, w]` quaternions, Source 3x4 matrices)
// ============================================================================

#[inline(always)]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline(always)]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline(always)]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline(always)]
fn len3_sq(a: [f32; 3]) -> f32 {
    dot3(a, a)
}
#[inline(always)]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline(always)]
fn q_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

#[inline(always)]
fn q_norm(q: [f32; 4]) -> [f32; 4] {
    let l2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if l2 > 1e-12 {
        let inv = 1.0 / l2.sqrt();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline(always)]
fn q_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline(always)]
fn q_rot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [q[0], q[1], q[2]];
    let t = mul3(cross3(qv, v), 2.0);
    add3(add3(v, mul3(t, q[3])), cross3(qv, t))
}

#[inline(always)]
fn q_nlerp(a: [f32; 4], mut b: [f32; 4], t: f32) -> [f32; 4] {
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if d < 0.0 {
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    let u = 1.0 - t;
    q_norm([
        a[0] * u + b[0] * t,
        a[1] * u + b[1] * t,
        a[2] * u + b[2] * t,
        a[3] * u + b[3] * t,
    ])
}

#[inline(always)]
fn q_from_rot_vec(v: [f32; 3]) -> [f32; 4] {
    let ang = len3(v);
    if ang < 1e-6 {
        q_norm([0.5 * v[0], 0.5 * v[1], 0.5 * v[2], 1.0])
    } else {
        let half = 0.5 * ang;
        let s = half.sin() / ang;
        [v[0] * s, v[1] * s, v[2] * s, half.cos()]
    }
}

/// Convert quaternion `q` (shortest path, canonicalized `w >= 0`) to rotation vector `axis * angle`.
#[inline(always)]
fn q_to_rot_vec(mut q: [f32; 4]) -> [f32; 3] {
    if q[3] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    let v = [q[0], q[1], q[2]];
    let sin_h = len3(v);
    if sin_h < 1e-6 {
        [2.0 * v[0], 2.0 * v[1], 2.0 * v[2]]
    } else {
        let ang = 2.0 * sin_h.atan2(q[3]);
        mul3(v, ang / sin_h)
    }
}

#[inline(always)]
fn q_apply_world_delta(q: [f32; 4], dtheta_world: [f32; 3]) -> [f32; 4] {
    // dq = 0.5 * [dtheta, 0] * q
    let dq = q_mul([0.5 * dtheta_world[0], 0.5 * dtheta_world[1], 0.5 * dtheta_world[2], 0.0], q);
    q_norm([q[0] + dq[0], q[1] + dq[1], q[2] + dq[2], q[3] + dq[3]])
}

/// Invert a rigid-body 3x4 matrix (`R^T`, `-R^T * t`).
#[inline]
pub fn invert_rigid_3x4(m: [[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let t = [m[0][3], m[1][3], m[2][3]];
    [
        [
            m[0][0],
            m[1][0],
            m[2][0],
            -(m[0][0] * t[0] + m[1][0] * t[1] + m[2][0] * t[2]),
        ],
        [
            m[0][1],
            m[1][1],
            m[2][1],
            -(m[0][1] * t[0] + m[1][1] * t[1] + m[2][1] * t[2]),
        ],
        [
            m[0][2],
            m[1][2],
            m[2][2],
            -(m[0][2] * t[0] + m[1][2] * t[1] + m[2][2] * t[2]),
        ],
    ]
}

/// Extract unit quaternion `[x, y, z, w]` from the upper-left 3x3 rotation of a 3x4 matrix.
#[inline]
pub fn mat3x4_to_quat(m: [[f32; 4]; 3]) -> [f32; 4] {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).max(1e-8).sqrt() * 2.0;
        [
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).max(1e-8).sqrt() * 2.0;
        [
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).max(1e-8).sqrt() * 2.0;
        [
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        ]
    };
    q_norm(q)
}

#[inline]
pub fn quat_pos_to_3x4(q: [f32; 4], p: [f32; 3]) -> [[f32; 4]; 3] {
    let [x, y, z, w] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), p[0]],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), p[1]],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), p[2]],
    ]
}

#[inline]
pub fn xform_point_3x4(m: [[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// 3x3 symmetric Jacobi eigendecomposition returning orthonormal principal axes `(e0, e1, e2)`.
fn pca_axes_3x3(pts: &[[f32; 3]], mean: [f32; 3]) -> [[f32; 3]; 3] {
    let mut a = [[0.0f32; 3]; 3];
    for &p in pts {
        let d = sub3(p, mean);
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += d[r] * d[c];
            }
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..16 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-7 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
        for row in 0..3 {
            let vp = v[row][p];
            let vq = v[row][q];
            v[row][p] = c * vp - s * vq;
            v[row][q] = s * vp + c * vq;
        }
    }
    let mut axes = [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ];
    for ax in &mut axes {
        let l = len3(*ax).max(1e-6);
        *ax = mul3(*ax, 1.0 / l);
    }
    axes
}

/// Closest point pair between two 3D segments (for ragdoll self-collision capsules).
#[inline]
fn closest_seg_seg(
    p1: [f32; 3],
    q1: [f32; 3],
    p2: [f32; 3],
    q2: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);
    let (s, t) = if a <= 1e-8 && e <= 1e-8 {
        (0.0, 0.0)
    } else if a <= 1e-8 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= 1e-8 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-8 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (add3(p1, mul3(d1, s)), add3(p2, mul3(d2, t)))
}

// ============================================================================
// Parsed Class Ragdoll Rig (`RagdollRig`)
// ============================================================================

/// Local-space collision capsule anchored relative to the solid's center of mass (`com_local`).
#[derive(Debug, Clone, Copy)]
pub struct LocalCapsule {
    pub a_com: [f32; 3],
    pub b_com: [f32; 3],
    pub radius: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct RagdollSolidDef {
    pub bone_idx: usize,
    pub parent_solid: i8,
    pub raw_mass: f32,
    pub inv_mass: f32,
    /// Center of mass in bone-local Source inches.
    pub com_local: [f32; 3],
    /// Principal inverse inertia in COM-local frame (`1 / I_xyz`, units `1 / (kg * in²)`).
    pub inv_inertia_local: [f32; 3],
    pub damping: f32,
    pub rotdamping: f32,
    pub capsules: [LocalCapsule; 2],
    pub capsule_count: u8,
    /// Bitmask of peer solids allowed to self-collide with this solid (`.phy` `collisionrules`).
    pub self_collide_mask: u32,
    /// Primary elongation axis (`0 = X`, `1 = Y`, `2 = Z`) in bone-local frame.
    pub primary_axis: u8,
}

#[derive(Debug, Clone, Copy)]
pub enum JointKind {
    Fixed,
    Hinge {
        axis: u8,
        min_rad: f32,
        max_rad: f32,
    },
    BallLimit {
        primary_axis: u8,
        min_rad: [f32; 3],
        max_rad: [f32; 3],
    },
}

#[derive(Debug, Clone, Copy)]
pub struct RagdollConstraintDef {
    pub parent_solid: usize,
    pub child_solid: usize,
    /// Child bone origin expressed in parent bone frame (`Studio_CalcBoneToBoneTransform`).
    pub anchor_in_parent_bone: [f32; 3],
    /// Anchor relative to parent solid COM (`anchor_in_parent_bone - parent.com_local`).
    pub anchor_in_parent_com: [f32; 3],
    /// Anchor relative to child solid COM (`-child.com_local`).
    pub anchor_in_child_com: [f32; 3],
    /// Child bind orientation relative to parent bone frame (`q_ref = q_parent * bind_q`).
    pub bind_q_parent_to_child: [f32; 4],
    pub kind: JointKind,
    pub joint_friction: f32,
}

/// Complete class ragdoll physics rig parsed from `models/player/<class>.phy` + `ClassAnimSet`.
#[derive(Debug, Clone)]
pub struct RagdollRig {
    pub solids: Vec<RagdollSolidDef>,
    /// Constraints ordered parent-before-child for fast XPBD & `!allowStretch` sweep.
    pub constraints: Vec<RagdollConstraintDef>,
    /// Total unregularized mass of the ragdoll (kg, ~100 kg in TF2).
    pub total_mass: f32,
    /// Maps every MDL bone index (`0..mesh_bones.len()`) -> physics solid index (`-1` if non-sim).
    pub bone_to_solid: Vec<i8>,
    /// Maps every MDL bone index -> nearest ancestor (or self) solid index (for `m_nForceBone`).
    pub nearest_solid_for_bone: Vec<u8>,
    /// Exact bind-pose local 3x4 transform relative to parent bone for reconstructing non-sim bones.
    pub bind_local: Vec<[[f32; 4]; 3]>,
    /// Optional MDL bone indices for TF2 `m_flHeadScale` / `m_flHandScale` runtime bone scaling.
    pub head_bone: Option<usize>,
    pub hand_bones: [Option<usize>; 2],
    /// Player gib `break { ... }` pieces declared in `models/player/<class>.phy`.
    pub gib_specs: Vec<GibBreakSpec>,
}

impl RagdollRig {
    /// Parse a TF2 mercenary `.phy` buffer and bind it to the class's StudioMDL skeleton.
    pub fn parse(phy_bytes: &[u8], anim: &ClassAnimSet) -> Option<Self> {
        if phy_bytes.len() < 16 {
            return None;
        }
        let hdr_size = i32_le(phy_bytes, 0) as usize;
        let solid_count = i32_le(phy_bytes, 8);
        if hdr_size < 16 || hdr_size > phy_bytes.len() || solid_count <= 0 {
            return None;
        }
        let solid_count = (solid_count as usize).min(MAX_RAGDOLL_BODIES);
        let mut geoms: Vec<ParsedPhySolidGeom> = Vec::with_capacity(solid_count);
        let mut pos = hdr_size;
        let raw_solid_count = i32_le(phy_bytes, 8) as usize;
        for si in 0..raw_solid_count {
            if pos + 4 > phy_bytes.len() {
                break;
            }
            let sz = i32_le(phy_bytes, pos);
            pos += 4;
            if sz <= 0 || pos + (sz as usize) > phy_bytes.len() {
                break;
            }
            let body = &phy_bytes[pos..pos + sz as usize];
            if si < solid_count {
                let mut verts = Vec::with_capacity(24);
                let mc = parse_vphy_solid(body, Some(&mut verts), None).unwrap_or([0.0; 3]);
                geoms.push(ParsedPhySolidGeom {
                    mass_center_hl: mc,
                    verts_hl: verts,
                });
            }
            pos += sz as usize;
        }
        if geoms.is_empty() || pos >= phy_bytes.len() {
            return None;
        }

        let kv_slice = &phy_bytes[pos..];
        let kv_end = kv_slice.iter().position(|&b| b == 0).unwrap_or(kv_slice.len());
        let kv_text = std::str::from_utf8(&kv_slice[..kv_end]).unwrap_or("");
        let kv = parse_phy_kv(kv_text);
        if kv.solids.is_empty() {
            return None;
        }

        // Map `.phy` solid index -> compact array index (0..N), resolving each bone name in `anim`.
        let mut phy_idx_to_compact: Vec<i8> = vec![-1; raw_solid_count.max(MAX_RAGDOLL_BODIES)];
        let mut solids_raw: Vec<(usize, &KvSolid, usize)> = Vec::with_capacity(kv.solids.len());
        for ks in &kv.solids {
            let pi = ks.index as usize;
            if pi >= geoms.len() || solids_raw.len() >= MAX_RAGDOLL_BODIES {
                continue;
            }
            let b_idx = anim.bone_name_to_idx.get(&ks.name).copied().or_else(|| {
                let lower = ks.name.to_ascii_lowercase();
                anim.mesh_bones
                    .iter()
                    .position(|b| b.name.eq_ignore_ascii_case(&lower))
            });
            let Some(bone_idx) = b_idx else {
                continue;
            };
            let compact_idx = solids_raw.len();
            if pi < phy_idx_to_compact.len() {
                phy_idx_to_compact[pi] = compact_idx as i8;
            }
            solids_raw.push((pi, ks, bone_idx));
        }
        if solids_raw.is_empty() {
            return None;
        }

        let total_mass: f32 = solids_raw
            .iter()
            .map(|(_, ks, _)| ks.mass.max(0.5))
            .sum::<f32>()
            .max(1.0);
        // Gentle lower mass floor prevents 37:1 spine:neck ratios from jittering in XPBD
        // while preserving authentic heavy-torso vs light-limb inertia weighting.
        let eff_mass_floor = (total_mass * 0.035).clamp(2.0, 5.0);

        let mut solids: Vec<RagdollSolidDef> = Vec::with_capacity(solids_raw.len());
        for &(pi, ks, bone_idx) in &solids_raw {
            let geom = &geoms[pi];
            let (com_local, capsules, capsule_count, extents, primary_axis) =
                fit_solid_proxy(&geom.verts_hl, geom.mass_center_hl);
            let raw_mass = ks.mass.max(0.5);
            let eff_mass = raw_mass.max(eff_mass_floor);
            let inv_mass = 1.0 / eff_mass;

            // Box inertia tensor around COM in Source inches² * kg, scaled softly by `.phy` `inertia`
            // and floored to avoid near-singular thin limb roll inertia.
            let inertia_boost = ks.inertia.clamp(1.0, 6.0) * 0.35 + 0.65;
            let [ex, ey, ez] = extents;
            let ix = (eff_mass * (ey * ey + ez * ez) / 12.0 * inertia_boost).max(eff_mass * 8.0);
            let iy = (eff_mass * (ex * ex + ez * ez) / 12.0 * inertia_boost).max(eff_mass * 8.0);
            let iz = (eff_mass * (ex * ex + ey * ey) / 12.0 * inertia_boost).max(eff_mass * 8.0);

            solids.push(RagdollSolidDef {
                bone_idx,
                parent_solid: -1,
                raw_mass,
                inv_mass,
                com_local,
                inv_inertia_local: [1.0 / ix, 1.0 / iy, 1.0 / iz],
                damping: ks.damping.clamp(0.0, 5.0),
                rotdamping: ks.rotdamping.clamp(0.0, 20.0),
                capsules,
                capsule_count,
                self_collide_mask: 0,
                primary_axis,
            });
        }

        // Build constraints from `.phy` `ragdollconstraint` blocks
        let mut constraints: Vec<RagdollConstraintDef> = Vec::with_capacity(kv.constraints.len());
        let mut has_constraint = vec![false; solids.len()];
        for kc in &kv.constraints {
            let p_pi = kc.parent as usize;
            let c_pi = kc.child as usize;
            if p_pi >= phy_idx_to_compact.len() || c_pi >= phy_idx_to_compact.len() {
                continue;
            }
            let p_idx = phy_idx_to_compact[p_pi];
            let c_idx = phy_idx_to_compact[c_pi];
            if p_idx < 0 || c_idx < 0 || p_idx == c_idx {
                continue;
            }
            let pi = p_idx as usize;
            let ci = c_idx as usize;
            solids[ci].parent_solid = pi as i8;
            has_constraint[ci] = true;

            let pb = solids[pi].bone_idx;
            let cb = solids[ci].bone_idx;
            // Exact Valve `Studio_CalcBoneToBoneTransform(hdr, child, parent)`:
            // `child_in_parent_bind = pose_to_bone[parent] * inv(pose_to_bone[child])`
            let child_in_parent =
                mul_mat3x4(anim.pose_to_bone[pb], invert_rigid_3x4(anim.pose_to_bone[cb]));
            let anchor_in_parent_bone = [
                child_in_parent[0][3],
                child_in_parent[1][3],
                child_in_parent[2][3],
            ];
            let bind_q = mat3x4_to_quat(child_in_parent);
            let min_rad = [
                kc.min_deg[0].min(kc.max_deg[0]).to_radians(),
                kc.min_deg[1].min(kc.max_deg[1]).to_radians(),
                kc.min_deg[2].min(kc.max_deg[2]).to_radians(),
            ];
            let max_rad = [
                kc.min_deg[0].max(kc.max_deg[0]).to_radians(),
                kc.min_deg[1].max(kc.max_deg[1]).to_radians(),
                kc.min_deg[2].max(kc.max_deg[2]).to_radians(),
            ];
            let mut free_axes = 0u8;
            let mut free_axis = 0u8;
            for k in 0..3 {
                if (max_rad[k] - min_rad[k]) > 1e-3 {
                    free_axes += 1;
                    free_axis = k as u8;
                }
            }
            let kind = match free_axes {
                0 => JointKind::Fixed,
                1 => JointKind::Hinge {
                    axis: free_axis,
                    min_rad: min_rad[free_axis as usize],
                    max_rad: max_rad[free_axis as usize],
                },
                _ => JointKind::BallLimit {
                    primary_axis: solids[ci].primary_axis,
                    min_rad,
                    max_rad,
                },
            };
            let joint_friction =
                (kc.friction[0] + kc.friction[1] + kc.friction[2]) * (1.0 / 3.0);
            constraints.push(RagdollConstraintDef {
                parent_solid: pi,
                child_solid: ci,
                anchor_in_parent_bone,
                anchor_in_parent_com: sub3(anchor_in_parent_bone, solids[pi].com_local),
                anchor_in_child_com: mul3(solids[ci].com_local, -1.0),
                bind_q_parent_to_child: bind_q,
                kind,
                joint_friction,
            });
        }

        // Synthesize fallback constraints for any non-root solid that declared `parent` without a constraint block
        for ci in 1..solids.len() {
            if has_constraint[ci] {
                continue;
            }
            let parent_name = &solids_raw[ci].1.parent;
            let pi = solids_raw
                .iter()
                .position(|(_, ks, _)| ks.name.eq_ignore_ascii_case(parent_name))
                .unwrap_or(0);
            if pi == ci {
                continue;
            }
            solids[ci].parent_solid = pi as i8;
            let pb = solids[pi].bone_idx;
            let cb = solids[ci].bone_idx;
            let child_in_parent =
                mul_mat3x4(anim.pose_to_bone[pb], invert_rigid_3x4(anim.pose_to_bone[cb]));
            let anchor_in_parent_bone = [
                child_in_parent[0][3],
                child_in_parent[1][3],
                child_in_parent[2][3],
            ];
            let bind_q = mat3x4_to_quat(child_in_parent);
            constraints.push(RagdollConstraintDef {
                parent_solid: pi,
                child_solid: ci,
                anchor_in_parent_bone,
                anchor_in_parent_com: sub3(anchor_in_parent_bone, solids[pi].com_local),
                anchor_in_child_com: mul3(solids[ci].com_local, -1.0),
                bind_q_parent_to_child: bind_q,
                kind: JointKind::BallLimit {
                    primary_axis: solids[ci].primary_axis,
                    min_rad: [-0.6; 3],
                    max_rad: [0.6; 3],
                },
                joint_friction: 0.0,
            });
        }

        // Topologically sort constraints so every parent is always processed before its children
        // (guarantees exact single-pass `!allowStretch` parent-to-child propagation).
        let mut depth = vec![0u8; solids.len()];
        for _ in 0..solids.len() {
            let mut changed = false;
            for c in &constraints {
                let d = depth[c.parent_solid].saturating_add(1);
                if d > depth[c.child_solid] {
                    depth[c.child_solid] = d;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        constraints.sort_by_key(|c| (depth[c.child_solid], c.child_solid));

        // Populate self-collision bitmasks from `.phy` `collisionrules` (excluding direct parent-child pairs)
        if kv.self_collisions {
            if kv.collision_pairs.is_empty() {
                for i in 0..solids.len() {
                    for j in (i + 1)..solids.len() {
                        if solids[i].parent_solid != j as i8 && solids[j].parent_solid != i as i8 {
                            solids[i].self_collide_mask |= 1u32 << j;
                            solids[j].self_collide_mask |= 1u32 << i;
                        }
                    }
                }
            } else {
                for &(pa, pb) in &kv.collision_pairs {
                    if pa < phy_idx_to_compact.len() && pb < phy_idx_to_compact.len() {
                        let a = phy_idx_to_compact[pa];
                        let b = phy_idx_to_compact[pb];
                        if a >= 0 && b >= 0 && a != b {
                            let (au, bu) = (a as usize, b as usize);
                            if solids[au].parent_solid != b && solids[bu].parent_solid != a {
                                solids[au].self_collide_mask |= 1u32 << bu;
                                solids[bu].self_collide_mask |= 1u32 << au;
                            }
                        }
                    }
                }
            }
        }

        // Build MDL bone -> solid lookup & exact bind-pose local transforms for non-simulated bones
        let nb = anim.mesh_bones.len();
        let mut bone_to_solid = vec![-1i8; nb];
        for (si, s) in solids.iter().enumerate() {
            if s.bone_idx < nb {
                bone_to_solid[s.bone_idx] = si as i8;
            }
        }
        let mut nearest_solid_for_bone = vec![0u8; nb];
        for b in 0..nb {
            let mut cur = b as i32;
            let mut found = 0u8;
            for _ in 0..32 {
                if cur < 0 || (cur as usize) >= nb {
                    break;
                }
                let si = bone_to_solid[cur as usize];
                if si >= 0 {
                    found = si as u8;
                    break;
                }
                cur = anim.bone_parents[cur as usize] as i32;
            }
            nearest_solid_for_bone[b] = found;
        }
        let mut bind_local = Vec::with_capacity(nb);
        for b in 0..nb {
            let par = anim.bone_parents[b];
            if par >= 0 && (par as usize) < nb {
                bind_local.push(mul_mat3x4(
                    anim.pose_to_bone[par as usize],
                    invert_rigid_3x4(anim.pose_to_bone[b]),
                ));
            } else {
                bind_local.push(invert_rigid_3x4(anim.pose_to_bone[b]));
            }
        }

        let head_bone = anim.head_bone_idx;
        let hand_bones = [
            anim.bone_name_to_idx.get("bip_hand_R").copied(),
            anim.bone_name_to_idx.get("bip_hand_L").copied(),
        ];

        Some(Self {
            solids,
            constraints,
            total_mass,
            bone_to_solid,
            nearest_solid_for_bone,
            bind_local,
            head_bone,
            hand_bones,
            gib_specs: kv.breaks,
        })
    }
}

/// Fit 1 capsule (limbs/head/hands/feet) or 2 parallel capsules (flat wide pelvis/chest hulls)
/// from the solid's bone-local `.phy` convex hull vertices using 3x3 PCA.
fn fit_solid_proxy(
    verts: &[[f32; 3]],
    mc_ivp_hl: [f32; 3],
) -> ([f32; 3], [LocalCapsule; 2], u8, [f32; 3], u8) {
    let dummy = LocalCapsule {
        a_com: [0.0; 3],
        b_com: [0.0; 3],
        radius: 2.5,
    };
    if verts.is_empty() {
        return ([0.0; 3], [dummy, dummy], 1, [6.0, 6.0, 6.0], 0);
    }

    let mut bmin = [f32::MAX; 3];
    let mut bmax = [f32::MIN; 3];
    let mut mean = [0.0f32; 3];
    for &p in verts {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
            mean[k] += p[k];
        }
    }
    let inv_n = 1.0 / verts.len() as f32;
    mean = mul3(mean, inv_n);
    let box_extents = [
        (bmax[0] - bmin[0]).max(2.5),
        (bmax[1] - bmin[1]).max(2.5),
        (bmax[2] - bmin[2]).max(2.5),
    ];

    // Prefer IVP mass center if it sits cleanly inside the hull AABB; else use vertex mean.
    let com = if mc_ivp_hl[0] >= bmin[0] - 1.0
        && mc_ivp_hl[0] <= bmax[0] + 1.0
        && mc_ivp_hl[1] >= bmin[1] - 1.0
        && mc_ivp_hl[1] <= bmax[1] + 1.0
        && mc_ivp_hl[2] >= bmin[2] - 1.0
        && mc_ivp_hl[2] <= bmax[2] + 1.0
    {
        mc_ivp_hl
    } else {
        mean
    };

    let raw_axes = pca_axes_3x3(verts, mean);
    let mut axis_spans = [(0.0f32, 0.0f32, 0.0f32, [0.0f32; 3]); 3];
    for k in 0..3 {
        let ax = raw_axes[k];
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for &p in verts {
            let d = dot3(sub3(p, com), ax);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        axis_spans[k] = (hi - lo, lo, hi, ax);
    }
    axis_spans.sort_by(|a, b| b.0.total_cmp(&a.0));

    let (s0, lo0, hi0, e0) = axis_spans[0];
    let (s1, lo1, hi1, e1) = axis_spans[1];
    let (s2, lo2, hi2, e2) = axis_spans[2];
    let mid0 = 0.5 * (lo0 + hi0);
    let mid1 = 0.5 * (lo1 + hi1);
    let mid2 = 0.5 * (lo2 + hi2);
    let center_com = add3(add3(mul3(e0, mid0), mul3(e1, mid1)), mul3(e2, mid2));

    // Identify which local bone axis (X, Y, or Z) aligns best with longest PCA span `e0`
    let primary_axis = if e0[0].abs() >= e0[1].abs() && e0[0].abs() >= e0[2].abs() {
        0u8
    } else if e0[1].abs() >= e0[2].abs() {
        1u8
    } else {
        2u8
    };

    // Wide flat hulls (pelvis, chest, spine): use 2 parallel capsules so corpses lie flat cleanly!
    if s1 > 1.30 * s2 && s0 > 1.30 * s2 && s2 >= 2.0 {
        let r = (0.5 * s2).clamp(1.6, 6.5);
        let half0 = (0.5 * s0 - r).max(0.0);
        let half1 = (0.5 * s1 - r).max(0.5);
        let c_plus = add3(center_com, mul3(e1, half1));
        let c_minus = sub3(center_com, mul3(e1, half1));
        let cap0 = LocalCapsule {
            a_com: sub3(c_plus, mul3(e0, half0)),
            b_com: add3(c_plus, mul3(e0, half0)),
            radius: r,
        };
        let cap1 = LocalCapsule {
            a_com: sub3(c_minus, mul3(e0, half0)),
            b_com: add3(c_minus, mul3(e0, half0)),
            radius: r,
        };
        (com, [cap0, cap1], 2, box_extents, primary_axis)
    } else {
        let r = (0.25 * (s1 + s2)).clamp(1.5, 7.0);
        let half0 = (0.5 * s0 - r).max(0.0);
        let cap = LocalCapsule {
            a_com: sub3(center_com, mul3(e0, half0)),
            b_com: add3(center_com, mul3(e0, half0)),
            radius: r,
        };
        (com, [cap, dummy], 1, box_extents, primary_axis)
    }
}

// ============================================================================
// Rigid-Body XPBD Solver & Deterministic Trajectory Baker
// ============================================================================

/// Inputs for spawning and deterministically baking one `CTFRagdoll` trajectory.
pub struct RagdollSpawnParams<'a> {
    /// World-space `boneToWorld` matrices of all MDL bones at the death tick (`t = 0`).
    pub curr_bones_world: &'a [[[f32; 4]; 3]],
    /// Optional world-space `boneToWorld` matrices `bone_dt` seconds earlier (for exact
    /// Valve `RagdollApplyAnimationAsVelocity` linear + angular limb velocity inheritance).
    pub prev_bones_world: Option<&'a [[[f32; 4]; 3]]>,
    pub bone_dt: f32,
    /// Networked `m_vecRagdollVelocity` (fallback linear velocity when `prev_bones_world` is `None`).
    pub init_vel: [f32; 3],
    /// Networked `m_vecForce` (Source `kg * in / s` impulse vector).
    pub force: [f32; 3],
    /// Networked `m_nForceBone` (`-1` if unknown).
    pub force_bone: i16,
    /// `true` for Australium gold or mid-air Spy-cicle ice statues (`m_bFixedConstraints`).
    pub fixed_constraints: bool,
    /// Optional delay before locking constraints (Spy-cicle ice freeze mid-fall, `0.0` = immediate).
    pub freeze_after_s: f32,
    /// `true` when `DT_TFRagdoll::m_bOnGround` is set (prevents ramp-climbing `dz/dt` from
    /// vaulting grounded zero-force corpses airborne and damps planted-foot collapse momentum).
    pub on_ground: bool,
}

/// Compact baked deterministic ragdoll trajectory for O(1) playback, scrubbing, pause & reverse.
#[derive(Debug, Clone)]
pub struct BakedRagdoll {
    pub num_bodies: usize,
    /// Monotonically increasing timestamps (`0.0 ..= settled_age_s`) in seconds since death.
    pub times: Vec<f32>,
    /// Flat `[frame * num_bodies + solid]` `(bone_world_pos, bone_world_quat)`.
    pub poses: Vec<([f32; 3], [f32; 4])>,
    /// World-space pelvis position after settling (for fast culling & cached settled lighting).
    pub settled_pos: [f32; 3],
    /// Approximate bounding radius of the settled ragdoll.
    pub bound_radius: f32,
}

#[derive(Clone, Copy)]
struct BodyState {
    x: [f32; 3],
    q: [f32; 4],
    prev_x: [f32; 3],
    prev_q: [f32; 4],
    v: [f32; 3],
    w: [f32; 3],
    inv_m: f32,
    inv_i_local: [f32; 3],
}

#[derive(Clone, Copy)]
struct ActiveContact {
    body_idx: usize,
    r_local: [f32; 3],
    normal: [f32; 3],
    lambda_n: f32,
    pre_vn: f32,
}

impl BodyState {
    #[inline(always)]
    fn inv_inertia_mul(&self, u_world: [f32; 3]) -> [f32; 3] {
        let u_loc = q_rot(q_conj(self.q), u_world);
        let res_loc = [
            u_loc[0] * self.inv_i_local[0],
            u_loc[1] * self.inv_i_local[1],
            u_loc[2] * self.inv_i_local[2],
        ];
        q_rot(self.q, res_loc)
    }

    #[inline(always)]
    fn bone_origin_world(&self, com_local: [f32; 3]) -> [f32; 3] {
        sub3(self.x, q_rot(self.q, com_local))
    }
}

/// Deterministically bake a ragdoll's full physical fall/launch until sleep (or `MAX_SIM_SECS`).
pub fn bake_ragdoll(
    rig: &RagdollRig,
    bsp: &BspTree,
    params: &RagdollSpawnParams<'_>,
) -> BakedRagdoll {
    let n = rig.solids.len().min(MAX_RAGDOLL_BODIES);
    let mut bodies = [BodyState {
        x: [0.0; 3],
        q: [0.0, 0.0, 0.0, 1.0],
        prev_x: [0.0; 3],
        prev_q: [0.0, 0.0, 0.0, 1.0],
        v: [0.0; 3],
        w: [0.0; 3],
        inv_m: 0.1,
        inv_i_local: [0.01; 3],
    }; MAX_RAGDOLL_BODIES];

    // 1. Initialize each body at the victim's exact death-frame bone pose & velocity
    let mut base_v = params.init_vel;
    let base_v_len = len3(base_v);
    if base_v_len > MAX_LIN_VEL {
        base_v = mul3(base_v, MAX_LIN_VEL / base_v_len);
    }

    for i in 0..n {
        let s = &rig.solids[i];
        let bm = params
            .curr_bones_world
            .get(s.bone_idx)
            .copied()
            .unwrap_or([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]);
        let q = mat3x4_to_quat(bm);
        let bone_pos = [bm[0][3], bm[1][3], bm[2][3]];
        let com_w = add3(bone_pos, q_rot(q, s.com_local));

        let (mut v, mut w) = (base_v, [0.0; 3]);
        if let Some(prev_bones) = params.prev_bones_world {
            if params.bone_dt > 1e-4 {
                if let Some(&pbm) = prev_bones.get(s.bone_idx) {
                    let pq = mat3x4_to_quat(pbm);
                    let p_bone_pos = [pbm[0][3], pbm[1][3], pbm[2][3]];
                    let p_com_w = add3(p_bone_pos, q_rot(pq, s.com_local));
                    let dv = mul3(sub3(com_w, p_com_w), 1.0 / params.bone_dt);
                    // Guard against respawn/teleport discontinuities in the previous sample
                    if len3_sq(dv) < (MAX_LIN_VEL * MAX_LIN_VEL) {
                        v = dv;
                        let dq = q_mul(q, q_conj(pq));
                        let dw = mul3(q_to_rot_vec(dq), 1.0 / params.bone_dt);
                        let dw_len = len3(dw);
                        w = if dw_len > 15.0 {
                            mul3(dw, 15.0 / dw_len)
                        } else {
                            dw
                        };
                    }
                }
            }
        }

        // Grounded zero-force deaths (afterburn, bleed, Dead Ringer feign on ramps/floors):
        // never let slope-climbing `dz/dt` from `prev_bones -> curr_bones` vault a grounded body
        // into free flight, and match Havok's planted-foot collapse damping so corpses skid
        // naturally along the ground instead of sailing airborne across the room.
        if params.on_ground && len3_sq(params.force) < 1e-4 {
            let max_vz = params.init_vel[2].clamp(-80.0, 12.0);
            if v[2] > max_vz {
                v[2] = max_vz;
            }
            v[0] *= 0.48;
            v[1] *= 0.48;
        }

        // Statue ragdolls (`m_bFixedConstraints`) behave as solid heavy statues
        let inv_m = if params.fixed_constraints {
            s.inv_mass * 0.25
        } else {
            s.inv_mass
        };
        let inv_i_local = if params.fixed_constraints {
            mul3(s.inv_inertia_local, 0.25)
        } else {
            s.inv_inertia_local
        };

        bodies[i] = BodyState {
            x: com_w,
            q,
            prev_x: com_w,
            prev_q: q,
            v,
            w,
            inv_m,
            inv_i_local,
        };
    }

    // 2. Apply Source `m_vecForce` impulse matching `RagdollCreate` (`ragdoll_shared.cpp:422-449`)
    //    Source `m_vecForce` is in `kg * in / s`, so `dv = force / mass_kg`!
    let force_len = len3(params.force);
    if force_len > 1e-2 {
        // Clamp extreme modded/kart forces so ragdolls launch dramatically without NaN/orbiting
        let max_force = rig.total_mass * 1400.0;
        let force = if force_len > max_force {
            mul3(params.force, max_force / force_len)
        } else {
            params.force
        };

        // Map `m_nForceBone` -> physics solid index (`None` for diffuse blast kills with `force_bone < 0`)
        let hit_solid_opt = if params.force_bone >= 0
            && (params.force_bone as usize) < rig.nearest_solid_for_bone.len()
        {
            Some((rig.nearest_solid_for_bone[params.force_bone as usize] as usize).min(n - 1))
        } else {
            None
        };

        if let Some(force_solid) = hit_solid_opt {
            // Focal hit (bullet / headshot / melee): half the impulse hits `force_solid` directly for
            // snappy limb whip, and the other half distributes proportionally across the body so total
            // center-of-mass momentum matches Valve's `ImpulseScale` (`~1.0 * force`).
            let force_pos = bodies[force_solid].x;
            let hit_mass = rig.solids[force_solid].raw_mass.max(rig.total_mass * 0.14);
            let hit_dv = mul3(force, 0.55 / hit_mass);
            let hit_dv_l = len3(hit_dv);
            let hit_dv_clamped = if hit_dv_l > 850.0 {
                mul3(hit_dv, 850.0 / hit_dv_l)
            } else {
                hit_dv
            };
            bodies[force_solid].v = add3(bodies[force_solid].v, hit_dv_clamped);

            for i in 0..n {
                if i == force_solid {
                    continue;
                }
                let scale = 0.55 * (rig.solids[i].raw_mass / rig.total_mass);
                let f_i = mul3(force, scale);
                let dv_i = mul3(f_i, bodies[i].inv_m);
                bodies[i].v = add3(bodies[i].v, dv_i);
                let r = sub3(force_pos, bodies[i].x);
                let torque_imp = mul3(cross3(r, f_i), 0.35);
                bodies[i].w = add3(bodies[i].w, bodies[i].inv_inertia_mul(torque_imp));
            }
        } else {
            // Diffuse blast / unset `m_nForceBone`: distribute `1.0 * force` proportionally across all
            // solids with torque around the pelvis so blast kills tumble naturally at exact Source speeds.
            let force_pos = bodies[0].x;
            for i in 0..n {
                let scale = rig.solids[i].raw_mass / rig.total_mass;
                let f_i = mul3(force, scale);
                let dv_i = mul3(f_i, bodies[i].inv_m);
                bodies[i].v = add3(bodies[i].v, dv_i);
                let r = sub3(force_pos, bodies[i].x);
                let torque_imp = mul3(cross3(r, f_i), 0.30);
                bodies[i].w = add3(bodies[i].w, bodies[i].inv_inertia_mul(torque_imp));
            }
        }

        for b in &mut bodies[..n] {
            let vl = len3(b.v);
            if vl > MAX_LIN_VEL {
                b.v = mul3(b.v, MAX_LIN_VEL / vl);
            }
            let wl = len3(b.w);
            if wl > MAX_ANG_VEL {
                b.w = mul3(b.w, MAX_ANG_VEL / wl);
            }
        }
    }

    // Record initial relative orientations for `fixed_constraints` (gold / ice statues!)
    let mut locked_rel_q = [[0.0f32, 0.0, 0.0, 1.0]; MAX_RAGDOLL_BODIES];
    let capture_locked_rel = |bodies: &[BodyState], locked: &mut [[f32; 4]]| {
        for (ci, c) in rig.constraints.iter().enumerate() {
            if ci < locked.len() {
                let q_ref = q_mul(bodies[c.parent_solid].q, c.bind_q_parent_to_child);
                let mut q_rel = q_mul(q_conj(q_ref), bodies[c.child_solid].q);
                if q_rel[3] < 0.0 {
                    q_rel = [-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3]];
                }
                locked[ci] = q_norm(q_rel);
            }
        }
    };
    let mut is_locked = params.fixed_constraints;
    if is_locked {
        capture_locked_rel(&bodies[..n], &mut locked_rel_q);
    }

    // 3. Zero-velocity spawn depenetration (3 passes) so corpses spawned flush against a wall,
    //    stair, or floor resolve initial overlap cleanly without an artificial depenetration kick!
    let mut world_contacts: Vec<WorldContact> = Vec::with_capacity(32);
    let mut active_contacts: Vec<ActiveContact> = Vec::with_capacity(64);
    let mut bsp_scratch = BspCapsuleScratch::default();
    for _ in 0..3 {
        let mut any_hit = false;
        for i in 0..n {
            world_contacts.clear();
            gather_body_world_contacts(&rig.solids[i], &bodies[i], bsp, &mut bsp_scratch, &mut world_contacts);
            for wc in &world_contacts {
                if wc.depth > 0.01 {
                    any_hit = true;
                    let push = wc.depth.min(6.0);
                    let r = sub3(wc.seg_point, bodies[i].x);
                    let r_x_n = cross3(r, wc.normal);
                    let w_ang = dot3(r_x_n, bodies[i].inv_inertia_mul(r_x_n));
                    let w_tot = bodies[i].inv_m + w_ang;
                    if w_tot > 1e-8 {
                        let lam = push / w_tot;
                        let p_imp = mul3(wc.normal, lam);
                        bodies[i].x = add3(bodies[i].x, mul3(p_imp, bodies[i].inv_m));
                        let dq = bodies[i].inv_inertia_mul(cross3(r, p_imp));
                        bodies[i].q = q_apply_world_delta(bodies[i].q, dq);
                    }
                }
            }
        }
        if !any_hit {
            break;
        }
        for c in &rig.constraints {
            solve_ball_socket(&mut bodies, c, 0.0);
        }
    }

    // 4. Keyframe storage — frame 0 is exact death pose!
    let mut times: Vec<f32> = Vec::with_capacity(140);
    let mut poses: Vec<([f32; 3], [f32; 4])> = Vec::with_capacity(140 * n);
    let mut push_keyframe = |t_s: f32, bodies: &[BodyState]| {
        times.push(t_s);
        // Compute `!allowStretch` bone origins in topological parent-first order
        let mut bone_pos = [[0.0f32; 3]; MAX_RAGDOLL_BODIES];
        let mut bone_q = [[0.0f32, 0.0, 0.0, 1.0]; MAX_RAGDOLL_BODIES];
        for i in 0..n {
            bone_pos[i] = bodies[i].bone_origin_world(rig.solids[i].com_local);
            bone_q[i] = bodies[i].q;
        }
        for c in &rig.constraints {
            let p_pos = bone_pos[c.parent_solid];
            let p_q = bone_q[c.parent_solid];
            bone_pos[c.child_solid] = add3(p_pos, q_rot(p_q, c.anchor_in_parent_bone));
        }
        for i in 0..n {
            poses.push((bone_pos[i], bone_q[i]));
        }
    };
    push_keyframe(0.0, &bodies[..n]);

    // 5. Sub-stepped Rigid-Body XPBD Simulation Loop
    let h = SIM_DT / XPBD_SUBSTEPS as f32;
    let inv_h = 1.0 / h;
    let max_ticks = (MAX_SIM_SECS / SIM_DT).round() as usize;
    let restitution = if params.fixed_constraints { 0.20 } else { 0.08 };
    let mu_static = 0.80f32;
    let mu_dyn = 0.65f32;

    // Precompute constant per-solid & per-joint exponential damping factors once (eliminates ~85K `exp()` calls!)
    let mut lin_damp_tbl = [1.0f32; MAX_RAGDOLL_BODIES];
    let mut rot_damp_tbl = [1.0f32; MAX_RAGDOLL_BODIES];
    for i in 0..n {
        let s = &rig.solids[i];
        lin_damp_tbl[i] = (-(s.damping + 0.15) * h).exp();
        rot_damp_tbl[i] = (-(s.rotdamping * 0.25 + 0.85) * h).exp();
    }
    let mut joint_damp_frac = [0.0f32; MAX_RAGDOLL_BODIES];
    for (ci, c) in rig.constraints.iter().enumerate() {
        if ci < joint_damp_frac.len() {
            let damp_rate = (3.5 + rig.solids[c.child_solid].rotdamping * 0.4 + c.joint_friction * 0.25)
                .min(28.0);
            joint_damp_frac[ci] = 1.0 - (-damp_rate * h).exp();
        }
    }

    let mut sleep_secs = 0.0f32;
    let mut sim_t = 0.0f32;

    for tick in 1..=max_ticks {
        // Support delayed Spy-cicle ice freezing mid-fall
        if !is_locked && params.freeze_after_s > 0.0 && sim_t >= params.freeze_after_s {
            is_locked = true;
            capture_locked_rel(&bodies[..n], &mut locked_rel_q);
        }

        for _sub in 0..XPBD_SUBSTEPS {
            // (a) Predict positions & orientations
            for i in 0..n {
                let s = &rig.solids[i];
                let b = &mut bodies[i];
                b.prev_x = b.x;
                b.prev_q = b.q;
                b.v[2] += GRAVITY_Z * h;
                // Exponential air/rotational damping matching `.phy` `damping` / `rotdamping`
                b.v = mul3(b.v, lin_damp_tbl[i]);
                b.w = mul3(b.w, rot_damp_tbl[i]);
                b.x = add3(b.x, mul3(b.v, h));
                b.q = q_apply_world_delta(b.q, mul3(b.w, h));

                // Anti-tunneling wall guard for high-velocity blasts (> 2.5 in/substep)
                let step_d2 = len3_sq(sub3(b.x, b.prev_x));
                if step_d2 > 6.25 {
                    if let Some((frac, hn)) = bsp.trace_brush_ray(b.prev_x, b.x) {
                        if frac > 0.001 && frac < 1.0 {
                            let r_guard = s.capsules[0].radius.min(3.0);
                            let hit = add3(b.prev_x, mul3(sub3(b.x, b.prev_x), frac));
                            b.x = add3(hit, mul3(hn, r_guard));
                        }
                    }
                }
            }

            // (b) World contacts + positional penetration & static Coulomb friction
            active_contacts.clear();
            for i in 0..n {
                world_contacts.clear();
                gather_body_world_contacts(&rig.solids[i], &bodies[i], bsp, &mut bsp_scratch, &mut world_contacts);
                for wc in &world_contacts {
                    if wc.depth <= 1e-4 {
                        continue;
                    }
                    let b = &mut bodies[i];
                    let r = sub3(wc.seg_point, b.x);
                    let r_local = q_rot(q_conj(b.q), r);
                    let v_pt_pre = add3(b.v, cross3(b.w, r));
                    let pre_vn = dot3(v_pt_pre, wc.normal);

                    let r_x_n = cross3(r, wc.normal);
                    let w_n = b.inv_m + dot3(r_x_n, b.inv_inertia_mul(r_x_n));
                    if w_n <= 1e-8 {
                        continue;
                    }
                    let lam_n = wc.depth / w_n;
                    let p_n = mul3(wc.normal, lam_n);
                    b.x = add3(b.x, mul3(p_n, b.inv_m));
                    b.q = q_apply_world_delta(b.q, b.inv_inertia_mul(cross3(r, p_n)));

                    // Static friction on contact point displacement (Müller et al. Eq. 26-28)
                    let r_now = q_rot(b.q, r_local);
                    let p_cur = add3(b.x, r_now);
                    let p_prev = add3(b.prev_x, q_rot(b.prev_q, r_local));
                    let dp = sub3(p_cur, p_prev);
                    let dp_t = sub3(dp, mul3(wc.normal, dot3(dp, wc.normal)));
                    let slip = len3(dp_t);
                    if slip > 1e-5 {
                        let t_dir = mul3(dp_t, 1.0 / slip);
                        let r_x_t = cross3(r_now, t_dir);
                        let w_t = b.inv_m + dot3(r_x_t, b.inv_inertia_mul(r_x_t));
                        if w_t > 1e-8 {
                            let lam_t = slip / w_t;
                            let max_static = mu_static * lam_n;
                            let applied_t = if lam_t <= max_static {
                                lam_t
                            } else {
                                (mu_dyn * lam_n).min(lam_t)
                            };
                            let p_t = mul3(t_dir, -applied_t);
                            b.x = add3(b.x, mul3(p_t, b.inv_m));
                            b.q = q_apply_world_delta(b.q, b.inv_inertia_mul(cross3(r_now, p_t)));
                        }
                    }

                    if active_contacts.len() < 128 {
                        active_contacts.push(ActiveContact {
                            body_idx: i,
                            r_local,
                            normal: wc.normal,
                            lambda_n: lam_n,
                            pre_vn,
                        });
                    }
                }
            }

            // (c) Self-collision pairs from `.phy` `collisionrules`
            for i in 0..n {
                let mut mask = rig.solids[i].self_collide_mask >> (i + 1);
                let mut j = i + 1;
                while mask != 0 && j < n {
                    if (mask & 1) != 0 {
                        solve_self_collision(&mut bodies, &rig.solids[i], &rig.solids[j], i, j);
                    }
                    mask >>= 1;
                    j += 1;
                }
            }

            // (d) Articulated joint constraints (forward + reverse Gauss-Seidel pass for zero stretch!)
            for (ci, c) in rig.constraints.iter().enumerate() {
                solve_ball_socket(&mut bodies, c, 0.0);
                solve_angular_limit(&mut bodies, c, is_locked, locked_rel_q[ci]);
            }
            for (ci, c) in rig.constraints.iter().enumerate().rev() {
                solve_ball_socket(&mut bodies, c, 0.0);
                solve_angular_limit(&mut bodies, c, is_locked, locked_rel_q[ci]);
            }

            // (e) Derive post-solve velocities from position/orientation deltas (XPBD §3.5)
            for b in &mut bodies[..n] {
                let v_pre_speed = len3(b.v);
                let mut v_new = mul3(sub3(b.x, b.prev_x), inv_h);
                let vn_len = len3(v_new);
                // Prevent deep single-substep contact depenetration from injecting artificial speed
                let v_cap = (v_pre_speed + 180.0).min(MAX_LIN_VEL);
                if vn_len > v_cap && vn_len > 1e-4 {
                    v_new = mul3(v_new, v_cap / vn_len);
                }
                b.v = v_new;

                let dq = q_mul(b.q, q_conj(b.prev_q));
                let mut w_new = mul3(q_to_rot_vec(dq), inv_h);
                let wn_len = len3(w_new);
                if wn_len > MAX_ANG_VEL {
                    w_new = mul3(w_new, MAX_ANG_VEL / wn_len);
                }
                b.w = w_new;
            }

            // (f) Contact velocity pass: restitution & dynamic Coulomb sliding friction
            for ac in &active_contacts {
                let b = &mut bodies[ac.body_idx];
                let r = q_rot(b.q, ac.r_local);
                let v_pt = add3(b.v, cross3(b.w, r));
                let vn = dot3(v_pt, ac.normal);

                // Restitution only above bounce threshold (prevents resting micro-jitter!)
                let target_vn = if ac.pre_vn < -45.0 {
                    -restitution * ac.pre_vn
                } else {
                    0.0
                };
                if vn < target_vn {
                    let r_x_n = cross3(r, ac.normal);
                    let w_n = b.inv_m + dot3(r_x_n, b.inv_inertia_mul(r_x_n));
                    if w_n > 1e-8 {
                        let j_n = (target_vn - vn) / w_n;
                        let imp = mul3(ac.normal, j_n);
                        b.v = add3(b.v, mul3(imp, b.inv_m));
                        b.w = add3(b.w, b.inv_inertia_mul(cross3(r, imp)));
                    }
                }

                // Dynamic tangential friction
                let v_pt2 = add3(b.v, cross3(b.w, r));
                let vt = sub3(v_pt2, mul3(ac.normal, dot3(v_pt2, ac.normal)));
                let vt_len = len3(vt);
                if vt_len > 1e-4 {
                    let t_dir = mul3(vt, 1.0 / vt_len);
                    let r_x_t = cross3(r, t_dir);
                    let w_t = b.inv_m + dot3(r_x_t, b.inv_inertia_mul(r_x_t));
                    if w_t > 1e-8 {
                        let j_stop = vt_len / w_t;
                        let j_max = mu_dyn * ac.lambda_n * inv_h;
                        let j_t = j_stop.min(j_max);
                        let imp = mul3(t_dir, -j_t);
                        b.v = add3(b.v, mul3(imp, b.inv_m));
                        b.w = add3(b.w, b.inv_inertia_mul(cross3(r, imp)));
                    }
                }
            }

            // (g) Inter-body joint angular damping (gives heavy, authentic Source limb feel)
            for (ci, c) in rig.constraints.iter().enumerate() {
                let p = c.parent_solid;
                let ch = c.child_solid;
                let w_rel = sub3(bodies[ch].w, bodies[p].w);
                let rel_len = len3(w_rel);
                if rel_len > 1e-4 {
                    let frac = if ci < joint_damp_frac.len() {
                        joint_damp_frac[ci]
                    } else {
                        let damp_rate = (3.5 + rig.solids[ch].rotdamping * 0.4 + c.joint_friction * 0.25)
                            .min(28.0);
                        1.0 - (-damp_rate * h).exp()
                    };
                    let u = mul3(w_rel, 1.0 / rel_len);
                    let wp = dot3(u, bodies[p].inv_inertia_mul(u));
                    let wc = dot3(u, bodies[ch].inv_inertia_mul(u));
                    if wp + wc > 1e-8 {
                        let j = (rel_len * frac) / (wp + wc);
                        let imp = mul3(u, j);
                        let dp = bodies[p].inv_inertia_mul(imp);
                        let dc = bodies[ch].inv_inertia_mul(imp);
                        bodies[p].w = add3(bodies[p].w, dp);
                        bodies[ch].w = sub3(bodies[ch].w, dc);
                    }
                }
            }
        }

        sim_t = tick as f32 * SIM_DT;

        // Sleep check
        let mut max_v2 = 0.0f32;
        let mut max_w2 = 0.0f32;
        for b in &bodies[..n] {
            max_v2 = max_v2.max(len3_sq(b.v));
            max_w2 = max_w2.max(len3_sq(b.w));
        }
        if max_v2 < (3.5 * 3.5) && max_w2 < (0.30 * 0.30) {
            sleep_secs += SIM_DT;
        } else {
            sleep_secs = 0.0;
        }

        let sleeping = sleep_secs >= 0.32;
        // Record every tick during first 0.75 s (crisp launch/impact) and every 2 ticks after
        let record = tick <= 50 || (tick & 1) == 0 || sleeping || tick == max_ticks;
        if record {
            push_keyframe(sim_t, &bodies[..n]);
        }
        if sleeping {
            break;
        }
    }

    // Compute settled center & bounding radius from the final keyframe
    let last_base = poses.len().saturating_sub(n);
    let settled_pos = poses.get(last_base).map(|p| p.0).unwrap_or([0.0; 3]);
    let mut max_r2 = 36.0f32 * 36.0;
    for &(bp, _) in &poses[last_base..] {
        let d2 = len3_sq(sub3(bp, settled_pos));
        if d2 > max_r2 {
            max_r2 = d2;
        }
    }
    let bound_radius = (max_r2.sqrt() + 24.0).clamp(48.0, 160.0);

    BakedRagdoll {
        num_bodies: n,
        times,
        poses,
        settled_pos,
        bound_radius,
    }
}

#[inline]
fn gather_body_world_contacts(
    solid: &RagdollSolidDef,
    body: &BodyState,
    bsp: &BspTree,
    scratch: &mut BspCapsuleScratch,
    out: &mut Vec<WorldContact>,
) {
    for ci in 0..(solid.capsule_count as usize) {
        let cap = solid.capsules[ci];
        let a_w = add3(body.x, q_rot(body.q, cap.a_com));
        let b_w = add3(body.x, q_rot(body.q, cap.b_com));
        bsp.query_capsule_contacts_with_scratch(a_w, b_w, cap.radius, scratch, out);
    }
}

#[inline]
fn solve_ball_socket(bodies: &mut [BodyState], c: &RagdollConstraintDef, alpha_tilde: f32) {
    let p = c.parent_solid;
    let ch = c.child_solid;
    let r_p = q_rot(bodies[p].q, c.anchor_in_parent_com);
    let r_c = q_rot(bodies[ch].q, c.anchor_in_child_com);
    let p_p = add3(bodies[p].x, r_p);
    let p_c = add3(bodies[ch].x, r_c);
    let err = sub3(p_c, p_p);
    let d = len3(err);
    if d < 1e-5 {
        return;
    }
    let n = mul3(err, 1.0 / d);
    let rp_x_n = cross3(r_p, n);
    let rc_x_n = cross3(r_c, n);
    let w_p = bodies[p].inv_m + dot3(rp_x_n, bodies[p].inv_inertia_mul(rp_x_n));
    let w_c = bodies[ch].inv_m + dot3(rc_x_n, bodies[ch].inv_inertia_mul(rc_x_n));
    let denom = w_p + w_c + alpha_tilde;
    if denom <= 1e-8 {
        return;
    }
    let lam = d / denom;
    let imp = mul3(n, lam);
    // Pull parent anchor toward child (+imp) and child anchor toward parent (-imp)
    bodies[p].x = add3(bodies[p].x, mul3(imp, bodies[p].inv_m));
    let dqp = bodies[p].inv_inertia_mul(cross3(r_p, imp));
    bodies[p].q = q_apply_world_delta(bodies[p].q, dqp);

    bodies[ch].x = sub3(bodies[ch].x, mul3(imp, bodies[ch].inv_m));
    let dqc = bodies[ch].inv_inertia_mul(cross3(r_c, mul3(imp, -1.0)));
    bodies[ch].q = q_apply_world_delta(bodies[ch].q, dqc);
}

#[inline]
fn apply_angular_correction(
    bodies: &mut [BodyState],
    p: usize,
    ch: usize,
    dtheta_world: [f32; 3],
) {
    let theta = len3(dtheta_world);
    if theta < 1e-5 {
        return;
    }
    let u = mul3(dtheta_world, 1.0 / theta);
    let w_p = dot3(u, bodies[p].inv_inertia_mul(u));
    let w_c = dot3(u, bodies[ch].inv_inertia_mul(u));
    if w_p + w_c <= 1e-8 {
        return;
    }
    let lam = theta / (w_p + w_c);
    let imp = mul3(u, lam);
    // Rotate child by `+dtheta` and parent by `-dtheta`
    let dp = bodies[p].inv_inertia_mul(mul3(imp, -1.0));
    let dc = bodies[ch].inv_inertia_mul(imp);
    bodies[p].q = q_apply_world_delta(bodies[p].q, dp);
    bodies[ch].q = q_apply_world_delta(bodies[ch].q, dc);
}

#[inline]
fn solve_angular_limit(
    bodies: &mut [BodyState],
    c: &RagdollConstraintDef,
    force_fixed: bool,
    locked_rel_q: [f32; 4],
) {
    let p = c.parent_solid;
    let ch = c.child_solid;
    let q_ref = q_mul(bodies[p].q, c.bind_q_parent_to_child);

    if force_fixed || matches!(c.kind, JointKind::Fixed) {
        let q_target_world = if force_fixed {
            q_mul(q_ref, locked_rel_q)
        } else {
            q_ref
        };
        let q_err = q_mul(q_target_world, q_conj(bodies[ch].q));
        let d_world = q_to_rot_vec(q_err);
        apply_angular_correction(bodies, p, ch, d_world);
        return;
    }

    match c.kind {
        JointKind::Fixed => {}
        JointKind::Hinge {
            axis,
            min_rad,
            max_rad,
        } => {
            let a_loc = match axis {
                0 => [1.0, 0.0, 0.0],
                1 => [0.0, 1.0, 0.0],
                _ => [0.0, 0.0, 1.0],
            };
            // Step 1: Align child hinge axis with parent's reference hinge axis
            let a_p = q_rot(q_ref, a_loc);
            let a_c = q_rot(bodies[ch].q, a_loc);
            let cr = cross3(a_c, a_p);
            let sin_a = len3(cr);
            let cos_a = dot3(a_c, a_p);
            if sin_a > 1e-5 {
                let phi = sin_a.atan2(cos_a);
                let align_vec = mul3(cr, phi / sin_a);
                apply_angular_correction(bodies, p, ch, align_vec);
            } else if cos_a < 0.0 {
                let perp = if a_p[0].abs() < 0.8 {
                    cross3(a_p, [1.0, 0.0, 0.0])
                } else {
                    cross3(a_p, [0.0, 1.0, 0.0])
                };
                let pl = len3(perp).max(1e-6);
                apply_angular_correction(bodies, p, ch, mul3(perp, std::f32::consts::PI / pl));
            }

            // Step 2: Clamp signed hinge rotation angle to `[min_rad, max_rad]`
            let q_ref2 = q_mul(bodies[p].q, c.bind_q_parent_to_child);
            let mut q_rel = q_mul(q_conj(q_ref2), bodies[ch].q);
            if q_rel[3] < 0.0 {
                q_rel = [-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3]];
            }
            let theta = 2.0 * dot3([q_rel[0], q_rel[1], q_rel[2]], a_loc).atan2(q_rel[3]);
            if theta < min_rad {
                let a_w = q_rot(q_ref2, a_loc);
                apply_angular_correction(bodies, p, ch, mul3(a_w, min_rad - theta));
            } else if theta > max_rad {
                let a_w = q_rot(q_ref2, a_loc);
                apply_angular_correction(bodies, p, ch, mul3(a_w, max_rad - theta));
            }
        }
        JointKind::BallLimit {
            primary_axis,
            min_rad,
            max_rad,
        } => {
            let mut q_rel = q_mul(q_conj(q_ref), bodies[ch].q);
            if q_rel[3] < 0.0 {
                q_rel = [-q_rel[0], -q_rel[1], -q_rel[2], -q_rel[3]];
            }
            let a0_idx = primary_axis as usize;
            let a0 = match primary_axis {
                0 => [1.0, 0.0, 0.0],
                1 => [0.0, 1.0, 0.0],
                _ => [0.0, 0.0, 1.0],
            };
            // Swing-twist decomposition: `q_rel = q_swing * q_twist` (zero gimbal lock!)
            let twist_comp = q_rel[a0_idx];
            let mut q_twist = [0.0f32; 4];
            q_twist[a0_idx] = twist_comp;
            q_twist[3] = q_rel[3];
            q_twist = q_norm(q_twist);
            let twist_ang = 2.0 * q_twist[a0_idx].atan2(q_twist[3]);
            let twist_clamped = twist_ang.clamp(min_rad[a0_idx], max_rad[a0_idx]);

            let q_swing = q_mul(q_rel, q_conj(q_twist));
            let swing_v = q_to_rot_vec(q_swing);
            let mut swing_clamped = swing_v;
            let mut violated = (twist_clamped - twist_ang).abs() > 1e-4;
            for k in 0..3 {
                if k == a0_idx {
                    swing_clamped[k] = 0.0;
                    continue;
                }
                let cl = swing_v[k].clamp(min_rad[k], max_rad[k]);
                if (cl - swing_v[k]).abs() > 1e-4 {
                    violated = true;
                }
                swing_clamped[k] = cl;
            }
            if !violated {
                return;
            }
            let q_sw_clamped = q_from_rot_vec(swing_clamped);
            let q_tw_clamped = q_from_rot_vec(mul3(a0, twist_clamped));
            let q_clamped = q_mul(q_sw_clamped, q_tw_clamped);
            // Correction rotation in `q_ref` frame taking `q_rel -> q_clamped`: `q_corr = q_clamped * conj(q_rel)`
            let q_corr = q_mul(q_clamped, q_conj(q_rel));
            let d_local = q_to_rot_vec(q_corr);
            let d_world = q_rot(q_ref, d_local);
            apply_angular_correction(bodies, p, ch, d_world);
        }
    }
}

#[inline]
fn solve_self_collision(
    bodies: &mut [BodyState],
    sa: &RagdollSolidDef,
    sb: &RagdollSolidDef,
    ia: usize,
    ib: usize,
) {
    // Only test primary capsule for fast self-collision separation
    let ca = sa.capsules[0];
    let cb = sb.capsules[0];
    let a0 = add3(bodies[ia].x, q_rot(bodies[ia].q, ca.a_com));
    let a1 = add3(bodies[ia].x, q_rot(bodies[ia].q, ca.b_com));
    let b0 = add3(bodies[ib].x, q_rot(bodies[ib].q, cb.a_com));
    let b1 = add3(bodies[ib].x, q_rot(bodies[ib].q, cb.b_com));
    let r_sum = (ca.radius + cb.radius) * 0.85;
    let (pa, pb) = closest_seg_seg(a0, a1, b0, b1);
    let diff = sub3(pa, pb);
    let d2 = len3_sq(diff);
    if d2 >= r_sum * r_sum || d2 < 1e-8 {
        return;
    }
    let d = d2.sqrt();
    let n = mul3(diff, 1.0 / d);
    let pen = r_sum - d;
    let ra = sub3(pa, bodies[ia].x);
    let rb = sub3(pb, bodies[ib].x);
    let ra_x_n = cross3(ra, n);
    let rb_x_n = cross3(rb, n);
    let wa = bodies[ia].inv_m + dot3(ra_x_n, bodies[ia].inv_inertia_mul(ra_x_n));
    let wb = bodies[ib].inv_m + dot3(rb_x_n, bodies[ib].inv_inertia_mul(rb_x_n));
    if wa + wb <= 1e-8 {
        return;
    }
    // Slight compliance (0.5x push) keeps self-collisions soft and prevents fighting joint limits
    let lam = (pen * 0.5) / (wa + wb);
    let imp = mul3(n, lam);
    bodies[ia].x = add3(bodies[ia].x, mul3(imp, bodies[ia].inv_m));
    let dqa = bodies[ia].inv_inertia_mul(cross3(ra, imp));
    bodies[ia].q = q_apply_world_delta(bodies[ia].q, dqa);

    bodies[ib].x = sub3(bodies[ib].x, mul3(imp, bodies[ib].inv_m));
    let dqb = bodies[ib].inv_inertia_mul(cross3(rb, mul3(imp, -1.0)));
    bodies[ib].q = q_apply_world_delta(bodies[ib].q, dqb);
}

// ============================================================================
// Runtime Keyframe Sampling & Full Skeleton Reconstruction
// ============================================================================

impl BakedRagdoll {
    /// Sample the ragdoll at arbitrary continuous `age_s >= 0.0` (O(log F)), reconstruct all
    /// simulated + non-simulated MDL bones in root-relative space (for exact float32 precision
    /// & `bonemerge_onto_skeleton_mapped` compatibility), and append GPU skinning matrices.
    ///
    /// Returns `(root_world_pos, bone_offset)` (`bone_offset == u32::MAX` if `out_gpu_mats` is full).
    pub fn sample_skeleton(
        &self,
        rig: &RagdollRig,
        anim: &ClassAnimSet,
        age_s: f32,
        head_scale: f32,
        hand_scale: f32,
        max_gpu_bones: usize,
        out_local_globals: &mut Vec<[[f32; 4]; 3]>,
        out_gpu_mats: &mut Vec<[[f32; 4]; 3]>,
    ) -> ([f32; 3], u32) {
        let nb = anim.mesh_bones.len();
        let n = self.num_bodies.min(rig.solids.len()).min(MAX_RAGDOLL_BODIES);
        if self.times.is_empty() || n == 0 || nb == 0 {
            return (self.settled_pos, u32::MAX);
        }

        // Binary-search keyframe interval
        let (f0, f1, alpha) = if age_s <= self.times[0] || self.times.len() == 1 {
            (0usize, 0usize, 0.0f32)
        } else if age_s >= *self.times.last().unwrap() {
            let last = self.times.len() - 1;
            (last, last, 0.0f32)
        } else {
            let hi = self.times.partition_point(|&t| t <= age_s);
            let lo = hi.saturating_sub(1);
            let dt = (self.times[hi] - self.times[lo]).max(1e-6);
            (lo, hi, ((age_s - self.times[lo]) / dt).clamp(0.0, 1.0))
        };

        let base0 = f0 * n;
        let base1 = f1 * n;
        let mut bone_pos = [[0.0f32; 3]; MAX_RAGDOLL_BODIES];
        let mut bone_q = [[0.0f32, 0.0, 0.0, 1.0]; MAX_RAGDOLL_BODIES];
        if f0 == f1 || alpha <= 1e-5 {
            for i in 0..n {
                bone_pos[i] = self.poses[base0 + i].0;
                bone_q[i] = self.poses[base0 + i].1;
            }
        } else {
            for i in 0..n {
                let (p0, q0) = self.poses[base0 + i];
                let (p1, q1) = self.poses[base1 + i];
                bone_pos[i] = [
                    p0[0] + (p1[0] - p0[0]) * alpha,
                    p0[1] + (p1[1] - p0[1]) * alpha,
                    p0[2] + (p1[2] - p0[2]) * alpha,
                ];
                bone_q[i] = q_nlerp(q0, q1, alpha);
            }
            // Re-enforce Valve `!allowStretch` after keyframe interpolation so fast swings never separate
            for c in &rig.constraints {
                let pp = bone_pos[c.parent_solid];
                let pq = bone_q[c.parent_solid];
                bone_pos[c.child_solid] = add3(pp, q_rot(pq, c.anchor_in_parent_bone));
            }
        }

        let root_world = bone_pos[0];

        // Fill all MDL bones in topological order (`parent < b`) relative to `root_world`
        out_local_globals.clear();
        out_local_globals.reserve(nb);
        for b in 0..nb {
            let si = rig.bone_to_solid[b];
            let g = if si >= 0 && (si as usize) < n {
                let su = si as usize;
                let rel_p = sub3(bone_pos[su], root_world);
                quat_pos_to_3x4(bone_q[su], rel_p)
            } else {
                let par = anim.bone_parents[b];
                if par >= 0 && (par as usize) < b {
                    mul_mat3x4(out_local_globals[par as usize], rig.bind_local[b])
                } else {
                    rig.bind_local[b]
                }
            };
            out_local_globals.push(g);
        }

        // Optional TF2 `m_flHeadScale` / `m_flHandScale` (e.g., Halloween spells / MvM)
        if (head_scale - 1.0).abs() > 0.01 {
            if let Some(hb) = rig.head_bone {
                if hb < nb {
                    scale_bone_3x4(&mut out_local_globals[hb], head_scale.clamp(0.1, 4.0));
                }
            }
        }
        if (hand_scale - 1.0).abs() > 0.01 {
            let hs = hand_scale.clamp(0.1, 4.0);
            for hb_opt in rig.hand_bones {
                if let Some(hb) = hb_opt {
                    if hb < nb {
                        scale_bone_3x4(&mut out_local_globals[hb], hs);
                    }
                }
            }
        }

        if out_gpu_mats.len() + nb > max_gpu_bones {
            return (root_world, u32::MAX);
        }
        let bone_offset = out_gpu_mats.len() as u32;
        let p2b = &anim.pose_to_bone;
        for b in 0..nb {
            out_gpu_mats.push(mul_mat3x4(out_local_globals[b], p2b[b]));
        }
        (root_world, bone_offset)
    }

    /// True once `age_s` has reached or passed the final settled keyframe.
    #[inline]
    pub fn is_settled(&self, age_s: f32) -> bool {
        self.times.last().is_some_and(|&last_t| age_s >= last_t)
    }

    /// World-space pelvis position at `age_s` (for fast culling & lighting probe without full skinning).
    #[inline]
    pub fn sample_root_pos(&self, age_s: f32) -> [f32; 3] {
        let n = self.num_bodies;
        if self.times.is_empty() || n == 0 {
            return self.settled_pos;
        }
        if age_s <= self.times[0] || self.times.len() == 1 {
            return self.poses[0].0;
        }
        if age_s >= *self.times.last().unwrap() {
            return self.settled_pos;
        }
        let hi = self.times.partition_point(|&t| t <= age_s);
        let lo = hi.saturating_sub(1);
        let dt = (self.times[hi] - self.times[lo]).max(1e-6);
        let a = ((age_s - self.times[lo]) / dt).clamp(0.0, 1.0);
        let p0 = self.poses[lo * n].0;
        let p1 = self.poses[hi * n].0;
        [
            p0[0] + (p1[0] - p0[0]) * a,
            p0[1] + (p1[1] - p0[1]) * a,
            p0[2] + (p1[2] - p0[2]) * a,
        ]
    }
}

#[inline]
fn scale_bone_3x4(m: &mut [[f32; 4]; 3], s: f32) {
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] *= s;
        }
    }
}

// ============================================================================
// Rigid-Body XPBD Gib Cluster Solver (`m_bGib`, Decapitation Heads, Dropped Hats)
// ============================================================================

/// Maximum independent gib pieces per death burst (Heavy has 16 flesh gibs + up to 3 dropped hats).
pub const MAX_GIB_PIECES: usize = 24;

/// Collision & inertial proxy fitted for one rigid gib model centered at its COM `(0, 0, 0)`.
#[derive(Debug, Clone, Copy)]
pub struct GibPieceProxy {
    /// Anatomical center-of-mass offset in Source Z-up character space (subtracted from gib vertices
    /// when packing so rendering uses `model_mat = quat_pos_to_mat4(q, x)` directly!).
    pub com_local: [f32; 3],
    pub capsule: LocalCapsule,
    pub inv_mass: f32,
    pub inv_inertia_local: [f32; 3],
    pub damping: f32,
    pub rotdamping: f32,
}

/// Read the first solid's `(mass, damping, rotdamping)` from a gib `.phy` file's KeyValues block.
pub fn parse_phy_gib_props(phy_bytes: &[u8]) -> Option<(f32, f32, f32)> {
    if phy_bytes.len() < 16 {
        return None;
    }
    let hdr_size = i32_le(phy_bytes, 0) as usize;
    let solid_count = i32_le(phy_bytes, 8);
    if hdr_size < 16 || hdr_size > phy_bytes.len() || solid_count <= 0 {
        return None;
    }
    let mut pos = hdr_size;
    for _ in 0..solid_count {
        if pos + 4 > phy_bytes.len() {
            return None;
        }
        let sz = i32_le(phy_bytes, pos);
        pos += 4;
        if sz <= 0 || pos + (sz as usize) > phy_bytes.len() {
            return None;
        }
        pos += sz as usize;
    }
    if pos >= phy_bytes.len() {
        return None;
    }
    let kv_slice = &phy_bytes[pos..];
    let kv_end = kv_slice.iter().position(|&b| b == 0).unwrap_or(kv_slice.len());
    let kv_text = std::str::from_utf8(&kv_slice[..kv_end]).unwrap_or("");
    let kv = parse_phy_kv(kv_text);
    let s = kv.solids.first()?;
    Some((
        s.mass.clamp(0.4, 25.0),
        s.damping.clamp(0.0, 5.0),
        s.rotdamping.clamp(0.0, 20.0),
    ))
}

/// Fit a COM-centered PCA collision capsule and box inertia tensor from a gib's baked Z-up vertices.
pub fn fit_gib_piece_proxy(verts: &[[f32; 3]], mass_kg: f32, damping: f32, rotdamping: f32) -> GibPieceProxy {
    let mass = mass_kg.clamp(0.5, 25.0);
    let inv_mass = 1.0 / mass;
    if verts.is_empty() {
        return GibPieceProxy {
            com_local: [0.0, 0.0, 36.0],
            capsule: LocalCapsule {
                a_com: [0.0; 3],
                b_com: [0.0; 3],
                radius: 3.5,
            },
            inv_mass,
            inv_inertia_local: [1.0 / (mass * 12.0); 3],
            damping,
            rotdamping,
        };
    }

    let mut mean = [0.0f32; 3];
    let mut bmin = [f32::MAX; 3];
    let mut bmax = [f32::MIN; 3];
    for &p in verts {
        for k in 0..3 {
            mean[k] += p[k];
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    }
    let com = mul3(mean, 1.0 / verts.len() as f32);
    let ex = (bmax[0] - bmin[0]).max(3.0);
    let ey = (bmax[1] - bmin[1]).max(3.0);
    let ez = (bmax[2] - bmin[2]).max(3.0);

    let axes = pca_axes_3x3(verts, com);
    let mut spans = [(0.0f32, 0.0f32, 0.0f32, [0.0f32; 3]); 3];
    for k in 0..3 {
        let ax = axes[k];
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for &p in verts {
            let d = dot3(sub3(p, com), ax);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        spans[k] = (hi - lo, lo, hi, ax);
    }
    spans.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (s0, lo0, hi0, e0) = spans[0];
    let (s1, lo1, hi1, e1) = spans[1];
    let (s2, lo2, hi2, e2) = spans[2];
    let center_com = add3(
        add3(mul3(e0, 0.5 * (lo0 + hi0)), mul3(e1, 0.5 * (lo1 + hi1))),
        mul3(e2, 0.5 * (lo2 + hi2)),
    );
    let r = (0.28 * (s1 + s2)).clamp(1.8, 6.5);
    let half0 = (0.5 * s0 - r).max(0.0);
    let capsule = LocalCapsule {
        a_com: sub3(center_com, mul3(e0, half0)),
        b_com: add3(center_com, mul3(e0, half0)),
        radius: r,
    };

    let ix = (mass * (ey * ey + ez * ez) / 12.0).max(mass * 6.0);
    let iy = (mass * (ex * ex + ez * ez) / 12.0).max(mass * 6.0);
    let iz = (mass * (ex * ex + ey * ey) / 12.0).max(mass * 6.0);

    GibPieceProxy {
        com_local: com,
        capsule,
        inv_mass,
        inv_inertia_local: [1.0 / ix, 1.0 / iy, 1.0 / iz],
        damping,
        rotdamping,
    }
}

/// Identifies what visual mesh a simulated gib piece represents in `BakedGibCluster`.
#[derive(Debug, Clone, Copy)]
pub enum GibPieceVisual {
    /// Index into `ClassModelPack::class_gibs[class_id]`.
    ClassGib(u16),
    /// Index into `CachedBakedRagdoll::wearables` (dropped rigid hat/cosmetic) + its local COM.
    DroppedWearable { wearable_idx: u16, local_com: [f32; 3] },
}

/// Spawn specification for one rigid body inside a gib burst.
#[derive(Debug, Clone, Copy)]
pub struct GibSpawnPiece {
    pub visual: GibPieceVisual,
    pub spawn_pos_world: [f32; 3],
    pub spawn_quat: [f32; 4],
    pub capsule: LocalCapsule,
    pub inv_mass: f32,
    pub inv_inertia_local: [f32; 3],
    pub damping: f32,
    pub rotdamping: f32,
    pub fade_time: f32,
    pub is_head_decap: bool,
}

/// Deterministic baked multi-piece gib burst trajectory for O(1) playback, scrubbing & reverse.
#[derive(Debug, Clone)]
pub struct BakedGibCluster {
    pub num_pieces: usize,
    pub visuals: Vec<GibPieceVisual>,
    pub fade_times: Vec<f32>,
    pub times: Vec<f32>,
    /// Flat `[frame * num_pieces + piece]` `(com_world_pos, world_quat)`.
    pub poses: Vec<([f32; 3], [f32; 4])>,
    /// Approximate bounding center after settling (for fast distance culling).
    pub center_pos: [f32; 3],
    pub max_fade_time: f32,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rand_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    let u = ((splitmix64(state) >> 40) as f32) * (1.0 / 16_777_216.0);
    lo + (hi - lo) * u
}

/// Deterministically bake a TF2 gib explosion (or decapitation head + dropped hats) against `bsp`.
/// Matches Valve's `C_TFPlayer::CreatePlayerGibs` (`tf_playergib_force = 500`, `forceup = 1.0`,
/// `maxspeed = 400`) and `CreateGibsFromList` per-piece velocity scatter + radial burst.
pub fn bake_gib_cluster(
    pieces: &[GibSpawnPiece],
    bsp: &BspTree,
    seed: u64,
    burst_center: [f32; 3],
    init_vel: [f32; 3],
    force: [f32; 3],
) -> BakedGibCluster {
    let n = pieces.len().min(MAX_GIB_PIECES);
    if n == 0 {
        return BakedGibCluster {
            num_pieces: 0,
            visuals: Vec::new(),
            fade_times: Vec::new(),
            times: Vec::new(),
            poses: Vec::new(),
            center_pos: burst_center,
            max_fade_time: 0.0,
        };
    }

    // Exact Valve `C_TFPlayer::CreatePlayerGibs` base launch direction & speed
    let mut base_dir = add3(force, init_vel);
    let bl = len3(base_dir);
    if bl > 1e-3 {
        base_dir = mul3(base_dir, 1.0 / bl);
    } else {
        base_dir = [0.0, 0.0, 1.0];
    }
    base_dir[2] += 1.0; // `tf_playergib_forceup = 1.0`
    let bdl = len3(base_dir).max(1e-5);
    base_dir = mul3(base_dir, 1.0 / bdl);
    // TF2 default `tf_playergib_maxspeed = 400`, gently scaled up to 480 on huge blast forces
    let force_mag = len3(force);
    let base_speed = (340.0 + (force_mag / 350.0).clamp(0.0, 140.0)).min(480.0);

    let mut rng = seed ^ 0x517C_C1B7_2722_0A95;
    let mut bodies = [BodyState {
        x: [0.0; 3],
        q: [0.0, 0.0, 0.0, 1.0],
        prev_x: [0.0; 3],
        prev_q: [0.0, 0.0, 0.0, 1.0],
        v: [0.0; 3],
        w: [0.0; 3],
        inv_m: 0.4,
        inv_i_local: [0.04; 3],
    }; MAX_GIB_PIECES];
    let mut asleep = [false; MAX_GIB_PIECES];
    let mut sleep_timer = [0.0f32; MAX_GIB_PIECES];

    for i in 0..n {
        let p = &pieces[i];
        // Per-piece scatter matching `CreateGibsFromList` (`props_shared.cpp:1469-1474`)
        let mut dir = [
            base_dir[0] + rand_f32(&mut rng, -1.0, 1.0),
            base_dir[1] + rand_f32(&mut rng, -1.0, 1.0),
            base_dir[2] + rand_f32(&mut rng, 0.0, 1.0),
        ];
        // Subtle radial burst away from torso center so limbs/organs explode outward cleanly
        let radial = sub3(p.spawn_pos_world, burst_center);
        let rlen = len3(radial);
        if rlen > 1.0 {
            dir = add3(dir, mul3(radial, 0.45 / rlen));
        }
        let dlen = len3(dir).max(1e-5);
        dir = mul3(dir, 1.0 / dlen);
        let speed = base_speed * rand_f32(&mut rng, 0.72, 1.22);
        let v = mul3(dir, speed);
        let w = if p.is_head_decap {
            [
                rand_f32(&mut rng, -6.0, 6.0),
                rand_f32(&mut rng, -6.0, 6.0),
                rand_f32(&mut rng, -4.0, 4.0),
            ]
        } else {
            [
                rand_f32(&mut rng, -13.0, 13.0),
                rand_f32(&mut rng, -13.0, 13.0),
                rand_f32(&mut rng, -10.0, 10.0),
            ]
        };

        bodies[i] = BodyState {
            x: p.spawn_pos_world,
            q: p.spawn_quat,
            prev_x: p.spawn_pos_world,
            prev_q: p.spawn_quat,
            v,
            w,
            inv_m: p.inv_mass,
            inv_i_local: p.inv_inertia_local,
        };
    }

    // Zero-velocity spawn depenetration (2 passes) so gibs near floors/walls start cleanly outside solid
    let mut world_contacts: Vec<WorldContact> = Vec::with_capacity(16);
    let mut bsp_scratch = BspCapsuleScratch::default();
    for i in 0..n {
        let cap = pieces[i].capsule;
        for _ in 0..2 {
            world_contacts.clear();
            let a_w = add3(bodies[i].x, q_rot(bodies[i].q, cap.a_com));
            let b_w = add3(bodies[i].x, q_rot(bodies[i].q, cap.b_com));
            bsp.query_capsule_contacts_with_scratch(a_w, b_w, cap.radius, &mut bsp_scratch, &mut world_contacts);
            if world_contacts.is_empty() {
                break;
            }
            for wc in &world_contacts {
                if wc.depth > 0.01 {
                    bodies[i].x = add3(bodies[i].x, mul3(wc.normal, wc.depth.min(6.0)));
                }
            }
        }
    }

    let mut times: Vec<f32> = Vec::with_capacity(120);
    let mut poses: Vec<([f32; 3], [f32; 4])> = Vec::with_capacity(120 * n);
    let mut push_frame = |t_s: f32, bodies: &[BodyState]| {
        times.push(t_s);
        for b in &bodies[..n] {
            poses.push((b.x, b.q));
        }
    };
    push_frame(0.0, &bodies);

    // 4 substeps per 66 Hz tick (`h = 3.79 ms`) is plenty for independent single rigid bodies
    const GIB_SUBSTEPS: usize = 4;
    let h = SIM_DT / GIB_SUBSTEPS as f32;
    let inv_h = 1.0 / h;
    let max_ticks = (MAX_SIM_SECS / SIM_DT).round() as usize;
    let restitution = 0.28f32;
    let mu_static = 0.72f32;
    let mu_dyn = 0.55f32;
    let mut active_contacts: Vec<ActiveContact> = Vec::with_capacity(16);

    let mut lin_damp_tbl = [1.0f32; MAX_GIB_PIECES];
    let mut rot_damp_tbl = [1.0f32; MAX_GIB_PIECES];
    for i in 0..n {
        let p = &pieces[i];
        let rot_damp_rate = if p.is_head_decap {
            (p.rotdamping * 1.5 + 3.0).min(18.0)
        } else {
            (p.rotdamping * 0.25 + 0.55).min(8.0)
        };
        lin_damp_tbl[i] = (-(p.damping + 0.12) * h).exp();
        rot_damp_tbl[i] = (-rot_damp_rate * h).exp();
    }

    for tick in 1..=max_ticks {
        let mut all_asleep = true;
        for i in 0..n {
            if asleep[i] {
                continue;
            }
            all_asleep = false;
            let p = &pieces[i];
            let cap = p.capsule;
            let lin_damp = lin_damp_tbl[i];
            let rot_damp = rot_damp_tbl[i];

            for _sub in 0..GIB_SUBSTEPS {
                let b = &mut bodies[i];
                b.prev_x = b.x;
                b.prev_q = b.q;
                b.v[2] += GRAVITY_Z * h;
                b.v = mul3(b.v, lin_damp);
                b.w = mul3(b.w, rot_damp);
                b.x = add3(b.x, mul3(b.v, h));
                b.q = q_apply_world_delta(b.q, mul3(b.w, h));

                // Anti-tunneling wall guard for fast gibs
                let step_d2 = len3_sq(sub3(b.x, b.prev_x));
                if step_d2 > 6.25 {
                    if let Some((frac, hn)) = bsp.trace_brush_ray(b.prev_x, b.x) {
                        if frac > 0.001 && frac < 1.0 {
                            let hit = add3(b.prev_x, mul3(sub3(b.x, b.prev_x), frac));
                            b.x = add3(hit, mul3(hn, cap.radius.min(3.0)));
                        }
                    }
                }

                world_contacts.clear();
                let a_w = add3(b.x, q_rot(b.q, cap.a_com));
                let b_w = add3(b.x, q_rot(b.q, cap.b_com));
                bsp.query_capsule_contacts_with_scratch(a_w, b_w, cap.radius, &mut bsp_scratch, &mut world_contacts);

                active_contacts.clear();
                for wc in &world_contacts {
                    if wc.depth <= 1e-4 {
                        continue;
                    }
                    let r = sub3(wc.seg_point, b.x);
                    let r_local = q_rot(q_conj(b.q), r);
                    let pre_vn = dot3(add3(b.v, cross3(b.w, r)), wc.normal);
                    let r_x_n = cross3(r, wc.normal);
                    let w_n = b.inv_m + dot3(r_x_n, b.inv_inertia_mul(r_x_n));
                    if w_n <= 1e-8 {
                        continue;
                    }
                    let lam_n = wc.depth / w_n;
                    let p_n = mul3(wc.normal, lam_n);
                    b.x = add3(b.x, mul3(p_n, b.inv_m));
                    b.q = q_apply_world_delta(b.q, b.inv_inertia_mul(cross3(r, p_n)));

                    // Static friction on contact displacement
                    let r_now = q_rot(b.q, r_local);
                    let p_cur = add3(b.x, r_now);
                    let p_prev = add3(b.prev_x, q_rot(b.prev_q, r_local));
                    let dp = sub3(p_cur, p_prev);
                    let dp_t = sub3(dp, mul3(wc.normal, dot3(dp, wc.normal)));
                    let slip = len3(dp_t);
                    if slip > 1e-5 {
                        let t_dir = mul3(dp_t, 1.0 / slip);
                        let r_x_t = cross3(r_now, t_dir);
                        let w_t = b.inv_m + dot3(r_x_t, b.inv_inertia_mul(r_x_t));
                        if w_t > 1e-8 {
                            let lam_t = slip / w_t;
                            let applied_t = if lam_t <= mu_static * lam_n {
                                lam_t
                            } else {
                                (mu_dyn * lam_n).min(lam_t)
                            };
                            let p_t = mul3(t_dir, -applied_t);
                            b.x = add3(b.x, mul3(p_t, b.inv_m));
                            b.q = q_apply_world_delta(b.q, b.inv_inertia_mul(cross3(r_now, p_t)));
                        }
                    }

                    if active_contacts.len() < 16 {
                        active_contacts.push(ActiveContact {
                            body_idx: i,
                            r_local,
                            normal: wc.normal,
                            lambda_n: lam_n,
                            pre_vn,
                        });
                    }
                }

                // Derive post-solve velocities
                let v_pre_speed = len3(b.v);
                let mut v_new = mul3(sub3(b.x, b.prev_x), inv_h);
                let vn_len = len3(v_new);
                let v_cap = (v_pre_speed + 160.0).min(MAX_LIN_VEL);
                if vn_len > v_cap && vn_len > 1e-4 {
                    v_new = mul3(v_new, v_cap / vn_len);
                }
                b.v = v_new;
                let dq = q_mul(b.q, q_conj(b.prev_q));
                let mut w_new = mul3(q_to_rot_vec(dq), inv_h);
                let wn_len = len3(w_new);
                if wn_len > MAX_ANG_VEL {
                    w_new = mul3(w_new, MAX_ANG_VEL / wn_len);
                }
                b.w = w_new;

                // Velocity restitution & dynamic friction
                for ac in &active_contacts {
                    let r = q_rot(b.q, ac.r_local);
                    let v_pt = add3(b.v, cross3(b.w, r));
                    let vn = dot3(v_pt, ac.normal);
                    let target_vn = if ac.pre_vn < -55.0 {
                        -restitution * ac.pre_vn
                    } else {
                        0.0
                    };
                    if vn < target_vn {
                        let r_x_n = cross3(r, ac.normal);
                        let w_n = b.inv_m + dot3(r_x_n, b.inv_inertia_mul(r_x_n));
                        if w_n > 1e-8 {
                            let j_n = (target_vn - vn) / w_n;
                            let imp = mul3(ac.normal, j_n);
                            b.v = add3(b.v, mul3(imp, b.inv_m));
                            b.w = add3(b.w, b.inv_inertia_mul(cross3(r, imp)));
                        }
                    }
                    let v_pt2 = add3(b.v, cross3(b.w, r));
                    let vt = sub3(v_pt2, mul3(ac.normal, dot3(v_pt2, ac.normal)));
                    let vt_len = len3(vt);
                    if vt_len > 1e-4 {
                        let t_dir = mul3(vt, 1.0 / vt_len);
                        let r_x_t = cross3(r, t_dir);
                        let w_t = b.inv_m + dot3(r_x_t, b.inv_inertia_mul(r_x_t));
                        if w_t > 1e-8 {
                            let j_t = (vt_len / w_t).min(mu_dyn * ac.lambda_n * inv_h);
                            let imp = mul3(t_dir, -j_t);
                            b.v = add3(b.v, mul3(imp, b.inv_m));
                            b.w = add3(b.w, b.inv_inertia_mul(cross3(r, imp)));
                        }
                    }
                }
            }

            // Per-piece sleep detection (freeze each settled gib individually!)
            if len3_sq(bodies[i].v) < (4.5 * 4.5) && len3_sq(bodies[i].w) < (0.45 * 0.45) {
                sleep_timer[i] += SIM_DT;
                if sleep_timer[i] >= 0.30 {
                    asleep[i] = true;
                    bodies[i].v = [0.0; 3];
                    bodies[i].w = [0.0; 3];
                }
            } else {
                sleep_timer[i] = 0.0;
            }
        }

        let t_s = tick as f32 * SIM_DT;
        let record = tick <= 48 || (tick & 1) == 0 || all_asleep || tick == max_ticks;
        if record {
            push_frame(t_s, &bodies);
        }
        if all_asleep {
            break;
        }
    }

    let visuals: Vec<GibPieceVisual> = pieces[..n].iter().map(|p| p.visual).collect();
    let fade_times: Vec<f32> = pieces[..n].iter().map(|p| p.fade_time).collect();
    let max_fade_time = fade_times.iter().copied().fold(0.0f32, f32::max);
    let mut center_pos = [0.0f32; 3];
    for b in &bodies[..n] {
        center_pos = add3(center_pos, b.x);
    }
    center_pos = mul3(center_pos, 1.0 / n as f32);

    BakedGibCluster {
        num_pieces: n,
        visuals,
        fade_times,
        times,
        poses,
        center_pos,
        max_fade_time,
    }
}

impl BakedGibCluster {
    /// Sample interpolated `(com_world_pos, world_quat)` of gib piece `piece_idx` at `age_s`.
    #[inline]
    pub fn sample_piece(&self, piece_idx: usize, age_s: f32) -> ([f32; 3], [f32; 4]) {
        let n = self.num_pieces;
        if self.times.is_empty() || piece_idx >= n {
            return (self.center_pos, [0.0, 0.0, 0.0, 1.0]);
        }
        if age_s <= self.times[0] || self.times.len() == 1 {
            return self.poses[piece_idx];
        }
        if age_s >= *self.times.last().unwrap() {
            let last = self.times.len() - 1;
            return self.poses[last * n + piece_idx];
        }
        let hi = self.times.partition_point(|&t| t <= age_s);
        let lo = hi.saturating_sub(1);
        let dt = (self.times[hi] - self.times[lo]).max(1e-6);
        let a = ((age_s - self.times[lo]) / dt).clamp(0.0, 1.0);
        let (p0, q0) = self.poses[lo * n + piece_idx];
        let (p1, q1) = self.poses[hi * n + piece_idx];
        (
            [
                p0[0] + (p1[0] - p0[0]) * a,
                p0[1] + (p1[1] - p0[1]) * a,
                p0[2] + (p1[2] - p0[2]) * a,
            ],
            q_nlerp(q0, q1, a),
        )
    }
}

// ============================================================================
// Binary Cache Codecs (`RagdollRig`, `GibPieceProxy`)
// ============================================================================

impl LocalCapsule {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_f32x3(self.a_com)?;
        w.write_f32x3(self.b_com)?;
        w.write_f32(self.radius)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        Some(Self {
            a_com: r.read_f32x3()?,
            b_com: r.read_f32x3()?,
            radius: r.read_f32()?,
        })
    }
}

impl GibPieceProxy {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_f32x3(self.com_local)?;
        self.capsule.write_binary(w)?;
        w.write_f32(self.inv_mass)?;
        w.write_f32x3(self.inv_inertia_local)?;
        w.write_f32(self.damping)?;
        w.write_f32(self.rotdamping)
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        Some(Self {
            com_local: r.read_f32x3()?,
            capsule: LocalCapsule::read_binary(r)?,
            inv_mass: r.read_f32()?,
            inv_inertia_local: r.read_f32x3()?,
            damping: r.read_f32()?,
            rotdamping: r.read_f32()?,
        })
    }
}

impl RagdollRig {
    pub(crate) fn write_binary<W: std::io::Write>(
        &self,
        w: &mut crate::cache::BinWriter<W>,
    ) -> std::io::Result<()> {
        w.write_vec(&self.solids, |w, s| {
            w.write_usize(s.bone_idx)?;
            w.write_i8(s.parent_solid)?;
            w.write_f32(s.raw_mass)?;
            w.write_f32(s.inv_mass)?;
            w.write_f32x3(s.com_local)?;
            w.write_f32x3(s.inv_inertia_local)?;
            w.write_f32(s.damping)?;
            w.write_f32(s.rotdamping)?;
            s.capsules[0].write_binary(w)?;
            s.capsules[1].write_binary(w)?;
            w.write_u8(s.capsule_count)?;
            w.write_u32(s.self_collide_mask)?;
            w.write_u8(s.primary_axis)
        })?;
        w.write_vec(&self.constraints, |w, c| {
            w.write_usize(c.parent_solid)?;
            w.write_usize(c.child_solid)?;
            w.write_f32x3(c.anchor_in_parent_bone)?;
            w.write_f32x3(c.anchor_in_parent_com)?;
            w.write_f32x3(c.anchor_in_child_com)?;
            w.write_f32x4(c.bind_q_parent_to_child)?;
            match c.kind {
                JointKind::Fixed => w.write_u8(0)?,
                JointKind::Hinge {
                    axis,
                    min_rad,
                    max_rad,
                } => {
                    w.write_u8(1)?;
                    w.write_u8(axis)?;
                    w.write_f32(min_rad)?;
                    w.write_f32(max_rad)?;
                }
                JointKind::BallLimit {
                    primary_axis,
                    min_rad,
                    max_rad,
                } => {
                    w.write_u8(2)?;
                    w.write_u8(primary_axis)?;
                    w.write_f32x3(min_rad)?;
                    w.write_f32x3(max_rad)?;
                }
            }
            w.write_f32(c.joint_friction)
        })?;
        w.write_f32(self.total_mass)?;
        w.write_pod_slice(&self.bone_to_solid)?;
        w.write_pod_slice(&self.nearest_solid_for_bone)?;
        w.write_pod_slice(&self.bind_local)?;
        w.write_opt(self.head_bone.as_ref(), |w, &v| w.write_usize(v))?;
        w.write_opt(self.hand_bones[0].as_ref(), |w, &v| w.write_usize(v))?;
        w.write_opt(self.hand_bones[1].as_ref(), |w, &v| w.write_usize(v))?;
        w.write_vec(&self.gib_specs, |w, g| {
            w.write_str(&g.model_path)?;
            w.write_f32(g.fade_time)?;
            w.write_bool(g.is_head)
        })
    }

    pub(crate) fn read_binary(r: &mut crate::cache::BinReader) -> Option<Self> {
        let solids = r.read_vec(|r| {
            Some(RagdollSolidDef {
                bone_idx: r.read_usize()?,
                parent_solid: r.read_i8()?,
                raw_mass: r.read_f32()?,
                inv_mass: r.read_f32()?,
                com_local: r.read_f32x3()?,
                inv_inertia_local: r.read_f32x3()?,
                damping: r.read_f32()?,
                rotdamping: r.read_f32()?,
                capsules: [LocalCapsule::read_binary(r)?, LocalCapsule::read_binary(r)?],
                capsule_count: r.read_u8()?,
                self_collide_mask: r.read_u32()?,
                primary_axis: r.read_u8()?,
            })
        })?;
        let constraints = r.read_vec(|r| {
            let parent_solid = r.read_usize()?;
            let child_solid = r.read_usize()?;
            let anchor_in_parent_bone = r.read_f32x3()?;
            let anchor_in_parent_com = r.read_f32x3()?;
            let anchor_in_child_com = r.read_f32x3()?;
            let bind_q_parent_to_child = r.read_f32x4()?;
            let kind = match r.read_u8()? {
                0 => JointKind::Fixed,
                1 => JointKind::Hinge {
                    axis: r.read_u8()?,
                    min_rad: r.read_f32()?,
                    max_rad: r.read_f32()?,
                },
                2 => JointKind::BallLimit {
                    primary_axis: r.read_u8()?,
                    min_rad: r.read_f32x3()?,
                    max_rad: r.read_f32x3()?,
                },
                _ => return None,
            };
            let joint_friction = r.read_f32()?;
            Some(RagdollConstraintDef {
                parent_solid,
                child_solid,
                anchor_in_parent_bone,
                anchor_in_parent_com,
                anchor_in_child_com,
                bind_q_parent_to_child,
                kind,
                joint_friction,
            })
        })?;
        let total_mass = r.read_f32()?;
        let bone_to_solid = r.read_pod_vec()?;
        let nearest_solid_for_bone = r.read_pod_vec()?;
        let bind_local = r.read_pod_vec()?;
        let head_bone = r.read_opt(|r| r.read_usize())?;
        let hand_bones = [
            r.read_opt(|r| r.read_usize())?,
            r.read_opt(|r| r.read_usize())?,
        ];
        let gib_specs = r.read_vec(|r| {
            Some(GibBreakSpec {
                model_path: r.read_string()?,
                fade_time: r.read_f32()?,
                is_head: r.read_bool()?,
            })
        })?;
        Some(Self {
            solids,
            constraints,
            total_mass,
            bone_to_solid,
            nearest_solid_for_bone,
            bind_local,
            head_bone,
            hand_bones,
            gib_specs,
        })
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::{AirMode, PlayerAnimState, PlayerGestureInput, WeaponStance};
    use crate::mdl::parse_mdl_bones;
    use crate::vpk::AssetStore;
    use std::path::PathBuf;

    fn local_tf_dir() -> Option<PathBuf> {
        let home = std::env::var("HOME").ok()?;
        for rel in [
            ".local/share/Steam/steamapps/common/Team Fortress 2/tf",
            ".var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common/Team Fortress 2/tf",
        ] {
            let p = PathBuf::from(&home).join(rel);
            if p.join("tf2_misc_dir.vpk").exists() {
                return Some(p);
            }
        }
        None
    }

    #[test]
    fn parses_all_nine_tf2_class_phy_rigs_and_simulates_deterministic_floor_settle() {
        let Some(tf_dir) = local_tf_dir() else {
            return;
        };
        let assets = AssetStore::open_tf2(&tf_dir, None);
        let classes = [
            "scout", "sniper", "soldier", "demo", "medic", "heavy", "pyro", "spy", "engineer",
        ];
        let floor = BspTree::test_floor_plane(0.0);

        for (ci, slug) in classes.iter().enumerate() {
            let mdl_bytes = assets
                .read_file(&format!("models/player/{slug}.mdl"))
                .expect("read class mdl");
            let phy_bytes = assets
                .read_file(&format!("models/player/{slug}.phy"))
                .expect("read class phy");
            let bones = parse_mdl_bones(&mdl_bytes);
            let anim = ClassAnimSet::load(&assets, slug, bones).expect("load class anim");
            let rig = RagdollRig::parse(&phy_bytes, &anim).expect("parse class phy rig");

            assert!(
                rig.solids.len() >= 15 && rig.solids.len() <= 24,
                "{slug}: unexpected solid count {}",
                rig.solids.len()
            );
            assert!(
                rig.constraints.len() >= rig.solids.len() - 1,
                "{slug}: missing constraints"
            );
            assert!(
                rig.total_mass > 50.0 && rig.total_mass < 300.0,
                "{slug}: unexpected total mass {}",
                rig.total_mass
            );
            // Verify torso solid gets dual-capsule flat proxy
            assert!(
                rig.solids.iter().any(|s| s.capsule_count == 2),
                "{slug}: expected at least one dual-capsule flat torso solid"
            );

            // Evaluate a live standing pose at z = 0, give it a rocket-like blast impulse, and bake!
            let mut st = PlayerAnimState::default();
            st.update(
                100.0,
                SIM_DT,
                [0.0, 0.0, 0.0],
                [120.0, 0.0, 0.0],
                0.0,
                (ci + 1) as u8,
                WeaponStance::Primary,
                AirMode::Ground,
                false,
                false,
                anim.stance_cps(WeaponStance::Primary),
                PlayerGestureInput::default(),
            );
            let mut gpu = Vec::new();
            let mut curr_globals = Vec::new();
            anim.evaluate_pose(&st, 0.0, 0.0, &mut gpu, &mut curr_globals);

            let params = RagdollSpawnParams {
                curr_bones_world: &curr_globals,
                prev_bones_world: None,
                bone_dt: 0.05,
                init_vel: [120.0, 0.0, 40.0],
                force: [18000.0, 3000.0, 12000.0],
                force_bone: 2,
                fixed_constraints: false,
                freeze_after_s: 0.0,
                on_ground: false,
            };
            let baked1 = bake_ragdoll(&rig, &floor, &params);
            let baked2 = bake_ragdoll(&rig, &floor, &params);

            // 1. Bit-for-bit deterministic
            assert_eq!(baked1.times, baked2.times, "{slug}: nondeterministic timestamps");
            assert_eq!(baked1.poses, baked2.poses, "{slug}: nondeterministic poses");

            // 2. Moved forward along blast direction and settled cleanly above floor z = 0!
            assert!(
                baked1.settled_pos[0] > 35.0,
                "{slug}: expected blast launch along +X, got {:?}",
                baked1.settled_pos
            );
            assert!(
                baked1.settled_pos[2] > -2.0 && baked1.settled_pos[2] < 24.0,
                "{slug}: pelvis settled at unexpected height {:?}",
                baked1.settled_pos
            );

            // 3. Zero NaNs & exact `!allowStretch` joint distance on sampled skeleton
            let mut out_globals = Vec::new();
            let mut out_gpu = Vec::new();
            let (root_p, boff) = baked1.sample_skeleton(
                &rig,
                &anim,
                1.2,
                1.0,
                1.0,
                4096,
                &mut out_globals,
                &mut out_gpu,
            );
            assert_eq!(boff, 0);
            assert!(root_p.iter().all(|v| v.is_finite()));
            for m in &out_gpu {
                for row in m {
                    for &v in row {
                        assert!(v.is_finite(), "{slug}: NaN/Inf in skin matrix");
                    }
                }
            }
            // Verify zero joint separation on every constraint
            for c in &rig.constraints {
                let pb = rig.solids[c.parent_solid].bone_idx;
                let cb = rig.solids[c.child_solid].bone_idx;
                let expected = xform_point_3x4(out_globals[pb], c.anchor_in_parent_bone);
                let actual = [
                    out_globals[cb][0][3],
                    out_globals[cb][1][3],
                    out_globals[cb][2][3],
                ];
                let sep = len3(sub3(actual, expected));
                assert!(sep < 0.05, "{slug}: joint separation {sep} > 0.05 in");
            }
        }
    }

    #[test]
    fn fixed_constraint_statue_preserves_initial_relative_pose() {
        let Some(tf_dir) = local_tf_dir() else {
            return;
        };
        let assets = AssetStore::open_tf2(&tf_dir, None);
        let mdl_bytes = assets.read_file("models/player/soldier.mdl").unwrap();
        let phy_bytes = assets.read_file("models/player/soldier.phy").unwrap();
        let anim = ClassAnimSet::load(&assets, "soldier", parse_mdl_bones(&mdl_bytes)).unwrap();
        let rig = RagdollRig::parse(&phy_bytes, &anim).unwrap();
        let floor = BspTree::test_floor_plane(0.0);

        let mut st = PlayerAnimState::default();
        st.update(
            50.0,
            SIM_DT,
            [0.0, 0.0, 0.0],
            [0.0; 3],
            0.0,
            3,
            WeaponStance::Primary,
            AirMode::Ground,
            false,
            false,
            anim.stance_cps(WeaponStance::Primary),
            PlayerGestureInput::default(),
        );
        let mut gpu = Vec::new();
        let mut curr_globals = Vec::new();
        anim.evaluate_pose(&st, 0.0, 0.0, &mut gpu, &mut curr_globals);

        let baked = bake_ragdoll(
            &rig,
            &floor,
            &RagdollSpawnParams {
                curr_bones_world: &curr_globals,
                prev_bones_world: None,
                bone_dt: 0.05,
                init_vel: [80.0, 0.0, 0.0],
                force: [12000.0, 0.0, 0.0],
                force_bone: 2,
                fixed_constraints: true,
                freeze_after_s: 0.0,
                on_ground: false,
            },
        );
        let n = baked.num_bodies;
        let last = baked.poses.len() - n;
        // Compare pelvis-to-head relative rotation at t=0 vs settled: must stay rigid (< 5 deg)!
        let head_s = rig
            .solids
            .iter()
            .position(|s| Some(s.bone_idx) == rig.head_bone)
            .unwrap();
        let q0_rel = q_mul(q_conj(baked.poses[0].1), baked.poses[head_s].1);
        let q1_rel = q_mul(q_conj(baked.poses[last].1), baked.poses[last + head_s].1);
        let diff_ang = len3(q_to_rot_vec(q_mul(q1_rel, q_conj(q0_rel))));
        assert!(
            diff_ang < 0.15,
            "gold/ice statue bent too much: {:.2} rad",
            diff_ang
        );
    }

    #[test]
    fn parses_multi_ledge_static_prop_phy_tris() {
        let Some(tf_dir) = local_tf_dir() else {
            return;
        };
        let assets = AssetStore::open_tf2(&tf_dir, None);
        if let Some(bytes) = assets.read_file("models/props_sunshine/curvestairs01a.phy") {
            let tris = parse_phy_collision_tris(&bytes).expect("parse curvestairs01a.phy");
            assert!(tris.len() >= 100, "expected >= 100 tris, got {}", tris.len());
        }
    }

    #[test]
    fn loads_all_nine_class_gibs_and_bakes_deterministic_explosive_scatter() {
        let Some(tf_dir) = local_tf_dir() else {
            return;
        };
        let pack = crate::models::ClassModelPack::load_from_tf_dir(&tf_dir);
        let floor = BspTree::test_floor_plane(0.0);

        for cid in 1..=9usize {
            let gibs = &pack.class_gibs[cid];
            assert!(
                gibs.len() >= 7 && gibs.len() <= 16,
                "class {cid}: expected 7..=16 gibs, got {}",
                gibs.len()
            );
            let head = gibs
                .iter()
                .find(|g| g.is_head)
                .unwrap_or_else(|| panic!("class {cid}: missing head gib"));
            assert!(
                head.proxy.com_local[2] > 48.0,
                "class {cid}: expected head gib at standing height (>48 HU), got {:?}",
                head.proxy.com_local
            );
            for (gi, g) in gibs.iter().enumerate() {
                assert!(g.skins[0].index_count > 0, "class {cid} gib {gi} empty RED mesh");
                assert!(g.skins[1].index_count > 0, "class {cid} gib {gi} empty BLU mesh");
            }
        }

        // Bake a full Soldier gib explosion on flat floor z = 0
        let pieces: Vec<GibSpawnPiece> = pack.class_gibs[3]
            .iter()
            .enumerate()
            .map(|(gi, g)| GibSpawnPiece {
                visual: GibPieceVisual::ClassGib(gi as u16),
                spawn_pos_world: g.proxy.com_local,
                spawn_quat: [0.0, 0.0, 0.0, 1.0],
                capsule: g.proxy.capsule,
                inv_mass: g.proxy.inv_mass,
                inv_inertia_local: g.proxy.inv_inertia_local,
                damping: g.proxy.damping,
                rotdamping: g.proxy.rotdamping,
                fade_time: g.fade_time,
                is_head_decap: false,
            })
            .collect();

        let c1 = bake_gib_cluster(
            &pieces,
            &floor,
            0x1234_5678,
            [0.0, 0.0, 36.0],
            [40.0, 0.0, 20.0],
            [25000.0, 5000.0, 15000.0],
        );
        let c2 = bake_gib_cluster(
            &pieces,
            &floor,
            0x1234_5678,
            [0.0, 0.0, 36.0],
            [40.0, 0.0, 20.0],
            [25000.0, 5000.0, 15000.0],
        );
        assert_eq!(c1.times, c2.times);
        assert_eq!(c1.poses, c2.poses);
        assert_eq!(c1.num_pieces, pieces.len());

        // Every piece must scatter outward and settle cleanly on/above floor z = 0 with zero NaNs
        let mut max_spread = 0.0f32;
        for pi in 0..c1.num_pieces {
            let (p_settle, q_settle) = c1.sample_piece(pi, 6.0);
            assert!(p_settle.iter().all(|v| v.is_finite()));
            assert!(q_settle.iter().all(|v| v.is_finite()));
            assert!(
                p_settle[2] > -2.0 && p_settle[2] < 24.0,
                "gib {pi} settled at unexpected height {:?}",
                p_settle
            );
            max_spread = max_spread.max((p_settle[0].powi(2) + p_settle[1].powi(2)).sqrt());
        }
        assert!(
            max_spread > 60.0,
            "expected explosive gib scatter > 60 HU, got {max_spread:.1}"
        );
    }

    #[test]
    fn grounded_zero_force_slope_death_does_not_launch_airborne() {
        let Some(tf_dir) = local_tf_dir() else {
            return;
        };
        let assets = AssetStore::open_tf2(&tf_dir, None);
        let mdl_bytes = assets.read_file("models/player/spy.mdl").expect("read spy.mdl");
        let phy_bytes = assets.read_file("models/player/spy.phy").expect("read spy.phy");
        let bones = parse_mdl_bones(&mdl_bytes);
        let anim = ClassAnimSet::load(&assets, "spy", bones).expect("load spy anim");
        let rig = RagdollRig::parse(&phy_bytes, &anim).expect("parse spy rig");
        let floor = BspTree::test_floor_plane(0.0);

        let mut st = PlayerAnimState::default();
        st.update(
            10.0,
            SIM_DT,
            [0.0, 0.0, 0.0],
            [260.0, 0.0, 0.0],
            0.0,
            8,
            WeaponStance::Secondary,
            AirMode::Ground,
            false,
            false,
            anim.stance_cps(WeaponStance::Secondary),
            PlayerGestureInput::default(),
        );
        let mut gpu = Vec::new();
        let mut curr_globals = Vec::new();
        anim.evaluate_pose(&st, 0.0, 0.0, &mut gpu, &mut curr_globals);

        // Simulate running up a steep ramp: previous bones 0.05s earlier were 12 HU lower in Z
        // (`dz/dt = +240 HU/s`!) and 13 HU behind in X (`dx/dt = +260 HU/s`).
        let mut prev_globals = curr_globals.clone();
        for m in &mut prev_globals {
            m[0][3] -= 13.0;
            m[2][3] -= 12.0;
        }

        let grounded = bake_ragdoll(
            &rig,
            &floor,
            &RagdollSpawnParams {
                curr_bones_world: &curr_globals,
                prev_bones_world: Some(&prev_globals),
                bone_dt: 0.05,
                init_vel: [260.0, 0.0, 0.0],
                force: [0.0; 3],
                force_bone: -1,
                fixed_constraints: false,
                freeze_after_s: 0.0,
                on_ground: true,
            },
        );
        let airborne = bake_ragdoll(
            &rig,
            &floor,
            &RagdollSpawnParams {
                curr_bones_world: &curr_globals,
                prev_bones_world: Some(&prev_globals),
                bone_dt: 0.05,
                init_vel: [260.0, 0.0, 0.0],
                force: [0.0; 3],
                force_bone: -1,
                fixed_constraints: false,
                freeze_after_s: 0.0,
                on_ground: false,
            },
        );

        let peak_z = |b: &BakedRagdoll| -> f32 {
            let mut mx = f32::NEG_INFINITY;
            for k in 0..b.times.len() {
                mx = mx.max(b.poses[k * b.num_bodies].0[2]);
            }
            mx
        };
        let gz = peak_z(&grounded);
        let az = peak_z(&airborne);
        assert!(
            gz + 15.0 < az,
            "grounded zero-force ramp death must not vault airborne (grounded peak_z={gz:.1}, airborne peak_z={az:.1})"
        );
        assert!(
            grounded.settled_pos[0] + 15.0 < airborne.settled_pos[0],
            "grounded collapse should skid less far than airborne vault (grounded x={:.1}, airborne x={:.1})",
            grounded.settled_pos[0],
            airborne.settled_pos[0]
        );
    }
}
