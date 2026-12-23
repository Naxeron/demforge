//! From-scratch Valve Texture Format (`VTF\0` v7.0–v7.5) parser producing
//! GPU-native full-mipchain BC1/BC2/BC3, RGBA8, and RGBA16F textures & cubemaps directly for Vulkan,
//! plus CPU DXT1/DXT3/DXT5 -> RGBA8 decoding for HUD/killfeed atlases.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuTexFormat {
    Rgba8Srgb,
    Bgra8Srgb,
    Bc1RgbaSrgb,
    Bc2Srgb,
    Bc3Srgb,
    Rgba8Unorm,
    Bgra8Unorm,
    Bc1RgbaUnorm,
    Bc2Unorm,
    Bc3Unorm,
    Rgba16Sfloat,
    B10G11R11Ufloat,
}

#[derive(Debug, Clone, Copy)]
pub struct DecodedMip {
    pub width: u32,
    pub height: u32,
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone)]
pub struct DecodedVtf {
    pub width: u32,
    pub height: u32,
    pub format: GpuTexFormat,
    /// Packed mipmap chain (mip 0 largest .. mip N-1 smallest).
    pub data: Vec<u8>,
    pub mips: Vec<DecodedMip>,
}

impl DecodedVtf {
    pub fn solid_rgba8(width: u32, height: u32, data: Vec<u8>, srgb: bool) -> Self {
        let size = data.len();
        Self {
            width,
            height,
            format: if srgb {
                GpuTexFormat::Rgba8Srgb
            } else {
                GpuTexFormat::Rgba8Unorm
            },
            data,
            mips: vec![DecodedMip {
                width,
                height,
                offset: 0,
                size,
            }],
        }
    }

    /// Build a full 2x2 box-filtered RGBA8 mipmap chain from mip-0 pixels (`width * height * 4` bytes).
    pub fn rgba8_with_mips(width: u32, height: u32, mip0: Vec<u8>, srgb: bool) -> Self {
        let mut data = Vec::with_capacity((mip0.len() * 4) / 3 + 16);
        let mut mips = Vec::with_capacity(12);
        let mut w = width.max(1);
        let mut h = height.max(1);
        let mut cur = mip0;
        loop {
            let offset = data.len();
            let size = cur.len();
            data.extend_from_slice(&cur);
            mips.push(DecodedMip {
                width: w,
                height: h,
                offset,
                size,
            });
            if w == 1 && h == 1 {
                break;
            }
            let nw = (w / 2).max(1);
            let nh = (h / 2).max(1);
            let mut next = vec![0u8; (nw * nh * 4) as usize];
            for ny in 0..nh {
                let sy0 = (ny * 2).min(h - 1);
                let sy1 = (sy0 + 1).min(h - 1);
                for nx in 0..nw {
                    let sx0 = (nx * 2).min(w - 1);
                    let sx1 = (sx0 + 1).min(w - 1);
                    let i00 = ((sy0 * w + sx0) * 4) as usize;
                    let i10 = ((sy0 * w + sx1) * 4) as usize;
                    let i01 = ((sy1 * w + sx0) * 4) as usize;
                    let i11 = ((sy1 * w + sx1) * 4) as usize;
                    let o = ((ny * nw + nx) * 4) as usize;
                    for c in 0..4 {
                        let sum = cur[i00 + c] as u32
                            + cur[i10 + c] as u32
                            + cur[i01 + c] as u32
                            + cur[i11 + c] as u32
                            + 2;
                        next[o + c] = (sum >> 2) as u8;
                    }
                }
            }
            w = nw;
            h = nh;
            cur = next;
        }
        Self {
            width,
            height,
            format: if srgb {
                GpuTexFormat::Rgba8Srgb
            } else {
                GpuTexFormat::Rgba8Unorm
            },
            data,
            mips,
        }
    }
}

/// Single frame inside a Source Engine embedded VTF sprite sheet (`VTF_RSRC_SHEET` = `0x10 0x00 0x00`).
#[derive(Debug, Clone, Copy)]
pub struct VtfSheetFrame {
    pub duration: f32,
    /// Primary UV rect `(u_min, v_min, u_max, v_max)` for image slot 0.
    pub uv0: [f32; 4],
}

/// One animation sequence inside a Source Engine `.sht` sprite sheet (up to 64 sequences).
#[derive(Debug, Clone)]
pub struct VtfSheetSequence {
    pub seq_num: u32,
    pub clamp: bool,
    pub total_time: f32,
    /// `> 0.0` when all frames have identical duration (enables O(1) indexing in `sample_seq`).
    pub uniform_dur: f32,
    pub frames: Vec<VtfSheetFrame>,
}

/// Parsed `VTF_RSRC_SHEET` (`0x10`) embedded sprite sheet from a TF2 particle VTF
/// (e.g. `flamethrowerfire102.vtf`, `smoke2lit.vtf`, `smokelit.vtf`, `debris_chunk.vtf`).
#[derive(Debug, Clone)]
pub struct VtfSheet {
    /// Sequences indexed directly by `seq_num` (empty slots fall back to the first valid sequence,
    /// matching Valve `CSheet::CSheet` in `particles/psheet.cpp:112-134`).
    pub sequences: Vec<Option<VtfSheetSequence>>,
    pub first_seq: usize,
}

impl VtfSheet {
    /// Return a trivial 1-frame `[0..1, 0..1]` sheet for single-card VTFs (`softglow`, `circle1..4`, etc.).
    pub fn single_card() -> Self {
        Self {
            sequences: vec![Some(VtfSheetSequence {
                seq_num: 0,
                clamp: true,
                total_time: 1.0,
                uniform_dur: 1.0,
                frames: vec![VtfSheetFrame {
                    duration: 1.0,
                    uv0: [0.0, 0.0, 1.0, 1.0],
                }],
            })],
            first_seq: 0,
        }
    }

    #[inline]
    pub fn is_single_card(&self) -> bool {
        self.sequences.len() == 1
            && self.sequences[0]
                .as_ref()
                .is_some_and(|s| s.frames.len() <= 1 && s.frames.first().is_none_or(|f| f.uv0 == [0.0, 0.0, 1.0, 1.0]))
    }

    #[inline]
    pub fn get_seq(&self, seq_num: usize) -> Option<&VtfSheetSequence> {
        self.sequences
            .get(seq_num)
            .and_then(|s| s.as_ref())
            .or_else(|| self.sequences.get(self.first_seq).and_then(|s| s.as_ref()))
    }

    /// Total frame duration sum (in sheet time units; 1.0 per frame for standard TF2 sheets).
    #[inline]
    pub fn seq_frame_span(&self, seq_num: usize) -> f32 {
        self.get_seq(seq_num)
            .map(|s| s.total_time.max(1.0))
            .unwrap_or(1.0)
    }

    /// Sample `(uv_frame_a, uv_frame_b, blend)` directly from a resolved `VtfSheetSequence`.
    #[inline]
    pub fn sample_seq(seq: &VtfSheetSequence, phase: f32) -> ([f32; 4], [f32; 4], f32) {
        let n = seq.frames.len();
        if n == 0 {
            return ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.0);
        }
        if n == 1 {
            let u = seq.frames[0].uv0;
            return (u, u, 0.0);
        }
        let p = if seq.clamp {
            phase.clamp(0.0, 0.9999)
        } else {
            phase.rem_euclid(1.0)
        };
        if seq.uniform_dur > 0.0 {
            let f = p * (n as f32);
            let i = (f as usize).min(n - 1);
            let frac = (f - i as f32).clamp(0.0, 1.0);
            let next_i = if i + 1 < n {
                i + 1
            } else if seq.clamp {
                i
            } else {
                0
            };
            return (seq.frames[i].uv0, seq.frames[next_i].uv0, frac);
        }
        let target_t = p * seq.total_time.max(1e-4);
        let mut acc = 0.0f32;
        for i in 0..n {
            let dur = seq.frames[i].duration.max(1e-4);
            if target_t <= acc + dur || i + 1 == n {
                let frac = ((target_t - acc) / dur).clamp(0.0, 1.0);
                let next_i = if i + 1 < n {
                    i + 1
                } else if seq.clamp {
                    i
                } else {
                    0
                };
                return (seq.frames[i].uv0, seq.frames[next_i].uv0, frac);
            }
            acc += dur;
        }
        let last = seq.frames[n - 1].uv0;
        (last, last, 0.0)
    }

    /// Sample `(uv_frame_a, uv_frame_b, blend)` for normalized sequence phase `phase` (1.0 = one full cycle).
    /// Matches Source Engine `psheet.cpp` + `GetSampleForSequence` (`builtin_particle_render_ops.cpp:316`).
    #[inline]
    pub fn sample(&self, seq_num: usize, phase: f32) -> ([f32; 4], [f32; 4], f32) {
        let Some(seq) = self.get_seq(seq_num) else {
            return ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.0);
        };
        Self::sample_seq(seq, phase)
    }
}

/// Extract embedded `VTF_RSRC_SHEET` (`[0x10, 0x00, 0x00]`) sprite sheet metadata from a VTF v7.3+ file.
pub fn parse_vtf_sheet(bytes: &[u8]) -> Option<VtfSheet> {
    if bytes.len() < 80 || &bytes[0..4] != b"VTF\0" {
        return None;
    }
    let ver_major = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let ver_minor = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    if ver_major != 7 || ver_minor < 3 {
        return None;
    }
    let num_resources = u32::from_le_bytes(bytes[68..72].try_into().ok()?) as usize;
    let mut sheet_off = None;
    for i in 0..num_resources.min(32) {
        let off = 80 + i * 8;
        if off + 8 > bytes.len() {
            break;
        }
        // VTF_RSRC_SHEET = MK_VTF_RSRC_ID(0x10, 0, 0)
        if bytes[off] == 0x10 && bytes[off + 1] == 0x00 && bytes[off + 2] == 0x00 {
            let res_off = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
            sheet_off = Some(res_off);
            break;
        }
    }
    let roff = sheet_off?;
    if roff + 12 > bytes.len() {
        return None;
    }
    let data_sz = u32::from_le_bytes(bytes[roff..roff + 4].try_into().ok()?) as usize;
    let sb = bytes.get(roff + 4..roff + 4 + data_sz)?;
    if sb.len() < 8 {
        return None;
    }
    let sheet_ver = u32::from_le_bytes(sb[0..4].try_into().ok()?);
    let n_seqs = u32::from_le_bytes(sb[4..8].try_into().ok()?) as usize;
    let n_uv_slots = if sheet_ver >= 1 { 4usize } else { 1usize };
    let mut pos = 8usize;
    let mut sequences: Vec<Option<VtfSheetSequence>> = Vec::new();
    let mut first_seq: Option<usize> = None;

    for _ in 0..n_seqs.min(64) {
        if pos + 16 > sb.len() {
            break;
        }
        let seq_num = u32::from_le_bytes(sb[pos..pos + 4].try_into().ok()?);
        let clamp = u32::from_le_bytes(sb[pos + 4..pos + 8].try_into().ok()?) != 0;
        let n_frames = u32::from_le_bytes(sb[pos + 8..pos + 12].try_into().ok()?) as usize;
        let total_time = f32::from_le_bytes(sb[pos + 12..pos + 16].try_into().ok()?);
        pos += 16;

        let frame_stride = 4 + n_uv_slots * 16;
        if pos + n_frames.saturating_mul(frame_stride) > sb.len() {
            break;
        }
        let mut frames = Vec::with_capacity(n_frames);
        let mut sum_dur = 0.0f32;
        for _ in 0..n_frames {
            let dur = f32::from_le_bytes(sb[pos..pos + 4].try_into().ok()?);
            let u0 = f32::from_le_bytes(sb[pos + 4..pos + 8].try_into().ok()?);
            let v0 = f32::from_le_bytes(sb[pos + 8..pos + 12].try_into().ok()?);
            let u1 = f32::from_le_bytes(sb[pos + 12..pos + 16].try_into().ok()?);
            let v1 = f32::from_le_bytes(sb[pos + 16..pos + 20].try_into().ok()?);
            pos += frame_stride;
            sum_dur += dur.max(0.0);
            frames.push(VtfSheetFrame {
                duration: dur,
                uv0: [u0, v0, u1, v1],
            });
        }
        let idx = seq_num as usize;
        if idx < 64 {
            if idx >= sequences.len() {
                sequences.resize(idx + 1, None);
            }
            if first_seq.is_none() {
                first_seq = Some(idx);
            }
            let eff_total = if total_time > 0.0 { total_time } else { sum_dur.max(1.0) };
            let uniform_dur = if let Some(first) = frames.first() {
                let d0 = first.duration;
                if d0 >= 1e-4
                    && frames.iter().all(|f| (f.duration - d0).abs() <= 1e-5)
                    && (eff_total - d0 * frames.len() as f32).abs() <= 1e-3
                {
                    d0
                } else {
                    0.0
                }
            } else {
                0.0
            };
            sequences[idx] = Some(VtfSheetSequence {
                seq_num,
                clamp,
                total_time: eff_total,
                uniform_dur,
                frames,
            });
        }
    }

    let first_seq = first_seq?;
    Some(VtfSheet {
        sequences,
        first_seq,
    })
}

/// Decoded 6-face cubemap (baked BSP `env_cubemap` VTF) with full mipmap chain.
/// Each mip level stores 6 contiguous faces (`+X, -X, +Y, -Y, +Z, -Z`) of `size / 6` bytes each.
#[derive(Debug, Clone)]
pub struct DecodedCubemap {
    pub size: u32,
    pub format: GpuTexFormat,
    pub data: Vec<u8>,
    pub mips: Vec<DecodedMip>,
}

// `ImageFormat` values from `source-engine/public/bitmap/imageformat.h`
const FMT_RGBA8888: i32 = 0;
const FMT_ABGR8888: i32 = 1;
const FMT_RGB888: i32 = 2;
const FMT_BGR888: i32 = 3;
const FMT_RGB565: i32 = 4;
const FMT_I8: i32 = 5;
const FMT_IA88: i32 = 6;
const FMT_A8: i32 = 8;
const FMT_ARGB8888: i32 = 11;
const FMT_BGRA8888: i32 = 12;
const FMT_DXT1: i32 = 13;
const FMT_DXT3: i32 = 14;
const FMT_DXT5: i32 = 15;
const FMT_BGRX8888: i32 = 16;
const FMT_BGR565: i32 = 17;
const FMT_BGRA4444: i32 = 19;
const FMT_DXT1_ONEBITALPHA: i32 = 20;
const FMT_BGRA5551: i32 = 21;
const FMT_UV88: i32 = 22;
const FMT_RGBA16161616F: i32 = 24;
const FMT_RGBA16161616: i32 = 25;

const TEXTUREFLAGS_ENVMAP: u32 = 0x0000_4000;

struct VtfHeader {
    width: u32,
    height: u32,
    depth: usize,
    flags: u32,
    num_frames: usize,
    image_fmt: i32,
    mip_count: usize,
    image_data_offset: usize,
    faces: usize,
}

fn parse_vtf_header(bytes: &[u8]) -> Option<VtfHeader> {
    if bytes.len() < 64 || &bytes[0..4] != b"VTF\0" {
        return None;
    }
    let ver_major = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let ver_minor = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    if ver_major != 7 {
        return None;
    }
    let header_size = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let width = u16::from_le_bytes(bytes[16..18].try_into().ok()?) as u32;
    let height = u16::from_le_bytes(bytes[18..20].try_into().ok()?) as u32;
    let flags = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
    let num_frames = u16::from_le_bytes(bytes[24..26].try_into().ok()?).max(1) as usize;
    let image_fmt = i32::from_le_bytes(bytes[52..56].try_into().ok()?);
    let mip_count = bytes[56].max(1) as usize;
    let lowres_fmt = i32::from_le_bytes(bytes[57..61].try_into().ok()?);
    let lowres_w = bytes[61] as u32;
    let lowres_h = bytes[62] as u32;

    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return None;
    }

    let depth = if ver_minor >= 2 && bytes.len() >= 65 {
        u16::from_le_bytes(bytes[63..65].try_into().ok()?).max(1) as usize
    } else {
        1
    };

    let image_data_offset = if ver_minor >= 3 && bytes.len() >= 80 {
        let num_resources = u32::from_le_bytes(bytes[68..72].try_into().ok()?) as usize;
        let mut found = None;
        let dict_start = 80usize;
        for i in 0..num_resources.min(32) {
            let off = dict_start + i * 8;
            if off + 8 > bytes.len() {
                break;
            }
            // VTF_LEGACY_RSRC_IMAGE = [0x30, 0x00, 0x00, flags]
            if bytes[off] == 0x30 && bytes[off + 1] == 0x00 && bytes[off + 2] == 0x00 {
                let res_off = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
                found = Some(res_off);
                break;
            }
        }
        found.unwrap_or(header_size)
    } else {
        let low_size = if lowres_w > 0 && lowres_h > 0 && lowres_fmt >= 0 {
            mip_byte_size(lowres_w, lowres_h, lowres_fmt).unwrap_or(0)
        } else {
            0
        };
        header_size + low_size
    };

    if image_data_offset >= bytes.len() {
        return None;
    }

    // Detect 6 vs 7 cubemap faces (VTF v7.1–v7.4 stores a 7th spheremap face; v7.5 dropped it).
    let faces = if (flags & TEXTUREFLAGS_ENVMAP) != 0 {
        let mut single_face_stack = 0usize;
        for mip in 0..mip_count {
            let mw = (width >> mip).max(1);
            let mh = (height >> mip).max(1);
            let md = (depth >> mip).max(1);
            single_face_stack += mip_byte_size(mw, mh, image_fmt)? * md;
        }
        let avail = bytes.len() - image_data_offset;
        if ver_minor < 5 && single_face_stack > 0 && avail >= single_face_stack * 7 * num_frames {
            7usize
        } else {
            6usize
        }
    } else {
        1usize
    };

    Some(VtfHeader {
        width,
        height,
        depth,
        flags,
        num_frames,
        image_fmt,
        mip_count,
        image_data_offset,
        faces,
    })
}

/// Decode a VTF file (full resolution + full mipmap chain, frame 0, face 0) into an sRGB color texture.
pub fn decode_vtf(bytes: &[u8]) -> Option<DecodedVtf> {
    decode_vtf_with_srgb(bytes, true)
}

/// Decode a VTF file into a linear (UNORM or RGBA16F) texture for `$bumpmap`, `$ssbump`,
/// `$lightwarptexture`, `$phongexponenttexture`, `$detail`, and `$blendmodulatetexture`.
pub fn decode_vtf_linear(bytes: &[u8]) -> Option<DecodedVtf> {
    decode_vtf_with_srgb(bytes, false)
}

/// Decode a 2D VTF texture with full mipmap chain (up to full native 2048/4096 resolution!).
fn decode_vtf_with_srgb(bytes: &[u8], srgb: bool) -> Option<DecodedVtf> {
    let hdr = parse_vtf_header(bytes)?;

    // Walk mips from smallest (`mip_count - 1`) up to mip 0 as laid out in VTF files.
    let mut raw_mips: Vec<(u32, u32, usize, usize)> = Vec::with_capacity(hdr.mip_count);
    let mut cursor = hdr.image_data_offset;
    for mip in (0..hdr.mip_count).rev() {
        let mw = (hdr.width >> mip).max(1);
        let mh = (hdr.height >> mip).max(1);
        let md = (hdr.depth >> mip).max(1);
        let slice_sz = mip_byte_size(mw, mh, hdr.image_fmt)?;
        let total_mip_sz = slice_sz * md * hdr.faces * hdr.num_frames;
        if cursor + slice_sz > bytes.len() {
            break;
        }
        raw_mips.push((mw, mh, cursor, slice_sz));
        cursor += total_mip_sz;
    }
    if raw_mips.is_empty() {
        return None;
    }

    // Reverse so index 0 is largest mip (mip 0), down to smallest mip.
    // Cap only truly gigantic >2048 textures to 2048 so VRAM stays tidy while keeping all vanilla TF2 res (<=2048) 1:1.
    let mut chain: Vec<(u32, u32, usize, usize)> = raw_mips
        .into_iter()
        .rev()
        .skip_while(|&(mw, mh, _, _)| mw > 2048 || mh > 2048)
        .collect();
    if chain.is_empty() {
        return None;
    }

    let (base_w, base_h, _, _) = chain[0];
    let is_bc = matches!(
        hdr.image_fmt,
        FMT_DXT1 | FMT_DXT1_ONEBITALPHA | FMT_DXT3 | FMT_DXT5
    );
    let use_bc_direct = is_bc && base_w >= 4 && base_h >= 4 && (base_w % 4 == 0) && (base_h % 4 == 0);
    let is_fp16 = hdr.image_fmt == FMT_RGBA16161616F;

    // Validate expected halving sequence so Vulkan mip chain is strictly well-formed.
    let mut valid_chain = Vec::with_capacity(chain.len());
    let mut exp_w = base_w;
    let mut exp_h = base_h;
    for &(mw, mh, off, sz) in &chain {
        if mw != exp_w || mh != exp_h {
            break;
        }
        valid_chain.push((mw, mh, off, sz));
        if exp_w == 1 && exp_h == 1 {
            break;
        }
        exp_w = (exp_w >> 1).max(1);
        exp_h = (exp_h >> 1).max(1);
    }
    chain = valid_chain;

    if use_bc_direct {
        let format = match (hdr.image_fmt, srgb) {
            (FMT_DXT1 | FMT_DXT1_ONEBITALPHA, true) => GpuTexFormat::Bc1RgbaSrgb,
            (FMT_DXT3, true) => GpuTexFormat::Bc2Srgb,
            (FMT_DXT5, true) => GpuTexFormat::Bc3Srgb,
            (FMT_DXT1 | FMT_DXT1_ONEBITALPHA, false) => GpuTexFormat::Bc1RgbaUnorm,
            (FMT_DXT3, false) => GpuTexFormat::Bc2Unorm,
            (FMT_DXT5, false) => GpuTexFormat::Bc3Unorm,
            _ => unreachable!(),
        };
        let total: usize = chain.iter().map(|&(_, _, _, sz)| sz).sum();
        let mut data = Vec::with_capacity(total);
        let mut mips = Vec::with_capacity(chain.len());
        for (mw, mh, off, sz) in chain {
            let dst_off = data.len();
            data.extend_from_slice(&bytes[off..off + sz]);
            mips.push(DecodedMip {
                width: mw,
                height: mh,
                offset: dst_off,
                size: sz,
            });
        }
        return Some(DecodedVtf {
            width: base_w,
            height: base_h,
            format,
            data,
            mips,
        });
    }

    if is_fp16 {
        let total: usize = chain.iter().map(|&(_, _, _, sz)| sz).sum();
        let mut data = Vec::with_capacity(total);
        let mut mips = Vec::with_capacity(chain.len());
        for (mw, mh, off, sz) in chain {
            let dst_off = data.len();
            data.extend_from_slice(&bytes[off..off + sz]);
            mips.push(DecodedMip {
                width: mw,
                height: mh,
                offset: dst_off,
                size: sz,
            });
        }
        return Some(DecodedVtf {
            width: base_w,
            height: base_h,
            format: GpuTexFormat::Rgba16Sfloat,
            data,
            mips,
        });
    }

    // Fast direct-copy path for native RGBA8888 / BGRA8888 / BGRX8888 (zero swizzle, zero temp Vecs!)
    if matches!(hdr.image_fmt, FMT_RGBA8888 | FMT_BGRA8888 | FMT_BGRX8888) {
        let total: usize = chain.iter().map(|&(_, _, _, sz)| sz).sum();
        let mut data = Vec::with_capacity(total);
        let mut mips = Vec::with_capacity(chain.len());
        if hdr.image_fmt == FMT_BGRX8888 {
            for (mw, mh, off, sz) in chain {
                let src = bytes.get(off..off + sz)?;
                let dst_off = data.len();
                let n = sz & !3;
                data.reserve(n);
                let spare = &mut data.spare_capacity_mut()[..n];
                for (s, d) in src.chunks_exact(4).zip(spare.chunks_exact_mut(4)) {
                    d[0].write(s[0]);
                    d[1].write(s[1]);
                    d[2].write(s[2]);
                    d[3].write(255);
                }
                // SAFETY: Every byte in `0..n` was written above.
                unsafe { data.set_len(dst_off + n); }
                mips.push(DecodedMip {
                    width: mw,
                    height: mh,
                    offset: dst_off,
                    size: n,
                });
            }
        } else {
            for (mw, mh, off, sz) in chain {
                let dst_off = data.len();
                data.extend_from_slice(bytes.get(off..off + sz)?);
                mips.push(DecodedMip {
                    width: mw,
                    height: mh,
                    offset: dst_off,
                    size: sz,
                });
            }
        }
        let format = match (hdr.image_fmt, srgb) {
            (FMT_RGBA8888, true) => GpuTexFormat::Rgba8Srgb,
            (FMT_RGBA8888, false) => GpuTexFormat::Rgba8Unorm,
            (FMT_BGRA8888 | FMT_BGRX8888, true) => GpuTexFormat::Bgra8Srgb,
            (FMT_BGRA8888 | FMT_BGRX8888, false) => GpuTexFormat::Bgra8Unorm,
            _ => unreachable!(),
        };
        return Some(DecodedVtf {
            width: base_w,
            height: base_h,
            format,
            data,
            mips,
        });
    }

    // Uncompressed (or small <4px BC) -> convert each mip directly into a single pre-allocated RGBA8 buffer
    let total_rgba: usize = chain
        .iter()
        .map(|&(mw, mh, _, _)| (mw as usize) * (mh as usize) * 4)
        .sum();
    let mut data = Vec::with_capacity(total_rgba);
    let mut mips = Vec::with_capacity(chain.len());
    for (mw, mh, off, sz) in chain {
        let raw = bytes.get(off..off + sz)?;
        let dst_off = data.len();
        convert_slice_into_rgba8(raw, mw, mh, hdr.image_fmt, &mut data)?;
        let len = data.len() - dst_off;
        mips.push(DecodedMip {
            width: mw,
            height: mh,
            offset: dst_off,
            size: len,
        });
    }

    Some(DecodedVtf {
        width: base_w,
        height: base_h,
        format: if srgb {
            GpuTexFormat::Rgba8Srgb
        } else {
            GpuTexFormat::Rgba8Unorm
        },
        data,
        mips,
    })
}

/// Decode a baked BSP `env_cubemap` VTF (`TEXTUREFLAGS_ENVMAP`) into 6 contiguous cube faces per mip.
pub fn decode_vtf_cubemap(bytes: &[u8]) -> Option<DecodedCubemap> {
    let hdr = parse_vtf_header(bytes)?;
    if (hdr.flags & TEXTUREFLAGS_ENVMAP) == 0 || hdr.width != hdr.height || hdr.faces < 6 {
        return None;
    }

    let mut raw_mips: Vec<(u32, usize, usize)> = Vec::with_capacity(hdr.mip_count);
    let mut cursor = hdr.image_data_offset;
    for mip in (0..hdr.mip_count).rev() {
        let ms = (hdr.width >> mip).max(1);
        let md = (hdr.depth >> mip).max(1);
        let slice_sz = mip_byte_size(ms, ms, hdr.image_fmt)?;
        let total_mip_sz = slice_sz * md * hdr.faces * hdr.num_frames;
        if cursor + slice_sz * 6 > bytes.len() {
            break;
        }
        raw_mips.push((ms, cursor, slice_sz));
        cursor += total_mip_sz;
    }
    if raw_mips.is_empty() {
        return None;
    }
    raw_mips.reverse();

    let base_s = raw_mips[0].0;
    let is_bc = matches!(
        hdr.image_fmt,
        FMT_DXT1 | FMT_DXT1_ONEBITALPHA | FMT_DXT3 | FMT_DXT5
    );
    let use_bc_direct = is_bc && base_s >= 4 && (base_s % 4 == 0);
    let is_fp16 = hdr.image_fmt == FMT_RGBA16161616F;

    let mut valid = Vec::with_capacity(raw_mips.len());
    let mut exp_s = base_s;
    for &(ms, off, slice_sz) in &raw_mips {
        if ms != exp_s {
            break;
        }
        valid.push((ms, off, slice_sz));
        if exp_s == 1 {
            break;
        }
        exp_s = (exp_s >> 1).max(1);
    }

    let mut data = Vec::new();
    let mut mips = Vec::with_capacity(valid.len());
    let format = if is_fp16 {
        GpuTexFormat::Rgba16Sfloat
    } else if use_bc_direct {
        match hdr.image_fmt {
            FMT_DXT1 | FMT_DXT1_ONEBITALPHA => GpuTexFormat::Bc1RgbaSrgb,
            FMT_DXT3 => GpuTexFormat::Bc2Srgb,
            FMT_DXT5 => GpuTexFormat::Bc3Srgb,
            _ => unreachable!(),
        }
    } else {
        GpuTexFormat::Rgba8Srgb
    };

    for (ms, off, slice_sz) in valid {
        let dst_off = data.len();
        if is_fp16 || use_bc_direct {
            // In VTF layout, frame 0's 6 faces (+X, -X, +Y, -Y, +Z, -Z) are stored contiguously!
            data.extend_from_slice(&bytes[off..off + slice_sz * 6]);
        } else {
            for face in 0..6 {
                let f_off = off + face * slice_sz;
                let rgba = convert_slice_to_rgba8(&bytes[f_off..f_off + slice_sz], ms, ms, hdr.image_fmt)?;
                data.extend_from_slice(&rgba);
            }
        }
        let len = data.len() - dst_off;
        mips.push(DecodedMip {
            width: ms,
            height: ms,
            offset: dst_off,
            size: len,
        });
    }

    Some(DecodedCubemap {
        size: base_s,
        format,
        data,
        mips,
    })
}

/// Multi-frame animated VTF packed into a 2D GPU tile atlas with wrap-seamless cell borders
/// (e.g. `effects/tiledfire/fireLayeredSlowTiled512.vtf`: 121 × 64×64 frames -> 11×11 grid of 68×68 cells).
#[derive(Debug, Clone)]
pub struct DecodedAnimAtlas {
    pub vtf: DecodedVtf,
    pub frame_count: u32,
    pub cols: u32,
    pub rows: u32,
}

/// Shared process-wide cache for `materials/effects/tiledfire/firelayeredslowtiled512.vtf`
/// so `BaseModelCache::build` and `ParticleBank::load_from_tf_dir` decode the 121-frame atlas ONCE.
pub fn shared_fire_layered_atlas(
    tf_dir: &std::path::Path,
    assets: &crate::vpk::AssetStore,
) -> Option<(std::sync::Arc<DecodedVtf>, u32)> {
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<Option<(std::path::PathBuf, Arc<DecodedVtf>, u32)>>> =
        OnceLock::new();
    let mtx = CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = mtx.lock().unwrap();
    if let Some((ref cached_dir, ref vtf, meta)) = *guard {
        if cached_dir == tf_dir {
            return Some((Arc::clone(vtf), meta));
        }
    }
    let raw = assets.read_file("materials/effects/tiledfire/firelayeredslowtiled512.vtf")?;
    let atlas = decode_vtf_animated_atlas(&raw, true, 2)?;
    let meta = ((atlas.cols & 0xFFFF) << 16) | (atlas.frame_count & 0xFFFF);
    let vtf = Arc::new(atlas.vtf);
    *guard = Some((tf_dir.to_path_buf(), Arc::clone(&vtf), meta));
    Some((vtf, meta))
}

/// Decode all mip-0 animation frames of a multi-frame VTF into a wrap-bordered 2D RGBA8 GPU atlas
/// so shaders can sample any frame seamlessly with hardware bilinear filtering and zero cell bleed.
pub fn decode_vtf_animated_atlas(
    bytes: &[u8],
    srgb: bool,
    border_px: u32,
) -> Option<DecodedAnimAtlas> {
    let hdr = parse_vtf_header(bytes)?;
    let mut last_valid: Option<(u32, u32, usize, usize, usize)> = None;
    let mut cursor = hdr.image_data_offset;
    for mip in (0..hdr.mip_count).rev() {
        let mw = (hdr.width >> mip).max(1);
        let mh = (hdr.height >> mip).max(1);
        let md = (hdr.depth >> mip).max(1);
        let slice_sz = mip_byte_size(mw, mh, hdr.image_fmt)?;
        let frame_stride = slice_sz * md * hdr.faces;
        let total_mip_sz = frame_stride * hdr.num_frames;
        if cursor + slice_sz > bytes.len() {
            break;
        }
        last_valid = Some((mw, mh, cursor, slice_sz, frame_stride));
        cursor += total_mip_sz;
    }
    let (tw, th, mip0_off, slice_sz, frame_stride) = last_valid?;
    let max_frames = hdr.num_frames.min(256);
    // Cap atlas size to <= 4096px
    let border = border_px.min(4);
    let cell_w = tw + border * 2;
    let cell_h = th + border * 2;
    let cols = ((max_frames as f32).sqrt().ceil() as u32).max(1);
    let rows = ((max_frames as u32) + cols - 1) / cols;
    let atlas_w = cols * cell_w;
    let atlas_h = rows * cell_h;
    if atlas_w > 4096 || atlas_h > 4096 {
        return None;
    }

    let mut atlas = vec![0u8; (atlas_w as usize) * (atlas_h as usize) * 4];
    let mut frame_rgba = Vec::with_capacity((tw as usize) * (th as usize) * 4);
    let mut decoded_frames = 0u32;

    for fi in 0..max_frames {
        let foff = mip0_off + fi * frame_stride;
        let Some(raw) = bytes.get(foff..foff + slice_sz) else {
            break;
        };
        frame_rgba.clear();
        convert_slice_into_rgba8(raw, tw, th, hdr.image_fmt, &mut frame_rgba)?;
        let col = (fi as u32) % cols;
        let row = (fi as u32) / cols;
        let dst_x0 = (col * cell_w) as usize;
        let dst_y0 = (row * cell_h) as usize;
        let b = border as i32;
        let bu = border as usize;
        let tw_u = tw as usize;
        let tw_i = tw as i32;
        let th_i = th as i32;
        let row_bytes = tw_u * 4;
        let border_bytes = bu * 4;
        for py in 0..cell_h as usize {
            let sy = (py as i32 - b).rem_euclid(th_i) as usize;
            let src_row = sy * row_bytes;
            let dst_row = (dst_y0 + py) * (atlas_w as usize) * 4 + dst_x0 * 4;
            if tw_u >= bu {
                if border_bytes > 0 {
                    // Left wrap border (last `border` pixels of source row)
                    atlas[dst_row..dst_row + border_bytes].copy_from_slice(
                        &frame_rgba[src_row + row_bytes - border_bytes..src_row + row_bytes],
                    );
                }
                // Interior pixels (bulk memcpy)
                atlas[dst_row + border_bytes..dst_row + border_bytes + row_bytes]
                    .copy_from_slice(&frame_rgba[src_row..src_row + row_bytes]);
                if border_bytes > 0 {
                    // Right wrap border (first `border` pixels of source row)
                    let r_dst = dst_row + border_bytes + row_bytes;
                    atlas[r_dst..r_dst + border_bytes]
                        .copy_from_slice(&frame_rgba[src_row..src_row + border_bytes]);
                }
            } else {
                for px in 0..cell_w as usize {
                    let sx = (px as i32 - b).rem_euclid(tw_i) as usize;
                    let s = src_row + sx * 4;
                    let d = dst_row + px * 4;
                    atlas[d..d + 4].copy_from_slice(&frame_rgba[s..s + 4]);
                }
            }
        }
        decoded_frames += 1;
    }
    if decoded_frames == 0 {
        return None;
    }
    let vtf = DecodedVtf::solid_rgba8(atlas_w, atlas_h, atlas, srgb);
    Some(DecodedAnimAtlas {
        vtf,
        frame_count: decoded_frames,
        cols,
        rows,
    })
}

/// Decode mip 0 of any VTF (including DXT1/DXT3/DXT5) to CPU RGBA8 for egui HUD / killfeed atlases.
pub fn decode_vtf_to_rgba8(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let hdr = parse_vtf_header(bytes)?;
    let mut last_valid: Option<(u32, u32, usize, usize)> = None;
    let mut cursor = hdr.image_data_offset;
    for mip in (0..hdr.mip_count).rev() {
        let mw = (hdr.width >> mip).max(1);
        let mh = (hdr.height >> mip).max(1);
        let md = (hdr.depth >> mip).max(1);
        let slice_sz = mip_byte_size(mw, mh, hdr.image_fmt)?;
        let total_mip_sz = slice_sz * md * hdr.faces * hdr.num_frames;
        if cursor + slice_sz > bytes.len() {
            break;
        }
        last_valid = Some((mw, mh, cursor, slice_sz));
        cursor += total_mip_sz;
    }
    let (w, h, off, sz) = last_valid?;
    let raw = bytes.get(off..off + sz)?;
    let rgba = convert_slice_to_rgba8(raw, w, h, hdr.image_fmt)?;
    Some((w, h, rgba))
}

fn convert_slice_to_rgba8(raw: &[u8], w: u32, h: u32, fmt: i32) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
    convert_slice_into_rgba8(raw, w, h, fmt, &mut out)?;
    Some(out)
}

fn convert_slice_into_rgba8(
    raw: &[u8],
    w: u32,
    h: u32,
    fmt: i32,
    out: &mut Vec<u8>,
) -> Option<()> {
    let px = (w as usize) * (h as usize);
    match fmt {
        FMT_DXT1 | FMT_DXT1_ONEBITALPHA => {
            out.extend_from_slice(&decompress_bc1(raw, w, h));
            Some(())
        }
        FMT_DXT3 => {
            out.extend_from_slice(&decompress_bc2(raw, w, h));
            Some(())
        }
        FMT_DXT5 => {
            out.extend_from_slice(&decompress_bc3(raw, w, h));
            Some(())
        }
        FMT_RGBA8888 => {
            out.extend_from_slice(raw.get(..px * 4)?);
            Some(())
        }
        FMT_BGRA8888 => {
            let src = raw.get(..px * 4)?;
            let base = out.len();
            out.reserve(px * 4);
            let dst = &mut out.spare_capacity_mut()[..px * 4];
            for (c, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                d[0].write(c[2]);
                d[1].write(c[1]);
                d[2].write(c[0]);
                d[3].write(c[3]);
            }
            unsafe { out.set_len(base + px * 4); }
            Some(())
        }
        FMT_BGRX8888 => {
            let src = raw.get(..px * 4)?;
            let base = out.len();
            out.reserve(px * 4);
            let dst = &mut out.spare_capacity_mut()[..px * 4];
            for (c, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                d[0].write(c[2]);
                d[1].write(c[1]);
                d[2].write(c[0]);
                d[3].write(255);
            }
            unsafe { out.set_len(base + px * 4); }
            Some(())
        }
        FMT_ABGR8888 => {
            let src = raw.get(..px * 4)?;
            let base = out.len();
            out.reserve(px * 4);
            let dst = &mut out.spare_capacity_mut()[..px * 4];
            for (c, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                d[0].write(c[3]);
                d[1].write(c[2]);
                d[2].write(c[1]);
                d[3].write(c[0]);
            }
            unsafe { out.set_len(base + px * 4); }
            Some(())
        }
        FMT_ARGB8888 => {
            let src = raw.get(..px * 4)?;
            let base = out.len();
            out.reserve(px * 4);
            let dst = &mut out.spare_capacity_mut()[..px * 4];
            for (c, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                d[0].write(c[1]);
                d[1].write(c[2]);
                d[2].write(c[3]);
                d[3].write(c[0]);
            }
            unsafe { out.set_len(base + px * 4); }
            Some(())
        }
        FMT_RGB888 => {
            let src = raw.get(..px * 3)?;
            let base = out.len();
            out.reserve(px * 4);
            let dst = &mut out.spare_capacity_mut()[..px * 4];
            for (c, d) in src.chunks_exact(3).zip(dst.chunks_exact_mut(4)) {
                d[0].write(c[0]);
                d[1].write(c[1]);
                d[2].write(c[2]);
                d[3].write(255);
            }
            unsafe { out.set_len(base + px * 4); }
            Some(())
        }
        FMT_BGR888 => {
            let src = raw.get(..px * 3)?;
            let base = out.len();
            out.reserve(px * 4);
            let dst = &mut out.spare_capacity_mut()[..px * 4];
            for (c, d) in src.chunks_exact(3).zip(dst.chunks_exact_mut(4)) {
                d[0].write(c[2]);
                d[1].write(c[1]);
                d[2].write(c[0]);
                d[3].write(255);
            }
            unsafe { out.set_len(base + px * 4); }
            Some(())
        }
        FMT_RGB565 => {
            out.reserve(px * 4);
            for c in raw.get(..px * 2)?.chunks_exact(2) {
                let v = u16::from_le_bytes([c[0], c[1]]);
                let r = (((v >> 11) & 31) * 255 / 31) as u8;
                let g = (((v >> 5) & 63) * 255 / 63) as u8;
                let b = ((v & 31) * 255 / 31) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
            Some(())
        }
        FMT_BGR565 => {
            out.reserve(px * 4);
            for c in raw.get(..px * 2)?.chunks_exact(2) {
                let v = u16::from_le_bytes([c[0], c[1]]);
                let b = (((v >> 11) & 31) * 255 / 31) as u8;
                let g = (((v >> 5) & 63) * 255 / 63) as u8;
                let r = ((v & 31) * 255 / 31) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
            Some(())
        }
        FMT_BGRA4444 => {
            out.reserve(px * 4);
            for c in raw.get(..px * 2)?.chunks_exact(2) {
                let v = u16::from_le_bytes([c[0], c[1]]);
                let b = ((v & 15) * 17) as u8;
                let g = (((v >> 4) & 15) * 17) as u8;
                let r = (((v >> 8) & 15) * 17) as u8;
                let a = (((v >> 12) & 15) * 17) as u8;
                out.extend_from_slice(&[r, g, b, a]);
            }
            Some(())
        }
        FMT_BGRA5551 => {
            out.reserve(px * 4);
            for c in raw.get(..px * 2)?.chunks_exact(2) {
                let v = u16::from_le_bytes([c[0], c[1]]);
                let b = ((v & 31) * 255 / 31) as u8;
                let g = (((v >> 5) & 31) * 255 / 31) as u8;
                let r = (((v >> 10) & 31) * 255 / 31) as u8;
                let a = if (v & 0x8000) != 0 { 255 } else { 0 };
                out.extend_from_slice(&[r, g, b, a]);
            }
            Some(())
        }
        FMT_I8 => {
            out.reserve(px * 4);
            for &g in raw.get(..px)? {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            Some(())
        }
        FMT_IA88 => {
            out.reserve(px * 4);
            for c in raw.get(..px * 2)?.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
            Some(())
        }
        FMT_A8 => {
            out.reserve(px * 4);
            for &a in raw.get(..px)? {
                out.extend_from_slice(&[255, 255, 255, a]);
            }
            Some(())
        }
        FMT_UV88 => {
            out.reserve(px * 4);
            for c in raw.get(..px * 2)?.chunks_exact(2) {
                // Signed 8-bit DuDv offsets -> unsigned [0..255] centered at 128
                let u = (c[0] as i8 as i16 + 128).clamp(0, 255) as u8;
                let v = (c[1] as i8 as i16 + 128).clamp(0, 255) as u8;
                out.extend_from_slice(&[u, v, 255, 255]);
            }
            Some(())
        }
        FMT_RGBA16161616 => {
            out.reserve(px * 4);
            for c in raw.get(..px * 8)?.chunks_exact(8) {
                out.extend_from_slice(&[c[1], c[3], c[5], c[7]]);
            }
            Some(())
        }
        FMT_RGBA16161616F => {
            out.reserve(px * 4);
            for c in raw.get(..px * 8)?.chunks_exact(8) {
                let r = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                let g = f16_to_f32(u16::from_le_bytes([c[2], c[3]]));
                let b = f16_to_f32(u16::from_le_bytes([c[4], c[5]]));
                let a = f16_to_f32(u16::from_le_bytes([c[6], c[7]]));
                let to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
                out.extend_from_slice(&[to_u8(r), to_u8(g), to_u8(b), (a.clamp(0.0, 1.0) * 255.0) as u8]);
            }
            Some(())
        }
        _ => None,
    }
}

#[inline]
fn decode_rgb565(c: u16) -> [u8; 3] {
    let r = (((c >> 11) & 31) as u32 * 527 + 23) >> 6;
    let g = (((c >> 5) & 63) as u32 * 259 + 33) >> 6;
    let b = ((c & 31) as u32 * 527 + 23) >> 6;
    [r as u8, g as u8, b as u8]
}

fn decode_bc_color_block(block: &[u8], four_color_always: bool) -> ([[u8; 4]; 4], u32) {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let rgb0 = decode_rgb565(c0);
    let rgb1 = decode_rgb565(c1);
    let mut pal = [[0u8; 4]; 4];
    pal[0] = [rgb0[0], rgb0[1], rgb0[2], 255];
    pal[1] = [rgb1[0], rgb1[1], rgb1[2], 255];
    if four_color_always || c0 > c1 {
        for ch in 0..3 {
            pal[2][ch] = ((2 * rgb0[ch] as u32 + rgb1[ch] as u32 + 1) / 3) as u8;
            pal[3][ch] = ((rgb0[ch] as u32 + 2 * rgb1[ch] as u32 + 1) / 3) as u8;
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for ch in 0..3 {
            pal[2][ch] = ((rgb0[ch] as u32 + rgb1[ch] as u32) / 2) as u8;
        }
        pal[2][3] = 255;
        pal[3] = [0, 0, 0, 0];
    }
    let bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    (pal, bits)
}

fn decompress_bc1(raw: &[u8], w: u32, h: u32) -> Vec<u8> {
    let bw = ((w + 3) / 4).max(1) as usize;
    let bh = ((h + 3) / 4).max(1) as usize;
    let mut out = vec![0u8; (w * h * 4) as usize];
    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * 8;
            if off + 8 > raw.len() {
                continue;
            }
            let (pal, bits) = decode_bc_color_block(&raw[off..off + 8], false);
            for py in 0..4 {
                let y = by * 4 + py;
                if y >= h as usize {
                    continue;
                }
                for px in 0..4 {
                    let x = bx * 4 + px;
                    if x >= w as usize {
                        continue;
                    }
                    let idx = ((bits >> (2 * (py * 4 + px))) & 3) as usize;
                    let dst = (y * w as usize + x) * 4;
                    out[dst..dst + 4].copy_from_slice(&pal[idx]);
                }
            }
        }
    }
    out
}

fn decompress_bc2(raw: &[u8], w: u32, h: u32) -> Vec<u8> {
    let bw = ((w + 3) / 4).max(1) as usize;
    let bh = ((h + 3) / 4).max(1) as usize;
    let mut out = vec![0u8; (w * h * 4) as usize];
    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * 16;
            if off + 16 > raw.len() {
                continue;
            }
            let abits = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
            let (pal, cbits) = decode_bc_color_block(&raw[off + 8..off + 16], true);
            for py in 0..4 {
                let y = by * 4 + py;
                if y >= h as usize {
                    continue;
                }
                for px in 0..4 {
                    let x = bx * 4 + px;
                    if x >= w as usize {
                        continue;
                    }
                    let p = py * 4 + px;
                    let cidx = ((cbits >> (2 * p)) & 3) as usize;
                    let a4 = ((abits >> (4 * p)) & 0xf) as u8;
                    let dst = (y * w as usize + x) * 4;
                    out[dst] = pal[cidx][0];
                    out[dst + 1] = pal[cidx][1];
                    out[dst + 2] = pal[cidx][2];
                    out[dst + 3] = a4 * 17;
                }
            }
        }
    }
    out
}

fn decompress_bc3(raw: &[u8], w: u32, h: u32) -> Vec<u8> {
    let bw = ((w + 3) / 4).max(1) as usize;
    let bh = ((h + 3) / 4).max(1) as usize;
    let mut out = vec![0u8; (w * h * 4) as usize];
    for by in 0..bh {
        for bx in 0..bw {
            let off = (by * bw + bx) * 16;
            if off + 16 > raw.len() {
                continue;
            }
            let a0 = raw[off] as u32;
            let a1 = raw[off + 1] as u32;
            let mut apal = [0u8; 8];
            apal[0] = a0 as u8;
            apal[1] = a1 as u8;
            if a0 > a1 {
                apal[2] = ((6 * a0 + a1 + 3) / 7) as u8;
                apal[3] = ((5 * a0 + 2 * a1 + 3) / 7) as u8;
                apal[4] = ((4 * a0 + 3 * a1 + 3) / 7) as u8;
                apal[5] = ((3 * a0 + 4 * a1 + 3) / 7) as u8;
                apal[6] = ((2 * a0 + 5 * a1 + 3) / 7) as u8;
                apal[7] = ((a0 + 6 * a1 + 3) / 7) as u8;
            } else {
                apal[2] = ((4 * a0 + a1 + 2) / 5) as u8;
                apal[3] = ((3 * a0 + 2 * a1 + 2) / 5) as u8;
                apal[4] = ((2 * a0 + 3 * a1 + 2) / 5) as u8;
                apal[5] = ((a0 + 4 * a1 + 2) / 5) as u8;
                apal[6] = 0;
                apal[7] = 255;
            }
            let abits: u64 = (raw[off + 2] as u64)
                | ((raw[off + 3] as u64) << 8)
                | ((raw[off + 4] as u64) << 16)
                | ((raw[off + 5] as u64) << 24)
                | ((raw[off + 6] as u64) << 32)
                | ((raw[off + 7] as u64) << 40);
            let (pal, cbits) = decode_bc_color_block(&raw[off + 8..off + 16], true);
            for py in 0..4 {
                let y = by * 4 + py;
                if y >= h as usize {
                    continue;
                }
                for px in 0..4 {
                    let x = bx * 4 + px;
                    if x >= w as usize {
                        continue;
                    }
                    let p = py * 4 + px;
                    let cidx = ((cbits >> (2 * p)) & 3) as usize;
                    let aidx = ((abits >> (3 * p)) & 7) as usize;
                    let dst = (y * w as usize + x) * 4;
                    out[dst] = pal[cidx][0];
                    out[dst + 1] = pal[cidx][1];
                    out[dst + 2] = pal[cidx][2];
                    out[dst + 3] = apal[aidx];
                }
            }
        }
    }
    out
}

/// Decode a Valve RGBS compressed-HDR skybox VTF (`$hdrcompressedTexture`) into true linear
/// `B10G11R11_UFLOAT_PACK32` (half the size of RGBA16F with full HDR range & zero wasted alpha!)
/// using Valve's exact `sky_hdr_dx9.cpp` + `sky_hdr_compressed_rgbs_ps2x.fxc`
/// decode (`linear = (rgb / 255.0) * (a / 255.0) * 8.0 * color_tint`).
pub fn decode_vtf_rgbs_hdr(bytes: &[u8], tint: [f32; 3]) -> Option<DecodedVtf> {
    let (w, h, rgba) = decode_vtf_to_rgba8(bytes)?;
    let texels = (w as usize) * (h as usize);
    let mut packed = Vec::with_capacity(texels * 4);
    let inv255 = 1.0f32 / 255.0;
    let s_r = inv255 * inv255 * 8.0 * tint[0];
    let s_g = inv255 * inv255 * 8.0 * tint[1];
    let s_b = inv255 * inv255 * 8.0 * tint[2];
    let spare = &mut packed.spare_capacity_mut()[..texels * 4];
    for (px, dst) in rgba.chunks_exact(4).zip(spare.chunks_exact_mut(4)) {
        let a = px[3] as f32;
        let r = px[0] as f32 * a * s_r;
        let g = px[1] as f32 * a * s_g;
        let b = px[2] as f32 * a * s_b;
        let b4 = pack_r11g11b10f(r, g, b).to_le_bytes();
        dst[0].write(b4[0]);
        dst[1].write(b4[1]);
        dst[2].write(b4[2]);
        dst[3].write(b4[3]);
    }
    unsafe { packed.set_len(texels * 4); }
    let size = packed.len();
    Some(DecodedVtf {
        width: w,
        height: h,
        format: GpuTexFormat::B10G11R11Ufloat,
        mips: vec![DecodedMip {
            width: w,
            height: h,
            offset: 0,
            size,
        }],
        data: packed,
    })
}

/// Convert non-negative `f32` to 11-bit unsigned float (5-bit exp bias 15, 6-bit mantissa)
/// for `VK_FORMAT_B10G11R11_UFLOAT_PACK32`.
#[inline(always)]
pub fn f32_to_ufloat11(v: f32) -> u32 {
    if !(v > 0.0) {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp > 15 {
        return 0x7bf; // max finite (65024.0)
    }
    if exp < -14 {
        if exp < -20 {
            return 0;
        }
        return (frac | 0x0080_0000) >> (-14 - exp + 17);
    }
    (((exp + 15) as u32) << 6) | (frac >> 17)
}

/// Convert non-negative `f32` to 10-bit unsigned float (5-bit exp bias 15, 5-bit mantissa)
/// for `VK_FORMAT_B10G11R11_UFLOAT_PACK32`.
#[inline(always)]
pub fn f32_to_ufloat10(v: f32) -> u32 {
    if !(v > 0.0) {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp > 15 {
        return 0x3df; // max finite (64512.0)
    }
    if exp < -14 {
        if exp < -19 {
            return 0;
        }
        return (frac | 0x0080_0000) >> (-14 - exp + 18);
    }
    (((exp + 15) as u32) << 5) | (frac >> 18)
}

/// Pack linear HDR `(r, g, b)` into Vulkan `VK_FORMAT_B10G11R11_UFLOAT_PACK32` (`u32`).
#[inline(always)]
pub fn pack_r11g11b10f(r: f32, g: f32, b: f32) -> u32 {
    f32_to_ufloat11(r) | (f32_to_ufloat11(g) << 11) | (f32_to_ufloat10(b) << 22)
}

/// Convert IEEE-754 `f32` to IEEE-754 binary16 (`u16` half-float) for `R16G16B16A16_SFLOAT` lightmaps.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp > 15 {
        if exp == 128 && frac != 0 {
            return sign | 0x7e00; // NaN
        }
        return sign | 0x7bff; // clamp to finite max half (65504.0) to avoid Inf artifacts
    }
    if exp < -14 {
        if exp < -24 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (-14 - exp + 13);
        return sign | (mant as u16);
    }
    sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn mip_byte_size(w: u32, h: u32, fmt: i32) -> Option<usize> {
    let bw = ((w + 3) / 4).max(1) as usize;
    let bh = ((h + 3) / 4).max(1) as usize;
    let px = (w as usize) * (h as usize);
    Some(match fmt {
        FMT_DXT1 | FMT_DXT1_ONEBITALPHA => bw * bh * 8,
        FMT_DXT3 | FMT_DXT5 => bw * bh * 16,
        FMT_RGBA16161616F | FMT_RGBA16161616 => px * 8,
        FMT_RGBA8888 | FMT_ABGR8888 | FMT_ARGB8888 | FMT_BGRA8888 | FMT_BGRX8888 => px * 4,
        FMT_RGB888 | FMT_BGR888 => px * 3,
        FMT_RGB565 | FMT_BGR565 | FMT_BGRA4444 | FMT_BGRA5551 | FMT_IA88 | FMT_UV88 => px * 2,
        FMT_I8 | FMT_A8 => px,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ufloat11_to_f32(bits: u32) -> f32 {
        let exp = ((bits >> 6) & 0x1f) as i32;
        let mant = (bits & 0x3f) as f32;
        if exp == 0 {
            (mant / 64.0) * 2.0f32.powi(-14)
        } else {
            (1.0 + mant / 64.0) * 2.0f32.powi(exp - 15)
        }
    }

    fn ufloat10_to_f32(bits: u32) -> f32 {
        let exp = ((bits >> 5) & 0x1f) as i32;
        let mant = (bits & 0x1f) as f32;
        if exp == 0 {
            (mant / 32.0) * 2.0f32.powi(-14)
        } else {
            (1.0 + mant / 32.0) * 2.0f32.powi(exp - 15)
        }
    }

    #[test]
    fn r11g11b10f_packing_roundtrip() {
        assert_eq!(f32_to_ufloat11(0.0), 0);
        assert_eq!(f32_to_ufloat11(-5.0), 0);
        assert_eq!(f32_to_ufloat11(f32::NAN), 0);
        assert_eq!(f32_to_ufloat10(0.0), 0);
        assert_eq!(f32_to_ufloat10(-1.0), 0);
        assert_eq!(f32_to_ufloat10(f32::NAN), 0);
        assert_eq!(f32_to_ufloat11(1e9), 0x7bf);
        assert_eq!(f32_to_ufloat10(1e9), 0x3df);

        for &v in &[0.0005f32, 0.01, 0.18, 0.55, 1.0, 2.5, 16.0, 32.0] {
            let p = pack_r11g11b10f(v, v * 0.5, v * 1.25);
            let r = ufloat11_to_f32(p & 0x7ff);
            let g = ufloat11_to_f32((p >> 11) & 0x7ff);
            let b = ufloat10_to_f32((p >> 22) & 0x3ff);
            assert!((r - v).abs() <= v * 0.03 + 1e-4, "r={r} v={v}");
            assert!((g - v * 0.5).abs() <= v * 0.02 + 1e-4, "g={g} v={v}");
            assert!((b - v * 1.25).abs() <= v * 0.05 + 1e-4, "b={b} v={v}");
        }
    }

    #[test]
    fn decode_vtf_animated_atlas_packs_multiframe_with_wrap_border() {
        // Minimal VTF v7.2 4x4 RGBA8888 with 4 frames, 1 mip
        let mut buf = vec![0u8; 64 + 4 * 4 * 4 * 4];
        buf[0..4].copy_from_slice(b"VTF\0");
        buf[4..8].copy_from_slice(&7u32.to_le_bytes());
        buf[8..12].copy_from_slice(&2u32.to_le_bytes());
        buf[12..16].copy_from_slice(&64u32.to_le_bytes());
        buf[16..18].copy_from_slice(&4u16.to_le_bytes());
        buf[18..20].copy_from_slice(&4u16.to_le_bytes());
        buf[24..26].copy_from_slice(&4u16.to_le_bytes()); // 4 frames
        buf[52..56].copy_from_slice(&0i32.to_le_bytes()); // FMT_RGBA8888
        buf[56] = 1; // 1 mip
        buf[57..61].copy_from_slice(&(-1i32).to_le_bytes()); // no lowres
        for f in 0..4usize {
            let base = 64 + f * 64;
            for p in 0..16usize {
                buf[base + p * 4] = (f * 60 + p) as u8;
                buf[base + p * 4 + 1] = 128;
                buf[base + p * 4 + 2] = 64;
                buf[base + p * 4 + 3] = 255;
            }
        }
        let atlas = decode_vtf_animated_atlas(&buf, true, 2).expect("atlas decode");
        assert_eq!(atlas.frame_count, 4);
        assert_eq!(atlas.cols, 2);
        assert_eq!(atlas.rows, 2);
        // Each cell is (4 + 4) = 8x8 -> 16x16 atlas
        assert_eq!(atlas.vtf.width, 16);
        assert_eq!(atlas.vtf.height, 16);
        assert_eq!(atlas.vtf.format, GpuTexFormat::Rgba8Srgb);
        // Frame 3 is at cell (col=1, row=1), offset (8, 8).
        // Border pixel (1, 2) inside cell should wrap to sx=3, sy=0 -> p = 3 -> R = 3*60 + 3 = 183!
        let px = 8 + 1;
        let py = 8 + 2;
        let idx = (py * 16 + px) * 4;
        assert_eq!(atlas.vtf.data[idx], 183);
    }
}
