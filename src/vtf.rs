//! From-scratch Valve Texture Format (`VTF\0` v7.0–v7.5) parser producing
//! GPU-native BC1/BC2/BC3 compressed blocks or RGBA8 texels directly for Vulkan.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuTexFormat {
    Rgba8Srgb,
    Bc1RgbaSrgb,
    Bc2Srgb,
    Bc3Srgb,
    Rgba8Unorm,
    Bc1RgbaUnorm,
    Bc2Unorm,
    Bc3Unorm,
}

#[derive(Debug, Clone)]
pub struct DecodedVtf {
    pub width: u32,
    pub height: u32,
    pub format: GpuTexFormat,
    /// Mip 0 pixel/block data (for BC formats, raw DXT blocks ready for GPU upload).
    pub data: Vec<u8>,
}

// `ImageFormat` values from `source-sdk-2013/src/public/bitmap/imageformat.h`
const FMT_RGBA8888: i32 = 0;
const FMT_ABGR8888: i32 = 1;
const FMT_RGB888: i32 = 2;
const FMT_BGR888: i32 = 3;
const FMT_I8: i32 = 5;
const FMT_ARGB8888: i32 = 11;
const FMT_BGRA8888: i32 = 12;
const FMT_DXT1: i32 = 13;
const FMT_DXT3: i32 = 14;
const FMT_DXT5: i32 = 15;
const FMT_BGRX8888: i32 = 16;
const FMT_DXT1_ONEBITALPHA: i32 = 20;

const TEXTUREFLAGS_ENVMAP: u32 = 0x0000_4000;

/// Decode mip 0 (frame 0, face 0) of a VTF file into a Vulkan-uploadable sRGB color texture.
pub fn decode_vtf(bytes: &[u8]) -> Option<DecodedVtf> {
    decode_vtf_with_srgb(bytes, true)
}

/// Decode a VTF file into a linear (UNORM) texture for `$bumpmap` / `$ssbump` normal maps.
pub fn decode_vtf_linear(bytes: &[u8]) -> Option<DecodedVtf> {
    decode_vtf_with_srgb(bytes, false)
}

fn decode_vtf_with_srgb(bytes: &[u8], srgb: bool) -> Option<DecodedVtf> {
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

    let faces = if (flags & TEXTUREFLAGS_ENVMAP) != 0 {
        // v7.5+ dropped the 7th spheremap face; v7.1..7.4 has 7 if startFrame==0xFFFF? Use 6.
        6usize
    } else {
        1usize
    };

    // Locate the start of the high-res mipmap stack
    let mut image_data_offset = if ver_minor >= 3 && bytes.len() >= 80 {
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

    // Walk mips from smallest (`mip_count - 1`) up to mip 0.
    // Pick the largest mip <= 512x512 (or mip 0 if <= 512) to keep startup & VRAM lightning fast,
    // while keeping BC dimensions multiples of 4!
    let mut mip_offsets: Vec<(u32, u32, usize, usize)> = Vec::with_capacity(mip_count);
    for mip in (0..mip_count).rev() {
        let mw = (width >> mip).max(1);
        let mh = (height >> mip).max(1);
        let md = (depth >> mip).max(1);
        let slice_sz = mip_byte_size(mw, mh, image_fmt)?;
        let total_mip_sz = slice_sz * md * faces * num_frames;
        if image_data_offset + slice_sz > bytes.len() {
            break;
        }
        mip_offsets.push((mw, mh, image_data_offset, slice_sz));
        image_data_offset += total_mip_sz;
    }

    // Choose highest-res valid mip (preferring <= 512x512 for fast load, fallback to largest available)
    let &(w, h, off, sz) = mip_offsets
        .iter()
        .rev()
        .find(|&&(mw, mh, _, _)| mw <= 512 && mh <= 512)
        .or_else(|| mip_offsets.last())?;

    let raw = bytes.get(off..off + sz)?;

    // BC1/BC2/BC3 upload directly to Vulkan if width & height are multiples of 4 (or >= 4)
    let is_bc = matches!(
        image_fmt,
        FMT_DXT1 | FMT_DXT1_ONEBITALPHA | FMT_DXT3 | FMT_DXT5
    );
    if is_bc && w >= 4 && h >= 4 && (w % 4 == 0) && (h % 4 == 0) {
        let format = match (image_fmt, srgb) {
            (FMT_DXT1 | FMT_DXT1_ONEBITALPHA, true) => GpuTexFormat::Bc1RgbaSrgb,
            (FMT_DXT3, true) => GpuTexFormat::Bc2Srgb,
            (FMT_DXT5, true) => GpuTexFormat::Bc3Srgb,
            (FMT_DXT1 | FMT_DXT1_ONEBITALPHA, false) => GpuTexFormat::Bc1RgbaUnorm,
            (FMT_DXT3, false) => GpuTexFormat::Bc2Unorm,
            (FMT_DXT5, false) => GpuTexFormat::Bc3Unorm,
            _ => unreachable!(),
        };
        return Some(DecodedVtf {
            width: w,
            height: h,
            format,
            data: raw.to_vec(),
        });
    }

    // Uncompressed formats -> convert to RGBA8
    let px = (w * h) as usize;
    let mut rgba = Vec::with_capacity(px * 4);
    match image_fmt {
        FMT_RGBA8888 => rgba.extend_from_slice(&raw[..px * 4]),
        FMT_BGRA8888 => {
            for c in raw.chunks_exact(4) {
                rgba.extend_from_slice(&[c[2], c[1], c[0], c[3]]);
            }
        }
        FMT_BGRX8888 => {
            for c in raw.chunks_exact(4) {
                rgba.extend_from_slice(&[c[2], c[1], c[0], 255]);
            }
        }
        FMT_ABGR8888 => {
            for c in raw.chunks_exact(4) {
                rgba.extend_from_slice(&[c[3], c[2], c[1], c[0]]);
            }
        }
        FMT_ARGB8888 => {
            for c in raw.chunks_exact(4) {
                rgba.extend_from_slice(&[c[1], c[2], c[3], c[0]]);
            }
        }
        FMT_RGB888 => {
            for c in raw.chunks_exact(3) {
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        FMT_BGR888 => {
            for c in raw.chunks_exact(3) {
                rgba.extend_from_slice(&[c[2], c[1], c[0], 255]);
            }
        }
        FMT_I8 => {
            for &g in raw {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        _ => return None,
    }

    Some(DecodedVtf {
        width: w,
        height: h,
        format: if srgb {
            GpuTexFormat::Rgba8Srgb
        } else {
            GpuTexFormat::Rgba8Unorm
        },
        data: rgba,
    })
}

fn mip_byte_size(w: u32, h: u32, fmt: i32) -> Option<usize> {
    let bw = ((w + 3) / 4).max(1) as usize;
    let bh = ((h + 3) / 4).max(1) as usize;
    let px = (w as usize) * (h as usize);
    Some(match fmt {
        FMT_DXT1 | FMT_DXT1_ONEBITALPHA => bw * bh * 8,
        FMT_DXT3 | FMT_DXT5 => bw * bh * 16,
        FMT_RGBA8888 | FMT_ABGR8888 | FMT_ARGB8888 | FMT_BGRA8888 | FMT_BGRX8888 => px * 4,
        FMT_RGB888 | FMT_BGR888 => px * 3,
        FMT_I8 => px,
        _ => return None,
    })
}
