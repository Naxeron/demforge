//! Zero-dependency, zero-copy memory-mapped binary disk caches for DemForge.
//!
//! Layout of every cache file:
//! - 32-byte header (`[magic: 8B][version: u32][flags: u32][payload_len: u64][fingerprint: u64]`)
//! - Payload stream written sequentially with 8/16-byte aligned bulk POD vectors and raw GPU texture
//!   slices so `BinReader` can materialize `TexBytes::Mmap` views directly from the OS page cache
//!   with zero heap allocation and zero extra memcpy.
//!
//! Safety & freshness:
//! - Every cache validates exact magic, ABI version, flags, exact payload length, and 64-bit source
//!   fingerprint (`path + size + mtime`). Any mismatch or truncation silently falls back to cold load.
//! - Writes go to `<file>.tmp.<pid>.<seq>` and atomically `rename()` into place on a low-priority
//!   background writer thread that pauses during active demo loads so cold loads pay ~0 ms overhead.
//! - Set `DEMFORGE_NO_CACHE=1` to disable all cache reads and writes, or `DEMFORGE_CACHE_DIR=<path>`
//!   to override the cache directory (`$XDG_CACHE_HOME/demforge/bin_v1` / `$HOME/.cache/demforge/bin_v1`).

use crate::mmap::{hint_hugepage, MappedFile};
use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

pub const CACHE_ABI_VERSION: u32 = 4;
pub const CACHE_FLAGS: u32 = 0xDFCA_CE01;
pub const HEADER_SIZE: usize = 32;

/// Return `true` unless `DEMFORGE_NO_CACHE` is set to a truthy value (`1`, `true`, `yes`).
#[inline]
pub fn enabled() -> bool {
    match std::env::var_os("DEMFORGE_NO_CACHE") {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            let t = s.trim();
            t.is_empty() || t == "0" || t.eq_ignore_ascii_case("false")
        }
    }
}

/// Resolve the root directory for DemForge binary caches (`bin_v1`).
pub fn cache_dir() -> Option<PathBuf> {
    if !enabled() {
        return None;
    }
    if let Some(custom) = std::env::var_os("DEMFORGE_CACHE_DIR") {
        if !custom.is_empty() {
            return Some(PathBuf::from(custom));
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("demforge").join("bin_v1"));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home).join(".cache").join("demforge").join("bin_v1"));
        }
    }
    None
}

/// Build a canonical cache file path `<cache_dir>/<prefix>_<key:016x>.<ext>`.
pub fn cache_path(prefix: &str, key: u64, ext: &str) -> Option<PathBuf> {
    let dir = cache_dir()?;
    Some(dir.join(format!("{prefix}_{key:016x}.{ext}")))
}

// =============================================================================
// 64-BIT COLLISION-RESISTANT FINGERPRINT HASHER (FNV-1a + SplitMix64)
// =============================================================================

#[derive(Clone, Copy, Debug)]
pub struct Hasher64 {
    state: u64,
}

impl Default for Hasher64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher64 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: 0xcbf2_9ce4_8422_2325,
        }
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        let mut x = v ^ self.state.rotate_left(13);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.state = x ^ (x >> 31);
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.write_u64(if v { 0x9e37_79b9_7f4a_7c15 } else { 0x517c_c1b7_2722_0a95 });
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.write_u64(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.write_u64(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    #[inline]
    pub fn write_path(&mut self, p: &Path) {
        self.write_bytes(p.as_os_str().as_encoded_bytes());
    }

    /// Hash `(exists, len, mtime_secs, mtime_nanos)` of `path` (safe when missing).
    pub fn write_file_meta_opt(&mut self, path: &Path) -> bool {
        self.write_path(path);
        match std::fs::metadata(path) {
            Ok(meta) => {
                self.write_u64(1);
                self.write_u64(meta.len());
                if let Ok(mtime) = meta.modified() {
                    if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                        self.write_u64(dur.as_secs());
                        self.write_u64(dur.subsec_nanos() as u64);
                    }
                }
                true
            }
            Err(_) => {
                self.write_u64(0);
                false
            }
        }
    }

    #[inline]
    pub fn finish(mut self) -> u64 {
        self.write_u64(0xa076_1d64_78bd_642f);
        self.state
    }
}

/// Fingerprint a specific existing file by path, byte length, and modification time.
pub fn file_fingerprint(path: &Path) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    let mut h = Hasher64::new();
    h.write_path(path);
    h.write_u64(meta.len());
    if let Ok(mtime) = meta.modified() {
        if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
            h.write_u64(dur.as_secs());
            h.write_u64(dur.subsec_nanos() as u64);
        }
    }
    Some(h.finish())
}

/// Fingerprint a TF2 installation directory (`tf_dir`) based on its VPK directories,
/// item schema, war paint protodefs, and loose override folder mtimes.
pub fn tf_dir_fingerprint(tf_dir: &Path) -> u64 {
    let mut h = Hasher64::new();
    h.write_path(tf_dir);
    for rel in [
        "tf2_textures_dir.vpk",
        "tf2_misc_dir.vpk",
        "scripts/items/items_game.txt",
        "scripts/protodefs/proto_defs.vpd",
        "materials",
        "models",
        "particles",
        "download",
    ] {
        h.write_file_meta_opt(&tf_dir.join(rel));
    }
    if let Some(parent) = tf_dir.parent() {
        for rel in ["hl2/hl2_textures_dir.vpk", "hl2/hl2_misc_dir.vpk"] {
            h.write_file_meta_opt(&parent.join(rel));
        }
    }
    h.finish()
}

// =============================================================================
// STRICT ZERO-PADDING POD TRAIT
// =============================================================================

/// Marker trait for plain-old-data types with NO uninitialized padding bytes and where every
/// bit pattern is valid (no `bool`, no restricted `enum`).
///
/// # Safety
/// Every byte in `0..size_of::<Self>()` must be initialized and every arbitrary byte sequence
/// of length `size_of::<Self>()` must be a valid value of `Self`.
pub unsafe trait Pod: Copy + 'static {}

unsafe impl Pod for u8 {}
unsafe impl Pod for i8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for i16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for i32 {}
unsafe impl Pod for u64 {}
unsafe impl Pod for i64 {}
unsafe impl Pod for f32 {}
unsafe impl Pod for f64 {}

unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

/// Zero-copy typed POD buffer: either an owned `Vec<T>` (cold build) or a naturally aligned
/// slice inside a memory-mapped binary cache file (`MappedFile`, warm hit).
/// Implements `Deref<Target = [T]>` so callers access `&buf[..]` identically in both modes
/// with ZERO heap allocation, ZERO page faults, and ZERO memcpy on cache hit!
#[derive(Debug, Clone)]
pub enum PodBuf<T: Pod> {
    Vec(Vec<T>),
    Mmap {
        backing: Arc<MappedFile>,
        offset: usize,
        len: usize,
        _marker: std::marker::PhantomData<T>,
    },
}

impl<T: Pod> Default for PodBuf<T> {
    #[inline]
    fn default() -> Self {
        Self::Vec(Vec::new())
    }
}

impl<T: Pod> PodBuf<T> {
    #[inline]
    pub const fn new() -> Self {
        Self::Vec(Vec::new())
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Vec(v) => v.as_slice(),
            Self::Mmap {
                backing,
                offset,
                len,
                ..
            } => {
                if *len == 0 {
                    &[]
                } else {
                    // SAFETY: `BinReader::read_pod_buf` validates alignment to `align_of::<T>()`
                    // and bounds `offset + len * size_of::<T>() <= backing.len()`, and `T: Pod`.
                    unsafe {
                        std::slice::from_raw_parts(backing.as_ptr().add(*offset) as *const T, *len)
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Self::Vec(v) => v.len(),
            Self::Mmap { len, .. } => *len,
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        match self {
            Self::Vec(v) => v,
            Self::Mmap { .. } => self.as_slice().to_vec(),
        }
    }

    #[inline]
    pub fn make_mut(&mut self) -> &mut Vec<T> {
        if matches!(self, Self::Mmap { .. }) {
            let v = self.as_slice().to_vec();
            *self = Self::Vec(v);
        }
        match self {
            Self::Vec(v) => v,
            Self::Mmap { .. } => unreachable!(),
        }
    }
}

impl<T: Pod> std::ops::Deref for PodBuf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Pod> AsRef<[T]> for PodBuf<T> {
    #[inline(always)]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Pod> From<Vec<T>> for PodBuf<T> {
    #[inline(always)]
    fn from(v: Vec<T>) -> Self {
        Self::Vec(v)
    }
}

impl<'a, T: Pod> IntoIterator for &'a PodBuf<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

// =============================================================================
// STREAMING BINARY WRITER (`BufWriter<File>`)
// =============================================================================

pub struct BinWriter<W: Write> {
    w: W,
    written: u64,
}

impl<W: Write> BinWriter<W> {
    #[inline]
    pub fn new(w: W, initial_offset: u64) -> Self {
        Self {
            w,
            written: initial_offset,
        }
    }

    #[inline]
    pub fn written(&self) -> u64 {
        self.written
    }

    #[inline]
    pub fn into_inner(self) -> W {
        self.w
    }

    #[inline]
    pub fn write_raw(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.w.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(())
    }

    /// Pad stream with zero bytes until `self.written` is a multiple of `align` (power of 2, <= 32).
    #[inline]
    pub fn align_to(&mut self, align: usize) -> io::Result<()> {
        debug_assert!(align.is_power_of_two() && align <= 32);
        let mask = (align - 1) as u64;
        let rem = self.written & mask;
        if rem != 0 {
            let pad = (align as u64 - rem) as usize;
            const ZEROS: [u8; 32] = [0u8; 32];
            self.write_raw(&ZEROS[..pad])?;
        }
        Ok(())
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) -> io::Result<()> {
        self.write_raw(&[v])
    }

    #[inline]
    pub fn write_i8(&mut self, v: i8) -> io::Result<()> {
        self.write_raw(&[v as u8])
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) -> io::Result<()> {
        self.write_u8(if v { 1 } else { 0 })
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) -> io::Result<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_i16(&mut self, v: i16) -> io::Result<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) -> io::Result<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_i32(&mut self, v: i32) -> io::Result<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) -> io::Result<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_usize(&mut self, v: usize) -> io::Result<()> {
        self.write_u64(v as u64)
    }

    #[inline]
    pub fn write_f32(&mut self, v: f32) -> io::Result<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_f64(&mut self, v: f64) -> io::Result<()> {
        self.write_raw(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_f32x2(&mut self, v: [f32; 2]) -> io::Result<()> {
        self.write_pod(&v)
    }

    #[inline]
    pub fn write_f32x3(&mut self, v: [f32; 3]) -> io::Result<()> {
        self.write_pod(&v)
    }

    #[inline]
    pub fn write_f32x4(&mut self, v: [f32; 4]) -> io::Result<()> {
        self.write_pod(&v)
    }

    #[inline]
    pub fn write_mat3x4(&mut self, m: &[[f32; 4]; 3]) -> io::Result<()> {
        self.write_pod(m)
    }

    #[inline]
    pub fn write_str(&mut self, s: &str) -> io::Result<()> {
        let b = s.as_bytes();
        self.write_u32(b.len() as u32)?;
        self.write_raw(b)
    }

    #[inline]
    pub fn write_bytes(&mut self, b: &[u8]) -> io::Result<()> {
        self.write_u64(b.len() as u64)?;
        self.write_raw(b)
    }

    #[inline]
    pub fn write_pod<T: Pod>(&mut self, v: &T) -> io::Result<()> {
        // SAFETY: `T: Pod` guarantees initialized bytes with no uninit padding.
        let bytes = unsafe {
            std::slice::from_raw_parts((v as *const T) as *const u8, std::mem::size_of::<T>())
        };
        self.write_raw(bytes)
    }

    #[inline]
    pub fn write_pod_slice<T: Pod>(&mut self, s: &[T]) -> io::Result<()> {
        self.write_u64(s.len() as u64)?;
        if s.is_empty() {
            return Ok(());
        }
        let align = std::mem::align_of::<T>().max(8).min(32);
        self.align_to(align)?;
        let byte_len = s.len() * std::mem::size_of::<T>();
        // SAFETY: `T: Pod` guarantees initialized bytes with no uninit padding.
        let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, byte_len) };
        self.write_raw(bytes)
    }

    #[inline]
    pub fn write_opt<T: ?Sized>(
        &mut self,
        opt: Option<&T>,
        f: impl FnOnce(&mut Self, &T) -> io::Result<()>,
    ) -> io::Result<()> {
        match opt {
            None => self.write_u8(0),
            Some(v) => {
                self.write_u8(1)?;
                f(self, v)
            }
        }
    }

    #[inline]
    pub fn write_vec<T>(
        &mut self,
        items: &[T],
        mut f: impl FnMut(&mut Self, &T) -> io::Result<()>,
    ) -> io::Result<()> {
        self.write_u32(items.len() as u32)?;
        for item in items {
            f(self, item)?;
        }
        Ok(())
    }
}

// =============================================================================
// ZERO-COPY MMAP BINARY READER
// =============================================================================

pub struct BinReader {
    backing: Arc<MappedFile>,
    pos: usize,
    end: usize,
}

impl BinReader {
    /// Open and validate a cached binary file against `magic`, `version`, and `expected_fp`.
    pub fn open(
        path: &Path,
        expected_magic: &[u8; 8],
        expected_version: u32,
        expected_fp: u64,
    ) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let mmap = Arc::new(MappedFile::open(path).ok()?);
        Self::from_mapped(mmap, expected_magic, expected_version, expected_fp)
    }

    pub fn from_mapped(
        backing: Arc<MappedFile>,
        expected_magic: &[u8; 8],
        expected_version: u32,
        expected_fp: u64,
    ) -> Option<Self> {
        let s = backing.as_slice();
        if s.len() < HEADER_SIZE {
            return None;
        }
        if &s[0..8] != expected_magic {
            return None;
        }
        let version = u32::from_le_bytes(s[8..12].try_into().ok()?);
        let flags = u32::from_le_bytes(s[12..16].try_into().ok()?);
        let payload_len = u64::from_le_bytes(s[16..24].try_into().ok()?) as usize;
        let fp = u64::from_le_bytes(s[24..32].try_into().ok()?);
        if version != expected_version
            || flags != CACHE_FLAGS
            || fp != expected_fp
            || HEADER_SIZE.checked_add(payload_len)? != s.len()
        {
            return None;
        }
        Some(Self {
            end: s.len(),
            backing,
            pos: HEADER_SIZE,
        })
    }

    /// Construct a `BinReader` over an already-validated byte range `[start..end)` of `backing`.
    pub fn from_mapped_range(backing: Arc<MappedFile>, start: usize, end: usize) -> Option<Self> {
        if start > end || end > backing.len() {
            return None;
        }
        Some(Self {
            backing,
            pos: start,
            end,
        })
    }

    #[inline]
    pub fn backing(&self) -> &Arc<MappedFile> {
        &self.backing
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.end.saturating_sub(self.pos)
    }

    #[inline]
    pub fn is_eof(&self) -> bool {
        self.pos == self.end
    }

    #[inline]
    pub fn align_to(&mut self, align: usize) -> Option<()> {
        debug_assert!(align.is_power_of_two() && align <= 32);
        let mask = align - 1;
        let rem = self.pos & mask;
        if rem != 0 {
            let next = self.pos.checked_add(align - rem)?;
            if next > self.end {
                return None;
            }
            self.pos = next;
        }
        Some(())
    }

    #[inline]
    pub fn read_slice(&mut self, len: usize) -> Option<&[u8]> {
        let next = self.pos.checked_add(len)?;
        if next > self.end {
            return None;
        }
        let out = &self.backing.as_slice()[self.pos..next];
        self.pos = next;
        Some(out)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Option<u8> {
        let b = self.read_slice(1)?;
        Some(b[0])
    }

    #[inline]
    pub fn read_i8(&mut self) -> Option<i8> {
        Some(self.read_u8()? as i8)
    }

    #[inline]
    pub fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    #[inline]
    pub fn read_u16(&mut self) -> Option<u16> {
        let b = self.read_slice(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    pub fn read_i16(&mut self) -> Option<i16> {
        Some(self.read_u16()? as i16)
    }

    #[inline]
    pub fn read_u32(&mut self) -> Option<u32> {
        let b = self.read_slice(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub fn read_i32(&mut self) -> Option<i32> {
        Some(self.read_u32()? as i32)
    }

    #[inline]
    pub fn read_u64(&mut self) -> Option<u64> {
        let b = self.read_slice(8)?;
        Some(u64::from_le_bytes(b.try_into().ok()?))
    }

    #[inline]
    pub fn read_usize(&mut self) -> Option<usize> {
        usize::try_from(self.read_u64()?).ok()
    }

    #[inline]
    pub fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }

    #[inline]
    pub fn read_f64(&mut self) -> Option<f64> {
        Some(f64::from_bits(self.read_u64()?))
    }

    #[inline]
    pub fn read_f32x2(&mut self) -> Option<[f32; 2]> {
        self.read_pod()
    }

    #[inline]
    pub fn read_f32x3(&mut self) -> Option<[f32; 3]> {
        self.read_pod()
    }

    #[inline]
    pub fn read_f32x4(&mut self) -> Option<[f32; 4]> {
        self.read_pod()
    }

    #[inline]
    pub fn read_mat3x4(&mut self) -> Option<[[f32; 4]; 3]> {
        self.read_pod()
    }

    #[inline]
    pub fn read_string(&mut self) -> Option<String> {
        let len = self.read_u32()? as usize;
        let b = self.read_slice(len)?;
        std::str::from_utf8(b).ok().map(|s| s.to_owned())
    }

    #[inline]
    pub fn read_bytes_vec(&mut self) -> Option<Vec<u8>> {
        let len = usize::try_from(self.read_u64()?).ok()?;
        let b = self.read_slice(len)?;
        Some(b.to_vec())
    }

    #[inline]
    pub fn read_pod<T: Pod>(&mut self) -> Option<T> {
        let sz = std::mem::size_of::<T>();
        let b = self.read_slice(sz)?;
        let mut out = std::mem::MaybeUninit::<T>::uninit();
        // SAFETY: `b.len() == size_of::<T>()` and `T: Pod` accepts any byte pattern.
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr() as *mut u8, sz);
            Some(out.assume_init())
        }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn seek_to(&mut self, offset: usize) -> Option<()> {
        if offset < HEADER_SIZE || offset > self.end {
            return None;
        }
        self.pos = offset;
        Some(())
    }

    #[inline]
    pub fn read_pod_vec<T: Pod>(&mut self) -> Option<Vec<T>> {
        let count = usize::try_from(self.read_u64()?).ok()?;
        if count == 0 {
            return Some(Vec::new());
        }
        let align = std::mem::align_of::<T>().max(8).min(32);
        self.align_to(align)?;
        let byte_len = count.checked_mul(std::mem::size_of::<T>())?;
        let b = self.read_slice(byte_len)?;
        let mut out: Vec<T> = Vec::with_capacity(count);
        if byte_len >= 2 * 1024 * 1024 {
            hint_hugepage(out.as_mut_ptr() as *mut u8, byte_len);
        }
        // SAFETY: `out` has capacity `count`, `b.len() == count * size_of::<T>()`, `T: Pod`.
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr() as *mut u8, byte_len);
            out.set_len(count);
        }
        Some(out)
    }

    /// Zero-copy POD slice view straight into the `mmap` (zero allocation, zero memcpy, zero page faults!).
    #[inline]
    pub fn read_pod_buf<T: Pod>(&mut self) -> Option<PodBuf<T>> {
        let count = usize::try_from(self.read_u64()?).ok()?;
        if count == 0 {
            return Some(PodBuf::Vec(Vec::new()));
        }
        let align = std::mem::align_of::<T>().max(8).min(32);
        self.align_to(align)?;
        let byte_len = count.checked_mul(std::mem::size_of::<T>())?;
        let offset = self.pos;
        let next = offset.checked_add(byte_len)?;
        if next > self.end {
            return None;
        }
        self.pos = next;
        let ptr = unsafe { self.backing.as_ptr().add(offset) };
        if (ptr as usize) % std::mem::align_of::<T>() == 0 {
            Some(PodBuf::Mmap {
                backing: Arc::clone(&self.backing),
                offset,
                len: count,
                _marker: std::marker::PhantomData,
            })
        } else {
            let mut out: Vec<T> = Vec::with_capacity(count);
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr() as *mut u8, byte_len);
                out.set_len(count);
            }
            Some(PodBuf::Vec(out))
        }
    }

    #[inline]
    pub fn read_opt<T>(&mut self, f: impl FnOnce(&mut Self) -> Option<T>) -> Option<Option<T>> {
        match self.read_u8()? {
            0 => Some(None),
            1 => Some(Some(f(self)?)),
            _ => None,
        }
    }

    #[inline]
    pub fn read_vec<T>(&mut self, mut f: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let count = self.read_u32()? as usize;
        // Sanity check against corrupted huge counts before allocating
        if count > self.remaining().saturating_add(1) && count > 1_000_000 {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(f(self)?);
        }
        Some(out)
    }
}

// =============================================================================
// VIEWER TEXTURE / SHEET ZERO-COPY CODECS
// =============================================================================

#[cfg(feature = "viewer")]
mod viewer_codecs {
    use super::*;
    use crate::vtf::{
        DecodedCubemap, DecodedMip, DecodedVtf, GpuTexFormat, TexBytes, VtfSheet, VtfSheetFrame,
        VtfSheetSequence,
    };

    #[inline]
    fn gpu_fmt_to_u8(f: GpuTexFormat) -> u8 {
        match f {
            GpuTexFormat::Rgba8Srgb => 0,
            GpuTexFormat::Bgra8Srgb => 1,
            GpuTexFormat::Bc1RgbaSrgb => 2,
            GpuTexFormat::Bc2Srgb => 3,
            GpuTexFormat::Bc3Srgb => 4,
            GpuTexFormat::Rgba8Unorm => 5,
            GpuTexFormat::Bgra8Unorm => 6,
            GpuTexFormat::Bc1RgbaUnorm => 7,
            GpuTexFormat::Bc2Unorm => 8,
            GpuTexFormat::Bc3Unorm => 9,
            GpuTexFormat::Rgba16Sfloat => 10,
            GpuTexFormat::B10G11R11Ufloat => 11,
        }
    }

    #[inline]
    fn u8_to_gpu_fmt(v: u8) -> Option<GpuTexFormat> {
        Some(match v {
            0 => GpuTexFormat::Rgba8Srgb,
            1 => GpuTexFormat::Bgra8Srgb,
            2 => GpuTexFormat::Bc1RgbaSrgb,
            3 => GpuTexFormat::Bc2Srgb,
            4 => GpuTexFormat::Bc3Srgb,
            5 => GpuTexFormat::Rgba8Unorm,
            6 => GpuTexFormat::Bgra8Unorm,
            7 => GpuTexFormat::Bc1RgbaUnorm,
            8 => GpuTexFormat::Bc2Unorm,
            9 => GpuTexFormat::Bc3Unorm,
            10 => GpuTexFormat::Rgba16Sfloat,
            11 => GpuTexFormat::B10G11R11Ufloat,
            _ => return None,
        })
    }

    impl<W: Write> BinWriter<W> {
        pub fn write_decoded_vtf(&mut self, v: &DecodedVtf) -> io::Result<()> {
            self.write_u32(v.width)?;
            self.write_u32(v.height)?;
            self.write_u8(gpu_fmt_to_u8(v.format))?;
            self.write_u16(v.mips.len() as u16)?;
            for m in &v.mips {
                self.write_u32(m.width)?;
                self.write_u32(m.height)?;
                self.write_u32(m.offset as u32)?;
                self.write_u32(m.size as u32)?;
            }
            let slice = v.data.as_slice();
            self.write_u64(slice.len() as u64)?;
            self.align_to(16)?;
            self.write_raw(slice)
        }

        pub fn write_decoded_cubemap(&mut self, cm: &DecodedCubemap) -> io::Result<()> {
            self.write_u32(cm.size)?;
            self.write_u8(gpu_fmt_to_u8(cm.format))?;
            self.write_u16(cm.mips.len() as u16)?;
            for m in &cm.mips {
                self.write_u32(m.width)?;
                self.write_u32(m.height)?;
                self.write_u32(m.offset as u32)?;
                self.write_u32(m.size as u32)?;
            }
            let slice = cm.data.as_slice();
            self.write_u64(slice.len() as u64)?;
            self.align_to(16)?;
            self.write_raw(slice)
        }

        pub fn write_vtf_sheet(&mut self, s: &VtfSheet) -> io::Result<()> {
            self.write_usize(s.first_seq)?;
            self.write_vec(&s.sequences, |w, opt| {
                w.write_opt(opt.as_ref(), |w, seq| {
                    w.write_u32(seq.seq_num)?;
                    w.write_bool(seq.clamp)?;
                    w.write_f32(seq.total_time)?;
                    w.write_f32(seq.uniform_dur)?;
                    w.write_vec(&seq.frames, |w, f| {
                        w.write_f32(f.duration)?;
                        w.write_f32x4(f.uv0)
                    })
                })
            })
        }
    }

    impl BinReader {
        /// Zero-copy `DecodedVtf` materialization: pixel data points straight into the `mmap`!
        pub fn read_decoded_vtf(&mut self) -> Option<DecodedVtf> {
            let width = self.read_u32()?;
            let height = self.read_u32()?;
            let format = u8_to_gpu_fmt(self.read_u8()?)?;
            let mip_cnt = self.read_u16()? as usize;
            let mut mips = Vec::with_capacity(mip_cnt);
            for _ in 0..mip_cnt {
                mips.push(DecodedMip {
                    width: self.read_u32()?,
                    height: self.read_u32()?,
                    offset: self.read_u32()? as usize,
                    size: self.read_u32()? as usize,
                });
            }
            let len = usize::try_from(self.read_u64()?).ok()?;
            self.align_to(16)?;
            let offset = self.pos;
            let next = offset.checked_add(len)?;
            if next > self.end {
                return None;
            }
            for m in &mips {
                if m.offset.checked_add(m.size)? > len {
                    return None;
                }
            }
            self.pos = next;
            Some(DecodedVtf {
                width,
                height,
                format,
                data: TexBytes::Mmap {
                    backing: Arc::clone(&self.backing),
                    offset,
                    len,
                },
                mips,
            })
        }

        /// Zero-copy `DecodedCubemap` materialization: cubemap data points straight into the `mmap`!
        pub fn read_decoded_cubemap(&mut self) -> Option<DecodedCubemap> {
            let size = self.read_u32()?;
            let format = u8_to_gpu_fmt(self.read_u8()?)?;
            let mip_cnt = self.read_u16()? as usize;
            let mut mips = Vec::with_capacity(mip_cnt);
            for _ in 0..mip_cnt {
                mips.push(DecodedMip {
                    width: self.read_u32()?,
                    height: self.read_u32()?,
                    offset: self.read_u32()? as usize,
                    size: self.read_u32()? as usize,
                });
            }
            let len = usize::try_from(self.read_u64()?).ok()?;
            self.align_to(16)?;
            let offset = self.pos;
            let next = offset.checked_add(len)?;
            if next > self.end {
                return None;
            }
            for m in &mips {
                if m.offset.checked_add(m.size)? > len {
                    return None;
                }
            }
            self.pos = next;
            Some(DecodedCubemap {
                size,
                format,
                data: TexBytes::Mmap {
                    backing: Arc::clone(&self.backing),
                    offset,
                    len,
                },
                mips,
            })
        }

        pub fn read_vtf_sheet(&mut self) -> Option<VtfSheet> {
            let first_seq = self.read_usize()?;
            let sequences = self.read_vec(|r| {
                r.read_opt(|r| {
                    let seq_num = r.read_u32()?;
                    let clamp = r.read_bool()?;
                    let total_time = r.read_f32()?;
                    let uniform_dur = r.read_f32()?;
                    let frames = r.read_vec(|r| {
                        let duration = r.read_f32()?;
                        let uv0 = r.read_f32x4()?;
                        Some(VtfSheetFrame { duration, uv0 })
                    })?;
                    Some(VtfSheetSequence {
                        seq_num,
                        clamp,
                        total_time,
                        uniform_dur,
                        frames,
                    })
                })
            })?;
            Some(VtfSheet {
                sequences,
                first_seq,
            })
        }
    }
}

// =============================================================================
// ATOMIC WRITE + PAUSABLE BACKGROUND SAVER QUEUE
// =============================================================================

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Write a cache file atomically via `<path>.tmp.<pid>.<seq>` -> `rename()`.
pub fn save_atomic<F>(
    path: &Path,
    magic: &[u8; 8],
    version: u32,
    fingerprint: u64,
    write_body: F,
) -> io::Result<()>
where
    F: FnOnce(&mut BinWriter<BufWriter<File>>) -> io::Result<()>,
{
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(format!(".tmp.{pid}.{seq}"));
    let tmp_path = PathBuf::from(tmp);

    let res = (|| -> io::Result<()> {
        let file = File::create(&tmp_path)?;
        let mut bw = BufWriter::with_capacity(2 * 1024 * 1024, file);
        let placeholder = [0u8; HEADER_SIZE];
        bw.write_all(&placeholder)?;
        let mut w = BinWriter::new(bw, HEADER_SIZE as u64);
        write_body(&mut w)?;
        let payload_len = w.written().saturating_sub(HEADER_SIZE as u64);
        let mut bw = w.into_inner();
        bw.flush()?;
        bw.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; HEADER_SIZE];
        hdr[0..8].copy_from_slice(magic);
        hdr[8..12].copy_from_slice(&version.to_le_bytes());
        hdr[12..16].copy_from_slice(&CACHE_FLAGS.to_le_bytes());
        hdr[16..24].copy_from_slice(&payload_len.to_le_bytes());
        hdr[24..32].copy_from_slice(&fingerprint.to_le_bytes());
        bw.write_all(&hdr)?;
        bw.flush()?;
        drop(bw);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    res
}

struct BgSaveJob {
    key: PathBuf,
    run: Box<dyn FnOnce() + Send + 'static>,
}

struct BgSaverState {
    queue: VecDeque<BgSaveJob>,
    in_queue: HashSet<PathBuf>,
    active: bool,
    paused: usize,
    flushing: bool,
}

struct BgSaver {
    mtx: Mutex<BgSaverState>,
    cv_work: Condvar,
    cv_done: Condvar,
}

static BG_SAVER: OnceLock<Arc<BgSaver>> = OnceLock::new();
static BG_PAUSE_COUNT: AtomicUsize = AtomicUsize::new(0);

fn get_bg_saver() -> &'static Arc<BgSaver> {
    BG_SAVER.get_or_init(|| {
        let saver = Arc::new(BgSaver {
            mtx: Mutex::new(BgSaverState {
                queue: VecDeque::new(),
                in_queue: HashSet::new(),
                active: false,
                paused: BG_PAUSE_COUNT.load(Ordering::Acquire),
                flushing: false,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });
        let worker = Arc::clone(&saver);
        let _ = std::thread::Builder::new()
            .name("demforge-cache-save".into())
            .spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                loop {
                    let job = {
                        let mut st = worker.mtx.lock().unwrap();
                        loop {
                            if (!st.queue.is_empty()) && (st.paused == 0 || st.flushing) {
                                let j = st.queue.pop_front().unwrap();
                                st.active = true;
                                break j;
                            }
                            if st.queue.is_empty() && !st.active {
                                worker.cv_done.notify_all();
                            }
                            st = worker.cv_work.wait(st).unwrap();
                        }
                    };
                    let key = job.key;
                    (job.run)();
                    let mut st = worker.mtx.lock().unwrap();
                    st.in_queue.remove(&key);
                    st.active = false;
                    if st.queue.is_empty() {
                        worker.cv_done.notify_all();
                    }
                }
            });
        saver
    })
}

/// RAII guard that pauses background disk cache writes during active demo loading so cold loads
/// experience zero CPU, memory-bandwidth, or NVMe contention. Resumes automatically on drop.
pub struct BgSavePauseGuard {
    _private: (),
}

pub fn pause_bg_saves() -> BgSavePauseGuard {
    BG_PAUSE_COUNT.fetch_add(1, Ordering::AcqRel);
    if let Some(saver) = BG_SAVER.get() {
        let mut st = saver.mtx.lock().unwrap();
        st.paused += 1;
    }
    BgSavePauseGuard { _private: () }
}

impl Drop for BgSavePauseGuard {
    fn drop(&mut self) {
        BG_PAUSE_COUNT.fetch_sub(1, Ordering::AcqRel);
        if let Some(saver) = BG_SAVER.get() {
            let mut st = saver.mtx.lock().unwrap();
            st.paused = st.paused.saturating_sub(1);
            if st.paused == 0 && !st.queue.is_empty() {
                saver.cv_work.notify_one();
            }
        }
    }
}

/// Enqueue a cache save job onto the low-priority background saver thread.
/// Deduplicates by `key` (cache file path) and immediately drops `job` if caching is disabled.
pub fn enqueue_bg_save(key: PathBuf, job: impl FnOnce() + Send + 'static) {
    if !enabled() {
        return;
    }
    let saver = get_bg_saver();
    let mut st = saver.mtx.lock().unwrap();
    if !st.in_queue.insert(key.clone()) {
        return;
    }
    st.queue.push_back(BgSaveJob {
        key,
        run: Box::new(job),
    });
    if st.paused == 0 || st.flushing {
        saver.cv_work.notify_one();
    }
}

/// Wait until all queued background cache saves finish writing atomically to disk.
/// Call on process exit (and AFTER printing benchmark timings!).
pub fn flush_bg_saves() {
    let Some(saver) = BG_SAVER.get() else {
        return;
    };
    let mut st = saver.mtx.lock().unwrap();
    st.flushing = true;
    saver.cv_work.notify_all();
    while !st.queue.is_empty() || st.active {
        st = saver.cv_done.wait(st).unwrap();
    }
    st.flushing = false;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_header_pod_and_validation() {
        let tmp = std::env::temp_dir().join(format!(
            "demforge_cache_test_{}.bin",
            std::process::id()
        ));
        let magic = b"DFTST001";
        let fp = 0x1234_5678_9abc_def0u64;
        let data: Vec<[f32; 3]> = (0..1024).map(|i| [i as f32, i as f32 * 2.0, -1.5]).collect();
        save_atomic(&tmp, magic, 1, fp, |w| {
            w.write_u32(42)?;
            w.write_str("hello demforge")?;
            w.write_pod_slice(&data)?;
            Ok(())
        })
        .expect("save_atomic");

        // Valid read
        let mut r = BinReader::open(&tmp, magic, 1, fp).expect("open valid");
        assert_eq!(r.read_u32(), Some(42));
        assert_eq!(r.read_string().as_deref(), Some("hello demforge"));
        let got: Vec<[f32; 3]> = r.read_pod_vec().expect("pod vec");
        assert_eq!(got, data);
        assert!(r.is_eof());

        // Fingerprint / version / magic mismatch rejected
        assert!(BinReader::open(&tmp, magic, 1, fp ^ 1).is_none());
        assert!(BinReader::open(&tmp, magic, 2, fp).is_none());
        assert!(BinReader::open(&tmp, b"WRONGMAG", 1, fp).is_none());

        // Truncated file rejected
        let mut raw = std::fs::read(&tmp).unwrap();
        raw.pop();
        std::fs::write(&tmp, &raw).unwrap();
        assert!(BinReader::open(&tmp, magic, 1, fp).is_none());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn pod_buf_zero_copy_mmap_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "demforge_podbuf_test_{}.bin",
            std::process::id()
        ));
        let magic = b"DFPOD001";
        let fp = 0xfeed_face_cafe_babe_u64;
        let v_u32: Vec<u32> = (0..4096).map(|i| i * 7 + 3).collect();
        let v_f64: Vec<[f64; 2]> = (0..512).map(|i| [i as f64, -(i as f64) * 0.25]).collect();
        save_atomic(&tmp, magic, CACHE_ABI_VERSION, fp, |w| {
            w.write_u8(1)?; // force unaligned offset before pod slice
            w.write_pod_slice(&v_u32)?;
            w.write_u8(2)?;
            w.write_pod_slice(&v_f64)?;
            Ok(())
        })
        .expect("save_atomic");

        let mut r = BinReader::open(&tmp, magic, CACHE_ABI_VERSION, fp).expect("open valid");
        assert_eq!(r.read_u8(), Some(1));
        let got_u32: PodBuf<u32> = r.read_pod_buf().expect("read_pod_buf u32");
        assert!(matches!(got_u32, PodBuf::Mmap { .. }), "expected zero-copy Mmap");
        assert_eq!(&*got_u32, v_u32.as_slice());

        assert_eq!(r.read_u8(), Some(2));
        let got_f64: PodBuf<[f64; 2]> = r.read_pod_buf().expect("read_pod_buf f64");
        assert!(matches!(got_f64, PodBuf::Mmap { .. }), "expected zero-copy Mmap");
        assert_eq!(&*got_f64, v_f64.as_slice());
        assert!(r.is_eof());

        let mut cloned = got_u32;
        cloned.make_mut().push(999);
        assert!(matches!(cloned, PodBuf::Vec(_)));
        assert_eq!(cloned.len(), v_u32.len() + 1);
        assert_eq!(cloned[v_u32.len()], 999);

        let _ = std::fs::remove_file(&tmp);
    }
}
