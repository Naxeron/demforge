//! From-scratch Valve VPK (v1/v2) reader, embedded BSP pakfile (ZIP) reader,
//! loose `tf/` + `tf/download/` filesystem overlay, and DX9 VMT material resolver.

use crate::fxhash::{hash_bytes, FxHashMap};
use crate::mmap::{hint_hugepage, MappedFile, SharedBytes};
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

const VPK_SIGNATURE: u32 = 0x55aa_1234;

// =============================================================================
// FAST THREAD-SAFE LZMA1 DECOMPRESSOR (native liblzma with lzma-rs fallback)
// =============================================================================

#[cfg(has_system_lzma)]
mod sys_lzma {
    use std::cell::RefCell;
    use std::ffi::c_void;

    #[repr(C)]
    struct LzmaStream {
        next_in: *const u8,
        avail_in: usize,
        total_in: u64,
        next_out: *mut u8,
        avail_out: usize,
        total_out: u64,
        allocator: *const c_void,
        internal: *mut c_void,
        reserved_ptr1: *mut c_void,
        reserved_ptr2: *mut c_void,
        reserved_ptr3: *mut c_void,
        reserved_ptr4: *mut c_void,
        seek_pos: u64,
        reserved_int2: u64,
        reserved_int3: usize,
        reserved_int4: usize,
        reserved_enum1: u32,
        reserved_enum2: u32,
    }

    const _: () = assert!(std::mem::size_of::<LzmaStream>() == 136);

    const LZMA_OK: u32 = 0;
    const LZMA_STREAM_END: u32 = 1;
    const LZMA_RUN: u32 = 0;
    const LZMA_FINISH: u32 = 3;

    #[repr(C)]
    struct LzmaAllocator {
        alloc: unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut c_void,
        free: unsafe extern "C" fn(*mut c_void, *mut c_void),
        opaque: *mut c_void,
    }
    // SAFETY: `THP_ALLOCATOR` has null `opaque` and pure thread-safe allocator callbacks.
    unsafe impl Sync for LzmaAllocator {}

    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        fn malloc(size: usize) -> *mut c_void;
        fn free(ptr: *mut c_void);
    }

    #[cfg(target_os = "linux")]
    unsafe extern "C" fn thp_lzma_alloc(_opaque: *mut c_void, nmemb: usize, size: usize) -> *mut c_void {
        let Some(total) = nmemb.checked_mul(size) else {
            return std::ptr::null_mut();
        };
        const TWO_MIB: usize = 2 * 1024 * 1024;
        if total >= TWO_MIB {
            let mut p: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { posix_memalign(&mut p, TWO_MIB, total) };
            if rc == 0 && !p.is_null() {
                super::hint_hugepage(p as *mut u8, total);
                return p;
            }
        }
        unsafe { malloc(total.max(1)) }
    }

    #[cfg(target_os = "linux")]
    unsafe extern "C" fn thp_lzma_free(_opaque: *mut c_void, ptr: *mut c_void) {
        if !ptr.is_null() {
            unsafe { free(ptr) };
        }
    }

    #[cfg(target_os = "linux")]
    static THP_ALLOCATOR: LzmaAllocator = LzmaAllocator {
        alloc: thp_lzma_alloc,
        free: thp_lzma_free,
        opaque: std::ptr::null_mut(),
    };

    unsafe extern "C" {
        fn lzma_alone_decoder(strm: *mut LzmaStream, memlimit: u64) -> u32;
        fn lzma_code(strm: *mut LzmaStream, action: u32) -> u32;
        fn lzma_end(strm: *mut LzmaStream);
    }

    struct ReusableStream {
        strm: LzmaStream,
    }

    impl ReusableStream {
        fn new() -> Self {
            #[cfg(target_os = "linux")]
            let allocator = (&THP_ALLOCATOR as *const LzmaAllocator) as *const c_void;
            #[cfg(not(target_os = "linux"))]
            let allocator = std::ptr::null();
            Self {
                strm: LzmaStream {
                    next_in: std::ptr::null(),
                    avail_in: 0,
                    total_in: 0,
                    next_out: std::ptr::null_mut(),
                    avail_out: 0,
                    total_out: 0,
                    allocator,
                    internal: std::ptr::null_mut(),
                    reserved_ptr1: std::ptr::null_mut(),
                    reserved_ptr2: std::ptr::null_mut(),
                    reserved_ptr3: std::ptr::null_mut(),
                    reserved_ptr4: std::ptr::null_mut(),
                    seek_pos: 0,
                    reserved_int2: 0,
                    reserved_int3: 0,
                    reserved_int4: 0,
                    reserved_enum1: 0,
                    reserved_enum2: 0,
                },
            }
        }
    }

    impl Drop for ReusableStream {
        fn drop(&mut self) {
            unsafe {
                lzma_end(&mut self.strm);
            }
        }
    }

    thread_local! {
        static TL_STREAM: RefCell<ReusableStream> = RefCell::new(ReusableStream::new());
    }

    pub fn decompress_lzma1_native(
        props: &[u8; 5],
        uncomp_size: u64,
        compressed: &[u8],
    ) -> Result<Vec<u8>, String> {
        if uncomp_size == 0 {
            return Ok(Vec::new());
        }
        // Clamp & bucket dictionary size so Valve's 16 MiB dict header on tiny .vhv/.vmt files
        // neither allocates 16 MiB nor reallocates/frees the internal dict on every tiny file!
        let mut hdr = [0u8; 13];
        hdr[0] = props[0];
        let orig_dict = u32::from_le_bytes([props[1], props[2], props[3], props[4]]);
        let clamped_dict = if uncomp_size != u64::MAX {
            let bucketed = uncomp_size
                .max(64 * 1024)
                .checked_next_power_of_two()
                .unwrap_or(u64::MAX)
                .min(u32::MAX as u64) as u32;
            orig_dict.min(bucketed).max(4096)
        } else {
            orig_dict.max(4096)
        };
        hdr[1..5].copy_from_slice(&clamped_dict.to_le_bytes());
        hdr[5..13].copy_from_slice(&uncomp_size.to_le_bytes());

        TL_STREAM.with(|cell| {
            let mut guard = cell.borrow_mut();
            let strm = &mut guard.strm;
            unsafe {
                let rc = lzma_alone_decoder(strm, u64::MAX);
                if rc != LZMA_OK {
                    return Err(format!("lzma_alone_decoder init failed ({rc})"));
                }

                let cap = uncomp_size.min(512 * 1024 * 1024) as usize;
                let mut out: Vec<u8> = Vec::with_capacity(cap);
                if cap >= 4 * 1024 * 1024 {
                    super::hint_hugepage(out.as_mut_ptr(), cap);
                }

                // Phase 1: feed 13-byte header without copying `compressed`.
                strm.next_in = hdr.as_ptr();
                strm.avail_in = hdr.len();
                strm.next_out = out.as_mut_ptr();
                strm.avail_out = cap;
                let rc = lzma_code(strm, LZMA_RUN);
                if rc != LZMA_OK && rc != LZMA_STREAM_END {
                    return Err(format!("lzma_code header failed ({rc})"));
                }

                // Phase 2: stream directly from `compressed` into `out`'s spare capacity.
                strm.next_in = compressed.as_ptr();
                strm.avail_in = compressed.len();
                let rc = lzma_code(strm, LZMA_FINISH);
                let written = strm.total_out as usize;
                if (rc == LZMA_STREAM_END || (rc == LZMA_OK && written == cap)) && written <= cap {
                    out.set_len(written);
                    return Ok(out);
                }
                Err(format!(
                    "lzma_code failed (rc={rc}, written={written}, expected={cap})"
                ))
            }
        })
    }
}

/// Decompress a raw LZMA1 stream given its 5-byte properties and exact uncompressed size.
/// Uses native system `liblzma` with thread-local decoder reuse when available, falling back
/// to pure-Rust `lzma-rs`.
pub fn decompress_lzma1(
    props: &[u8; 5],
    uncomp_size: u64,
    compressed: &[u8],
) -> Result<Vec<u8>, String> {
    if uncomp_size == 0 {
        return Ok(Vec::new());
    }
    #[cfg(has_system_lzma)]
    {
        if let Ok(out) = sys_lzma::decompress_lzma1_native(props, uncomp_size, compressed) {
            return Ok(out);
        }
    }
    let mut std_lzma = Vec::with_capacity(13 + compressed.len());
    std_lzma.extend_from_slice(props);
    std_lzma.extend_from_slice(&uncomp_size.to_le_bytes());
    std_lzma.extend_from_slice(compressed);
    let mut out = Vec::with_capacity(uncomp_size.min(512 * 1024 * 1024) as usize);
    let mut cur = std::io::Cursor::new(&std_lzma);
    lzma_rs::lzma_decompress(&mut cur, &mut out)
        .map_err(|e| format!("LZMA decompress failed: {e}"))?;
    Ok(out)
}

#[inline]
fn normalize_path_cow(path: &str) -> Cow<'_, str> {
    if !path.starts_with('/')
        && !path.contains("//")
        && !path.bytes().any(|b| b == b'\\' || b.is_ascii_uppercase())
    {
        Cow::Borrowed(path)
    } else {
        let mut s = String::with_capacity(path.len());
        let mut prev_slash = true; // strips leading slashes and collapses consecutive `//`
        for b in path.bytes() {
            let c = if b == b'\\' { b'/' } else { b.to_ascii_lowercase() };
            if c == b'/' {
                if prev_slash {
                    continue;
                }
                prev_slash = true;
            } else {
                prev_slash = false;
            }
            s.push(c as char);
        }
        Cow::Owned(s)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct FlatPathKey {
    hash: u64,
    ofs: u32,
    len: u16,
    _pad: u16,
}

const _: () = assert!(std::mem::size_of::<FlatPathKey>() == 16);
unsafe impl crate::cache::Pod for FlatPathKey {}

/// Compact flat-arena FxHash path index with ZERO per-entry `String` heap allocations
/// and zero HashMap rehashes during build!
struct FlatPathIndex {
    arena: Vec<u8>,
    /// Per-entry `(hash64, arena_ofs, arena_len)`
    keys: Vec<FlatPathKey>,
    /// Open-addressed linear-probing table storing `entry_idx + 1` (`0` = empty)
    slots: Vec<u32>,
    mask: usize,
}

impl FlatPathIndex {
    fn with_capacity(est_entries: usize, est_bytes: usize) -> Self {
        Self {
            arena: Vec::with_capacity(est_bytes),
            keys: Vec::with_capacity(est_entries),
            slots: Vec::new(),
            mask: 0,
        }
    }

    #[inline]
    fn push_entry_range(&mut self, start: usize) -> usize {
        let end = self.arena.len();
        let len = (end - start).min(u16::MAX as usize) as u16;
        let hash = hash_bytes(&self.arena[start..start + len as usize]);
        let idx = self.keys.len();
        self.keys.push(FlatPathKey {
            hash,
            ofs: start as u32,
            len,
            _pad: 0,
        });
        idx
    }

    fn finish_index(&mut self) {
        let n = self.keys.len();
        if n == 0 {
            self.slots.clear();
            self.mask = 0;
            return;
        }
        let cap = (n * 2).next_power_of_two().max(16);
        let mask = cap - 1;
        let mut slots = vec![0u32; cap];
        for (idx, k) in self.keys.iter().enumerate() {
            let mut slot = (k.hash as usize) & mask;
            let key = &self.arena[k.ofs as usize..k.ofs as usize + k.len as usize];
            loop {
                let cur = slots[slot];
                if cur == 0 {
                    slots[slot] = (idx as u32) + 1;
                    break;
                }
                let prev_idx = (cur - 1) as usize;
                let pk = self.keys[prev_idx];
                if pk.hash == k.hash
                    && pk.len == k.len
                    && &self.arena[pk.ofs as usize..pk.ofs as usize + pk.len as usize] == key
                {
                    // Last write wins, matching `HashMap::insert` semantics
                    slots[slot] = (idx as u32) + 1;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        self.slots = slots;
        self.mask = mask;
    }

    #[inline]
    fn get(&self, key: &str) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let kb = key.as_bytes();
        let h = hash_bytes(kb);
        let mut slot = (h as usize) & self.mask;
        loop {
            let cur = self.slots[slot];
            if cur == 0 {
                return None;
            }
            let idx = (cur - 1) as usize;
            let ek = self.keys[idx];
            if ek.hash == h && ek.len as usize == kb.len() {
                let o = ek.ofs as usize;
                if &self.arena[o..o + kb.len()] == kb {
                    return Some(idx);
                }
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    fn contains(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    fn iter_names(&self) -> impl Iterator<Item = &str> {
        self.keys.iter().filter_map(|k| {
            let o = k.ofs as usize;
            std::str::from_utf8(&self.arena[o..o + k.len as usize]).ok()
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VpkEntry {
    preload_ofs: u32,
    entry_offset: u32,
    entry_length: u32,
    archive_index: u16,
    preload_len: u16,
}

const _: () = assert!(std::mem::size_of::<VpkEntry>() == 16);
unsafe impl crate::cache::Pod for VpkEntry {}

struct VpkIndexData {
    data_section_offset: u64,
    max_archive_idx: usize,
    index: FlatPathIndex,
    entries: Vec<VpkEntry>,
}

const VPK_CACHE_MAGIC: &[u8; 8] = b"DFVPK001";

impl VpkIndexData {
    fn cache_key(dir_path: &Path, is_audio: bool) -> Option<(PathBuf, u64)> {
        let file_fp = crate::cache::file_fingerprint(dir_path)?;
        let mut h = crate::cache::Hasher64::new();
        h.write_u64(file_fp);
        h.write_bool(is_audio);
        let fp = h.finish();
        let path = crate::cache::cache_path("vpk", fp, "dfvpk")?;
        Some((path, fp))
    }

    fn load_cached(cache_path: &Path, fp: u64) -> Option<Self> {
        let mut r = crate::cache::BinReader::open(
            cache_path,
            VPK_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
        )?;
        let data_section_offset = r.read_u64()?;
        let max_archive_idx = r.read_usize()?;
        let mask = r.read_usize()?;
        let arena: Vec<u8> = r.read_pod_vec()?;
        let keys: Vec<FlatPathKey> = r.read_pod_vec()?;
        let slots: Vec<u32> = r.read_pod_vec()?;
        let entries: Vec<VpkEntry> = r.read_pod_vec()?;
        if !r.is_eof() || keys.len() != entries.len() {
            return None;
        }
        if !slots.is_empty() && (slots.len() - 1 != mask || !slots.len().is_power_of_two()) {
            return None;
        }
        Some(Self {
            data_section_offset,
            max_archive_idx,
            index: FlatPathIndex {
                arena,
                keys,
                slots,
                mask,
            },
            entries,
        })
    }

    fn save_cached(&self, cache_path: &Path, fp: u64) {
        let _ = crate::cache::save_atomic(
            cache_path,
            VPK_CACHE_MAGIC,
            crate::cache::CACHE_ABI_VERSION,
            fp,
            |w| {
                w.write_u64(self.data_section_offset)?;
                w.write_usize(self.max_archive_idx)?;
                w.write_usize(self.index.mask)?;
                w.write_pod_slice(&self.index.arena)?;
                w.write_pod_slice(&self.index.keys)?;
                w.write_pod_slice(&self.index.slots)?;
                w.write_pod_slice(&self.entries)?;
                Ok(())
            },
        );
    }
}

pub struct VpkArchive {
    dir_path: PathBuf,
    prefix: PathBuf,
    dir_data: SharedBytes,
    idx_data: Arc<VpkIndexData>,
    dir_file: OnceLock<Option<File>>,
    archive_files: Vec<OnceLock<Option<File>>>,
}

#[inline]
fn read_cstr_bytes<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let start = *pos;
    let rel = buf[start..].iter().position(|&b| b == 0)?;
    *pos = start + rel + 1;
    Some(&buf[start..start + rel])
}

#[inline]
fn is_kept_vpk_ext(ext: &[u8]) -> bool {
    ext.eq_ignore_ascii_case(b"vmt")
        || ext.eq_ignore_ascii_case(b"vtf")
        || ext.eq_ignore_ascii_case(b"mdl")
        || ext.eq_ignore_ascii_case(b"vvd")
        || ext.eq_ignore_ascii_case(b"vtx")
        || ext.eq_ignore_ascii_case(b"phy")
        || ext.eq_ignore_ascii_case(b"raw")
        || ext.eq_ignore_ascii_case(b"txt")
        || ext.eq_ignore_ascii_case(b"res")
        || ext.eq_ignore_ascii_case(b"vdf")
        || ext.eq_ignore_ascii_case(b"vbsp")
        || ext.eq_ignore_ascii_case(b"pcf")
}

#[inline]
fn is_audio_vpk_ext(ext: &[u8]) -> bool {
    ext.eq_ignore_ascii_case(b"wav") || ext.eq_ignore_ascii_case(b"mp3")
}

#[inline(always)]
fn push_ascii_lower_arena(dst: &mut Vec<u8>, src: &[u8]) {
    dst.reserve(src.len());
    for &b in src {
        dst.push(b.to_ascii_lowercase());
    }
}

impl VpkArchive {
    /// Open and index a `*_dir.vpk` archive with zero-copy `mmap` and zero per-entry heap allocations.
    pub fn open(dir_path: &Path) -> std::io::Result<Self> {
        Self::open_filtered(dir_path, is_kept_vpk_ext, false)
    }

    /// Open and index only audio entries (`.wav`, `.mp3`) from a sound `*_dir.vpk` archive.
    pub fn open_audio(dir_path: &Path) -> std::io::Result<Self> {
        Self::open_filtered(dir_path, is_audio_vpk_ext, true)
    }

    fn open_filtered(
        dir_path: &Path,
        ext_filter: fn(&[u8]) -> bool,
        is_audio: bool,
    ) -> std::io::Result<Self> {
        let data = SharedBytes::open_file(dir_path)?;
        let cache_key = VpkIndexData::cache_key(dir_path, is_audio);
        if let Some((ref cpath, fp)) = cache_key {
            if let Some(idx_data) = VpkIndexData::load_cached(cpath, fp) {
                let dir_str = dir_path.to_string_lossy();
                let prefix_str = dir_str
                    .strip_suffix("_dir.vpk")
                    .unwrap_or(&dir_str)
                    .to_string();
                let mut archive_files = Vec::with_capacity(idx_data.max_archive_idx.min(512));
                for _ in 0..idx_data.max_archive_idx.min(512) {
                    archive_files.push(OnceLock::new());
                }
                return Ok(Self {
                    dir_path: dir_path.to_path_buf(),
                    prefix: PathBuf::from(prefix_str),
                    dir_data: data,
                    idx_data: Arc::new(idx_data),
                    dir_file: OnceLock::new(),
                    archive_files,
                });
            }
        }
        if data.len() < 12 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "VPK too small",
            ));
        }
        let sig = u32::from_le_bytes(data[0..4].try_into().unwrap());
        if sig != VPK_SIGNATURE {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bad VPK signature {sig:#x}"),
            ));
        }
        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let tree_size = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let header_size = match version {
            1 => 12usize,
            2 => 28usize,
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported VPK version {version}"),
                ))
            }
        };
        if header_size + tree_size > data.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated VPK tree",
            ));
        }

        let est_entries = (tree_size / 40).max(1024);
        let mut index = FlatPathIndex::with_capacity(est_entries, tree_size);
        let mut entries = Vec::with_capacity(est_entries);
        let mut max_archive_idx: usize = 0;
        let mut pos = header_size;
        let tree_end = header_size + tree_size;

        let mut ext_lower = Vec::with_capacity(16);
        let mut dir_lower = Vec::with_capacity(256);

        while pos < tree_end {
            let Some(ext) = read_cstr_bytes(&data, &mut pos) else {
                break;
            };
            if ext.is_empty() {
                break;
            }
            let keep_ext = ext_filter(ext);
            if keep_ext {
                ext_lower.clear();
                push_ascii_lower_arena(&mut ext_lower, ext);
            }
            loop {
                let Some(dir) = read_cstr_bytes(&data, &mut pos) else {
                    break;
                };
                if dir.is_empty() {
                    break;
                }
                let is_root_dir = dir == b" ";
                if keep_ext && !is_root_dir {
                    dir_lower.clear();
                    push_ascii_lower_arena(&mut dir_lower, dir);
                    dir_lower.push(b'/');
                }
                loop {
                    let Some(name) = read_cstr_bytes(&data, &mut pos) else {
                        break;
                    };
                    if name.is_empty() {
                        break;
                    }
                    if pos + 18 > tree_end {
                        break;
                    }
                    let preload_bytes =
                        u16::from_le_bytes(data[pos + 4..pos + 6].try_into().unwrap()) as usize;
                    let archive_index =
                        u16::from_le_bytes(data[pos + 6..pos + 8].try_into().unwrap());
                    let entry_offset =
                        u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap());
                    let entry_length =
                        u32::from_le_bytes(data[pos + 12..pos + 16].try_into().unwrap());
                    pos += 18;
                    if pos + preload_bytes > tree_end {
                        break;
                    }
                    let preload_ofs = pos as u32;
                    pos += preload_bytes;

                    if keep_ext {
                        if archive_index != 0x7fff && (archive_index as usize) + 1 > max_archive_idx
                        {
                            max_archive_idx = (archive_index as usize) + 1;
                        }
                        let start = index.arena.len();
                        if !is_root_dir {
                            index.arena.extend_from_slice(&dir_lower);
                        }
                        push_ascii_lower_arena(&mut index.arena, name);
                        index.arena.push(b'.');
                        index.arena.extend_from_slice(&ext_lower);
                        index.push_entry_range(start);
                        entries.push(VpkEntry {
                            archive_index,
                            preload_len: preload_bytes as u16,
                            preload_ofs,
                            entry_offset,
                            entry_length,
                        });
                    }
                }
            }
        }
        index.finish_index();

        let dir_str = dir_path.to_string_lossy();
        let prefix_str = dir_str
            .strip_suffix("_dir.vpk")
            .unwrap_or(&dir_str)
            .to_string();

        let idx_data = Arc::new(VpkIndexData {
            data_section_offset: (header_size + tree_size) as u64,
            max_archive_idx,
            index,
            entries,
        });
        if let Some((cpath, fp)) = cache_key {
            let save_arc = Arc::clone(&idx_data);
            let save_key = cpath.clone();
            crate::cache::enqueue_bg_save(save_key, move || {
                save_arc.save_cached(&cpath, fp);
            });
        }

        let mut archive_files = Vec::with_capacity(max_archive_idx.min(512));
        for _ in 0..max_archive_idx.min(512) {
            archive_files.push(OnceLock::new());
        }

        Ok(Self {
            dir_path: dir_path.to_path_buf(),
            prefix: PathBuf::from(prefix_str),
            dir_data: data,
            idx_data,
            dir_file: OnceLock::new(),
            archive_files,
        })
    }

    #[inline]
    fn read_at_file(f: &File, seek_off: u64, dst: &mut [u8]) -> Option<()> {
        #[cfg(unix)]
        {
            f.read_exact_at(dst, seek_off).ok()
        }
        #[cfg(not(unix))]
        {
            let mut cloned = f.try_clone().ok()?;
            cloned.seek(SeekFrom::Start(seek_off)).ok()?;
            cloned.read_exact(dst).ok()
        }
    }

    #[inline]
    pub fn contains_key(&self, normalized_path: &str) -> bool {
        self.idx_data.index.contains(normalized_path)
    }

    pub fn read_file(&self, normalized_path: &str) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        if self.read_file_into(normalized_path, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Read a VPK entry into a caller-owned reusable buffer `out`, eliminating repeated multi-MiB
    /// `mmap`/`munmap` + page-fault storms when decoding large 1024²/2048² VTFs on worker threads.
    pub fn read_file_into(&self, normalized_path: &str, out: &mut Vec<u8>) -> bool {
        let Some(idx) = self.idx_data.index.get(normalized_path) else {
            return false;
        };
        let e = self.idx_data.entries[idx];
        let plen = e.preload_len as usize;
        let elen = e.entry_length as usize;
        let total = plen + elen;
        out.clear();
        if out.capacity() < total {
            out.reserve(total - out.len());
        }
        if plen > 0 {
            let po = e.preload_ofs as usize;
            out.extend_from_slice(&self.dir_data[po..po + plen]);
        }
        if elen > 0 {
            let start = out.len();
            // SAFETY: `read_at_file` / `read_exact` fills every byte of `out[start..start+elen]`
            // before returning `true`; on error `out.clear()` resets length to 0 (`u8` has no Drop).
            unsafe {
                out.set_len(start + elen);
            }
            let ok = if e.archive_index == 0x7fff {
                self.dir_file
                    .get_or_init(|| File::open(&self.dir_path).ok())
                    .as_ref()
                    .and_then(|f| {
                        Self::read_at_file(
                            f,
                            self.idx_data.data_section_offset + e.entry_offset as u64,
                            &mut out[start..],
                        )
                    })
                    .is_some()
            } else if let Some(slot) = self.archive_files.get(e.archive_index as usize) {
                slot.get_or_init(|| {
                    let p = PathBuf::from(format!(
                        "{}_{:03}.vpk",
                        self.prefix.to_string_lossy(),
                        e.archive_index
                    ));
                    File::open(p).ok()
                })
                .as_ref()
                .and_then(|f| Self::read_at_file(f, e.entry_offset as u64, &mut out[start..]))
                .is_some()
            } else {
                let p = PathBuf::from(format!(
                    "{}_{:03}.vpk",
                    self.prefix.to_string_lossy(),
                    e.archive_index
                ));
                File::open(p)
                    .ok()
                    .and_then(|mut f| {
                        f.seek(SeekFrom::Start(e.entry_offset as u64)).ok()?;
                        f.read_exact(&mut out[start..]).ok()
                    })
                    .is_some()
            };
            if !ok {
                out.clear();
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone, Copy)]
struct ZipEntry {
    local_header_off: usize,
    comp_size: usize,
    uncomp_size: usize,
    method: u16,
}

/// Read-only index over a BSP's embedded `LUMP_PAKFILE` (standard ZIP archive).
/// Supports zero-copy slicing over an `mmap`'d or `Arc<Vec<u8>>` BSP buffer with flat-arena FxHash lookup!
pub struct ZipPak {
    backing: SharedBytes,
    base: usize,
    len: usize,
    index: FlatPathIndex,
    entries: Vec<ZipEntry>,
}

impl ZipPak {
    pub fn from_bytes(data: Vec<u8>) -> Self {
        let len = data.len();
        Self::from_shared_slice(SharedBytes::Vec(Arc::new(data)), 0, len)
    }

    pub fn from_arc_slice(backing: Arc<Vec<u8>>, base: usize, len: usize) -> Self {
        Self::from_shared_slice(SharedBytes::Vec(backing), base, len)
    }

    pub fn from_shared_slice(backing: SharedBytes, base: usize, len: usize) -> Self {
        let end_bound = base.saturating_add(len).min(backing.len());
        let data = &backing[base.min(end_bound)..end_bound];
        let mut index = FlatPathIndex::with_capacity(0, 0);
        let mut entries = Vec::new();
        if let Some(eocd) = find_eocd(data) {
            let total_entries =
                u16::from_le_bytes(data[eocd + 10..eocd + 12].try_into().unwrap()) as usize;
            index = FlatPathIndex::with_capacity(total_entries, total_entries * 44);
            entries.reserve(total_entries);
            let cd_size =
                u32::from_le_bytes(data[eocd + 12..eocd + 16].try_into().unwrap()) as usize;
            let cd_off =
                u32::from_le_bytes(data[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
            let mut pos = cd_off;
            let end = (cd_off + cd_size).min(data.len());
            while pos + 46 <= end && &data[pos..pos + 4] == b"PK\x01\x02" {
                let method = u16::from_le_bytes(data[pos + 10..pos + 12].try_into().unwrap());
                let comp_size =
                    u32::from_le_bytes(data[pos + 20..pos + 24].try_into().unwrap()) as usize;
                let uncomp_size =
                    u32::from_le_bytes(data[pos + 24..pos + 28].try_into().unwrap()) as usize;
                let name_len =
                    u16::from_le_bytes(data[pos + 28..pos + 30].try_into().unwrap()) as usize;
                let extra_len =
                    u16::from_le_bytes(data[pos + 30..pos + 32].try_into().unwrap()) as usize;
                let comment_len =
                    u16::from_le_bytes(data[pos + 32..pos + 34].try_into().unwrap()) as usize;
                let local_header_off =
                    u32::from_le_bytes(data[pos + 42..pos + 46].try_into().unwrap()) as usize;
                let name_start = pos + 46;
                let name_end = (name_start + name_len).min(end);
                let raw_name = &data[name_start..name_end];
                if has_kept_zip_ext(raw_name) {
                    let start = index.arena.len();
                    let mut leading = true;
                    for &b in raw_name {
                        let c = if b == b'\\' {
                            b'/'
                        } else {
                            b.to_ascii_lowercase()
                        };
                        if leading && c == b'/' {
                            continue;
                        }
                        leading = false;
                        index.arena.push(c);
                    }
                    index.push_entry_range(start);
                    entries.push(ZipEntry {
                        local_header_off,
                        comp_size,
                        uncomp_size,
                        method,
                    });
                }
                pos = name_end + extra_len + comment_len;
            }
            index.finish_index();
        }
        Self {
            backing,
            base: base.min(end_bound),
            len: end_bound.saturating_sub(base.min(end_bound)),
            index,
            entries,
        }
    }

    /// Zero-copy `mmap` ONLY `LUMP_PAKFILE` (lump 40) from a `.bsp` file without copying!
    pub fn open_from_bsp(bsp_path: &Path) -> Option<Arc<Self>> {
        let mapped = Arc::new(MappedFile::open(bsp_path).ok()?);
        if mapped.len() < 1036 || &mapped[0..4] != b"VBSP" {
            return None;
        }
        let base = 8 + 40 * 16;
        let ofs = u32::from_le_bytes(mapped[base..base + 4].try_into().ok()?) as usize;
        let len = u32::from_le_bytes(mapped[base + 4..base + 8].try_into().ok()?) as usize;
        if len == 0 || ofs.saturating_add(len) > mapped.len() {
            return None;
        }
        Some(Arc::new(Self::from_shared_slice(
            SharedBytes::Mmap(mapped),
            ofs,
            len,
        )))
    }

    #[inline]
    fn data(&self) -> &[u8] {
        &self.backing[self.base..self.base + self.len]
    }

    #[inline]
    pub fn contains_key(&self, normalized_path: &str) -> bool {
        self.index.contains(normalized_path)
    }

    /// Return compressed byte size for LPT scheduling of parallel LZMA VTF decodes.
    #[inline]
    pub fn entry_comp_size(&self, normalized_path: &str) -> Option<usize> {
        let idx = self.index.get(normalized_path)?;
        let e = self.entries[idx];
        Some(if e.method == 14 {
            // LZMA costs ~16x more CPU per byte than uncompressed reads
            e.comp_size.saturating_mul(16)
        } else {
            e.uncomp_size
        })
    }

    pub fn entry_names(&self) -> impl Iterator<Item = &str> {
        self.index.iter_names()
    }

    pub fn read_file(&self, normalized_path: &str) -> Option<Vec<u8>> {
        let data = self.data();
        let idx = self.index.get(normalized_path)?;
        let e = self.entries[idx];
        let lh = e.local_header_off;
        if lh + 30 > data.len() || &data[lh..lh + 4] != b"PK\x03\x04" {
            return None;
        }
        let name_len = u16::from_le_bytes(data[lh + 26..lh + 28].try_into().ok()?) as usize;
        let extra_len = u16::from_le_bytes(data[lh + 28..lh + 30].try_into().ok()?) as usize;
        let start = lh + 30 + name_len + extra_len;
        let end = start + e.comp_size;
        if end > data.len() {
            return None;
        }
        let slice = &data[start..end];
        match e.method {
            0 => Some(slice.to_vec()),
            8 => miniz_oxide::inflate::decompress_to_vec_with_limit(
                slice,
                e.uncomp_size.max(16 * 1024 * 1024),
            )
            .ok(),
            // ZIP method 14: LZMA (used by Valve's `bsp_repack` on modern TF2 maps!)
            // Format: 2B LZMA SDK version + 2B props_size (5) + 5B props + raw LZMA stream
            14 => {
                if slice.len() < 9 {
                    return None;
                }
                let props_len = u16::from_le_bytes([slice[2], slice[3]]) as usize;
                if props_len != 5 || slice.len() < 4 + props_len {
                    return None;
                }
                let props: [u8; 5] = slice[4..9].try_into().ok()?;
                decompress_lzma1(&props, e.uncomp_size as u64, &slice[9..]).ok()
            }
            _ => None,
        }
    }
}

#[inline]
fn has_kept_zip_ext(name: &[u8]) -> bool {
    let Some(dot) = name.iter().rposition(|&b| b == b'.') else {
        return false;
    };
    let ext = &name[dot + 1..];
    ext.eq_ignore_ascii_case(b"vmt")
        || ext.eq_ignore_ascii_case(b"vtf")
        || ext.eq_ignore_ascii_case(b"mdl")
        || ext.eq_ignore_ascii_case(b"vvd")
        || ext.eq_ignore_ascii_case(b"vtx")
        || ext.eq_ignore_ascii_case(b"phy")
        || ext.eq_ignore_ascii_case(b"raw")
        || ext.eq_ignore_ascii_case(b"txt")
        || ext.eq_ignore_ascii_case(b"vbsp")
        || ext.eq_ignore_ascii_case(b"vhv")
        || ext.eq_ignore_ascii_case(b"pcf")
}

fn find_eocd(data: &[u8]) -> Option<usize> {
    if data.len() < 22 {
        return None;
    }
    let min_pos = data.len().saturating_sub(65557);
    let mut pos = data.len() - 22;
    loop {
        if &data[pos..pos + 4] == b"PK\x05\x06" {
            return Some(pos);
        }
        if pos == min_pos {
            break;
        }
        pos -= 1;
    }
    None
}

/// Shared immutable TF2/HL2 VPK index + pre-indexed loose roots cached once per `tf_dir`.
pub struct VpkBundle {
    pub vpks: Vec<VpkArchive>,
    pub loose_roots: Vec<PathBuf>,
    /// Pre-indexed loose files under `{tf, tf/download}/{materials,models,scripts}` so
    /// `has_file`/`read_file` misses execute ZERO kernel `statx()` syscalls!
    pub loose_files: FxHashMap<String, PathBuf>,
}

fn index_loose_subtree(dir: &Path, rel_prefix: &str, out: &mut FxHashMap<String, PathBuf>) {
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
        let key = if rel_prefix.is_empty() {
            name.to_ascii_lowercase()
        } else {
            format!("{rel_prefix}/{}", name.to_ascii_lowercase())
        };
        if ft.is_dir() {
            index_loose_subtree(&p, &key, out);
        } else if ft.is_file() {
            out.entry(key).or_insert(p);
        }
    }
}

impl VpkBundle {
    fn open(tf_dir: &Path) -> Self {
        let mut paths = Vec::with_capacity(4);
        for name in ["tf2_textures_dir.vpk", "tf2_misc_dir.vpk"] {
            let p = tf_dir.join(name);
            if p.is_file() {
                paths.push(p);
            }
        }
        if let Some(parent) = tf_dir.parent() {
            for name in ["hl2/hl2_textures_dir.vpk", "hl2/hl2_misc_dir.vpk"] {
                let p = parent.join(name);
                if p.is_file() {
                    paths.push(p);
                }
            }
        }

        let mut loose_roots = Vec::new();
        if tf_dir.is_dir() {
            loose_roots.push(tf_dir.to_path_buf());
        }
        let dl = tf_dir.join("download");
        if dl.is_dir() {
            loose_roots.push(dl);
        }

        let t_vpk = std::time::Instant::now();
        // Restrict VPK parser workers off active critical cores (LZMA / DemoTimeline)!
        let _vpk_guard = crate::sched::restrict_worker_live();
        // Parse all 4 VPK directory trees + index loose asset dirs IN PARALLEL!
        let (vpks, loose_files) = std::thread::scope(|s| {
            let roots_ref = &loose_roots;
            let h_loose = s.spawn(move || {
                let _g = crate::sched::restrict_worker_live();
                let mut map = FxHashMap::default();
                for root in roots_ref {
                    for sub in ["materials", "models", "scripts"] {
                        let d = root.join(sub);
                        if d.is_dir() {
                            index_loose_subtree(&d, sub, &mut map);
                        }
                    }
                }
                map
            });
            let handles: Vec<_> = paths
                .iter()
                .map(|p| {
                    s.spawn(move || {
                        let _g = crate::sched::restrict_worker_live();
                        VpkArchive::open(p).ok()
                    })
                })
                .collect();
            let vpks: Vec<VpkArchive> = handles
                .into_iter()
                .filter_map(|h| h.join().ok().flatten())
                .collect();
            let loose_files = h_loose.join().unwrap_or_default();
            (vpks, loose_files)
        });

        crate::prof::mark("vpk.open_bundle", t_vpk);
        Self {
            vpks,
            loose_roots,
            loose_files,
        }
    }
}

/// Return the process-cached `Arc<VpkBundle>` for `tf_dir` (strict single-flight: concurrent
/// callers wait on the shared `OnceLock` instead of opening all 4 VPKs twice!).
pub fn shared_tf2_vpks(tf_dir: &Path) -> Arc<VpkBundle> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<OnceLock<Arc<VpkBundle>>>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cell = {
        let mut guard = map.lock().unwrap();
        Arc::clone(
            guard
                .entry(tf_dir.to_path_buf())
                .or_insert_with(|| Arc::new(OnceLock::new())),
        )
    };
    Arc::clone(cell.get_or_init(|| Arc::new(VpkBundle::open(tf_dir))))
}

/// Combined vanilla TF2 asset filesystem:
/// 1. Embedded BSP `LUMP_PAKFILE` (map-local cubemaps, custom textures, models, LUTs)
/// 2. Stock TF2 & HL2 VPKs (`tf2_textures`, `tf2_misc`, `hl2_textures`, `hl2_misc`)
/// 3. Loose files under `tf/` and `tf/download/` (community map assets, fonts, scripts)
#[derive(Clone)]
pub struct AssetStore {
    pub pak: Option<Arc<ZipPak>>,
    pub base: Arc<VpkBundle>,
}

/// Parsed metadata from a Valve Material (`.vmt`) file (DX9 high-settings semantics).
#[derive(Debug, Clone, Default)]
pub struct VmtInfo {
    pub basetexture: Option<String>,
    pub hdr_basetexture: Option<String>,
    pub hdr_compressed_texture: Option<String>,
    pub basetexture2: Option<String>,
    pub texture2: Option<String>,
    pub blendmodulatetexture: Option<String>,
    pub bumpmap: Option<String>,
    pub detail: Option<String>,
    pub detail_scale: f32,
    pub detail_blend_factor: f32,
    pub detail_blend_mode: u8,
    pub lightwarptexture: Option<String>,
    pub phongexponenttexture: Option<String>,
    pub ssbump: bool,
    pub phong: bool,
    pub phong_exponent: f32,
    pub phong_exponent_factor: f32,
    pub phong_boost: f32,
    pub phong_fresnel_ranges: [f32; 3],
    pub phong_albedo_tint: bool,
    pub basemap_alpha_phong_mask: bool,
    pub halflambert: bool,
    pub envmap: bool,
    pub envmap_name: Option<String>,
    pub envmap_tint: [f32; 3],
    pub normalmap_alpha_envmap_mask: bool,
    pub basemap_alpha_envmap_mask: bool,
    pub rimlight: bool,
    pub rimlight_exponent: f32,
    pub rimlight_boost: f32,
    pub rimmask: bool,
    pub alphatest: bool,
    pub translucent: bool,
    pub additive: bool,
    pub decal_modulate: bool,
    pub is_modulate: bool,
    pub mod2x: bool,
    pub is_two_texture: bool,
    pub nocull: bool,
    pub selfillum: bool,
    pub selfillummask: Option<String>,
    pub selfillum_tint: [f32; 3],
    pub selfillum_fresnel: bool,
    pub selfillum_fresnel_minmaxexp: [f32; 3],
    /// True when the VMT's `Proxies` block uses Valve's `InvulnLevel` material proxy
    /// (drives steady `[0 18 13]` vs wearing-off 0.3s `[-31..18]` / `[1..13]` / `[0..1]` flashing).
    pub has_invuln_proxy: bool,
    /// True when the VMT's `Proxies` block uses Valve's `WeaponSkin` proxy (War Paints).
    pub has_weapon_skin_proxy: bool,
    /// `AnimatedTexture` framerate (FPS) when targeting `$bumpmap` / `$bumpframe` (e.g. `70.0` on uber water normal).
    pub animated_bump_fps: f32,
    /// `AnimatedTexture` framerate (FPS) when targeting `$basetexture` / `$frame` (e.g. `1.0` on Festivizer lights).
    pub animated_base_fps: f32,
    pub unlit: bool,
    pub is_water: bool,
    pub is_refract: bool,
    pub is_eye: bool,
    pub half_height_sky: bool,
    /// Affine 2x3 UV matrix `[m00, m01, m02, m10, m11, m12]` parsed from `$basetexturetransform`
    /// (`center CX CY scale SX SY rotate DEG translate TX TY`).
    pub base_tex_transform: Option<[f32; 6]>,
    pub has_scroll: bool,
    /// `TextureScroll` proxy velocity `[du/dt, dv/dt]` for `$basetexturetransform`.
    pub scroll1_vel: [f32; 2],
    /// `TextureScroll` proxy velocity `[du/dt, dv/dt]` for `$texture2transform`.
    pub scroll2_vel: [f32; 2],
    /// `Sine` proxy `[period_secs, min, max]` targeting `$color`.
    pub sine_color: Option<[f32; 3]>,
    /// `Sine` proxy `[period_secs, min, max]` targeting `$alpha`.
    pub sine_alpha: Option<[f32; 3]>,
    pub blend_tint_by_base_alpha: bool,
    pub blend_tint_color_over_base: f32,
    pub has_item_tint_proxy: bool,
    pub colortint_base: Option<[f32; 3]>,
    pub color_tint: [f32; 3],
    pub alpha: f32,
    pub water_fog_start: Option<f32>,
    pub water_fog_end: Option<f32>,
    pub water_depth: Option<f32>,
}

impl AssetStore {
    pub fn open_tf2(tf_dir: &Path, bsp_pak: Option<Vec<u8>>) -> Self {
        let pak = bsp_pak.map(|b| Arc::new(ZipPak::from_bytes(b)));
        Self::with_shared_pak(tf_dir, pak)
    }

    pub fn with_shared_pak(tf_dir: &Path, pak: Option<Arc<ZipPak>>) -> Self {
        Self {
            pak,
            base: shared_tf2_vpks(tf_dir),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.base.vpks.is_empty() && self.pak.is_none()
    }

    #[inline]
    pub fn read_file(&self, path: &str) -> Option<Vec<u8>> {
        let norm = normalize_path_cow(path);
        let key = norm.as_ref();
        if let Some(pak) = &self.pak {
            if let Some(bytes) = pak.read_file(key) {
                return Some(bytes);
            }
        }
        for vpk in &self.base.vpks {
            if let Some(bytes) = vpk.read_file(key) {
                return Some(bytes);
            }
        }
        if let Some(p) = self.base.loose_files.get(key) {
            if let Ok(bytes) = std::fs::read(p) {
                return Some(bytes);
            }
        }
        if !is_indexed_loose_prefix(key) {
            for root in &self.base.loose_roots {
                let p = root.join(key);
                if p.is_file() {
                    if let Ok(bytes) = std::fs::read(&p) {
                        return Some(bytes);
                    }
                }
            }
        }
        None
    }

    /// Read an asset into a caller-owned reusable buffer `out` (avoids repeated multi-MiB `mmap`/`munmap`).
    #[inline]
    pub fn read_file_into(&self, path: &str, out: &mut Vec<u8>) -> bool {
        let norm = normalize_path_cow(path);
        let key = norm.as_ref();
        if let Some(pak) = &self.pak {
            if let Some(bytes) = pak.read_file(key) {
                out.clear();
                out.extend_from_slice(&bytes);
                return true;
            }
        }
        for vpk in &self.base.vpks {
            if vpk.read_file_into(key, out) {
                return true;
            }
        }
        if let Some(p) = self.base.loose_files.get(key) {
            if let Ok(mut f) = File::open(p) {
                out.clear();
                if f.read_to_end(out).is_ok() {
                    return true;
                }
            }
        }
        if !is_indexed_loose_prefix(key) {
            for root in &self.base.loose_roots {
                let p = root.join(key);
                if p.is_file() {
                    if let Ok(mut f) = File::open(&p) {
                        out.clear();
                        if f.read_to_end(out).is_ok() {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Estimate CPU decode cost for LPT work scheduling (higher for LZMA-compressed pak entries).
    #[inline]
    pub fn est_read_cost(&self, path: &str) -> usize {
        let norm = normalize_path_cow(path);
        let key = norm.as_ref();
        if let Some(pak) = &self.pak {
            if let Some(c) = pak.entry_comp_size(key) {
                return c;
            }
        }
        1024
    }

    /// Resolve a material name into parsed DX9 VMT properties.
    pub fn resolve_vmt(&self, mat_name: &str) -> VmtInfo {
        let clean = normalize_mat_path(mat_name);
        let mut info = VmtInfo {
            detail_scale: 4.0,
            detail_blend_factor: 1.0,
            phong_exponent: 10.0,
            phong_exponent_factor: 0.0,
            phong_boost: 1.0,
            phong_fresnel_ranges: [0.05, 0.5, 1.0],
            envmap_tint: [1.0, 1.0, 1.0],
            rimlight_exponent: 4.0,
            rimlight_boost: 1.0,
            selfillum_tint: [1.0, 1.0, 1.0],
            selfillum_fresnel_minmaxexp: [0.0, 1.0, 1.0],
            color_tint: [1.0, 1.0, 1.0],
            alpha: 1.0,
            ..Default::default()
        };
        if self.resolve_vmt_recursive(&clean, 0, &mut info) {
            return info;
        }
        // Fallback: strip BSP cubemap patch prefix `maps/<map>/..._<x>_<y>_<z>`
        if let Some(stripped) = strip_bsp_patch_prefix(&clean) {
            if self.resolve_vmt_recursive(&stripped, 0, &mut info) {
                return info;
            }
        }
        // Direct VTF fallback if no VMT exists
        let direct = format!("materials/{clean}.vtf");
        if self.has_file(&direct) {
            info.basetexture = Some(direct);
        }
        info
    }

    pub fn has_file(&self, path: &str) -> bool {
        let norm = normalize_path_cow(path);
        let key = norm.as_ref();
        if let Some(pak) = &self.pak {
            if pak.contains_key(key) {
                return true;
            }
        }
        if self.base.vpks.iter().any(|v| v.contains_key(key)) {
            return true;
        }
        if self.base.loose_files.contains_key(key) {
            return true;
        }
        if is_indexed_loose_prefix(key) {
            return false;
        }
        self.base.loose_roots.iter().any(|r| r.join(key).is_file())
    }

    /// Resolve a BSP material name into its `$basetexture` `.vtf` bytes.
    pub fn load_material_vtf(&self, mat_name: &str) -> Option<Vec<u8>> {
        let info = self.resolve_vmt(mat_name);
        if let Some(p) = &info.basetexture {
            if let Some(b) = self.read_file(p) {
                return Some(b);
            }
        }
        let clean = normalize_mat_path(mat_name);
        self.read_file(&format!("materials/{clean}.vtf"))
    }

    fn resolve_vmt_recursive(&self, mat_clean: &str, depth: usize, out: &mut VmtInfo) -> bool {
        if depth > 4 {
            return false;
        }
        let vmt_path = if mat_clean.ends_with(".vmt") {
            if mat_clean.starts_with("materials/") {
                mat_clean.to_string()
            } else {
                format!("materials/{mat_clean}")
            }
        } else {
            format!("materials/{mat_clean}.vmt")
        };
        let Some(bytes) = self.read_file(&vmt_path) else {
            return false;
        };
        let text = String::from_utf8_lossy(&bytes);
        let include_target = parse_vmt_text_into(&text, out);
        if let Some(inc) = include_target {
            self.resolve_vmt_recursive(&normalize_mat_path(&inc), depth + 1, out);
        }
        if out.basetexture.is_none() {
            out.basetexture = out.hdr_basetexture.clone();
        }
        true
    }
}

fn parse_vmt_text_into(text: &str, out: &mut VmtInfo) -> Option<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ProxyKind {
        None,
        TextureScroll,
        Sine,
        AnimatedTexture,
    }

    let mut include_target: Option<String> = None;
    let mut saw_shader = false;
    let mut water_fog_color: Option<[f32; 3]> = None;
    let mut water_refract_tint: Option<[f32; 3]> = None;

    // Track nested block depth so DX8/Pyrovision/srgb fallback sub-blocks don't pollute DX9 keys!
    let mut depth_braces: i32 = 0;
    let mut skip_depth: Option<i32> = None;
    let mut pending_skip_block = false;
    let mut in_proxies_depth: Option<i32> = None;
    let mut pending_proxies_block = false;

    // Nested proxy sub-block state (`TextureScroll`, `Sine`)
    let mut active_proxy = ProxyKind::None;
    let mut active_proxy_depth: Option<i32> = None;
    let mut pending_proxy = ProxyKind::None;
    let mut ts_is_tex2: Option<bool> = None;
    let mut ts_rate: f32 = 1.0;
    let mut ts_angle: f32 = 0.0;
    let mut sine_period: f32 = 1.0;
    let mut sine_min: f32 = 0.0;
    let mut sine_max: f32 = 1.0;
    let mut sine_target: u8 = 0; // 1 = $color, 2 = $alpha
    let mut anim_is_bump = false;
    let mut anim_is_base = false;
    let mut anim_fps: f32 = 0.0;

    let flush_proxy = |kind: ProxyKind,
                       ts_is_tex2: Option<bool>,
                       ts_rate: f32,
                       ts_angle: f32,
                       sine_period: f32,
                       sine_min: f32,
                       sine_max: f32,
                       sine_target: u8,
                       anim_is_bump: bool,
                       anim_is_base: bool,
                       anim_fps: f32,
                       out: &mut VmtInfo| {
        match kind {
            ProxyKind::TextureScroll => {
                if ts_rate.is_finite() && ts_angle.is_finite() && ts_rate.abs() > 0.0001 {
                    let rad = ts_angle.to_radians();
                    let vel = [rad.cos() * ts_rate, rad.sin() * ts_rate];
                    match ts_is_tex2 {
                        Some(true) => out.scroll2_vel = vel,
                        Some(false) => out.scroll1_vel = vel,
                        None => {}
                    }
                    if ts_rate.abs() > 0.01 {
                        out.has_scroll = true;
                    }
                }
            }
            ProxyKind::Sine => {
                if sine_period.is_finite()
                    && sine_min.is_finite()
                    && sine_max.is_finite()
                    && sine_period.abs() > 1e-4
                {
                    let params = [sine_period, sine_min, sine_max];
                    if sine_target == 1 {
                        out.sine_color = Some(params);
                    } else if sine_target == 2 {
                        out.sine_alpha = Some(params);
                    }
                }
            }
            ProxyKind::AnimatedTexture => {
                if anim_is_bump && anim_fps.is_finite() && anim_fps > 0.1 {
                    out.animated_bump_fps = anim_fps.clamp(1.0, 240.0);
                }
                if anim_is_base && anim_fps.is_finite() && anim_fps > 0.1 {
                    out.animated_base_fps = anim_fps.clamp(0.25, 240.0);
                }
            }
            ProxyKind::None => {}
        }
    };

    let apply_shader_tok = |tok: &str, out: &mut VmtInfo| {
        if tok == "water" {
            out.is_water = true;
            out.translucent = true;
        } else if tok == "unlitgeneric" {
            out.unlit = true;
        } else if tok == "unlittwotexture" {
            out.unlit = true;
            out.is_two_texture = true;
        } else if tok == "refract" {
            out.is_refract = true;
            out.translucent = true;
        } else if tok == "eyerefract" || tok == "eyes" {
            out.is_eye = true;
        } else if tok == "decalmodulate" {
            out.decal_modulate = true;
            out.translucent = true;
        } else if tok == "modulate" {
            out.is_modulate = true;
            out.translucent = true;
        }
    };

    for raw_line in text.lines() {
        let line = strip_vmt_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        // Count braces on this line
        let opens = line.chars().filter(|&c| c == '{').count() as i32;
        let closes = line.chars().filter(|&c| c == '}').count() as i32;

        if line == "{" {
            depth_braces += 1;
            if pending_skip_block {
                skip_depth = Some(depth_braces);
                pending_skip_block = false;
            }
            if pending_proxies_block {
                in_proxies_depth = Some(depth_braces);
                pending_proxies_block = false;
            }
            if pending_proxy != ProxyKind::None {
                active_proxy = pending_proxy;
                active_proxy_depth = Some(depth_braces);
                pending_proxy = ProxyKind::None;
                ts_is_tex2 = None;
                ts_rate = 1.0;
                ts_angle = 0.0;
                sine_period = 1.0;
                sine_min = 0.0;
                sine_max = 1.0;
                sine_target = 0;
                anim_is_bump = false;
                anim_is_base = false;
                anim_fps = 0.0;
            }
            continue;
        }
        if line == "}" {
            if skip_depth == Some(depth_braces) {
                skip_depth = None;
            }
            if active_proxy_depth == Some(depth_braces) {
                flush_proxy(
                    active_proxy,
                    ts_is_tex2,
                    ts_rate,
                    ts_angle,
                    sine_period,
                    sine_min,
                    sine_max,
                    sine_target,
                    anim_is_bump,
                    anim_is_base,
                    anim_fps,
                    out,
                );
                active_proxy = ProxyKind::None;
                active_proxy_depth = None;
            }
            if in_proxies_depth == Some(depth_braces) {
                in_proxies_depth = None;
            }
            depth_braces = (depth_braces - 1).max(0);
            continue;
        }

        // If we're inside a skipped fallback block (`<dx90`, `dx80`, `pyro_vision`, `hdr_dx8`, etc.), ignore
        if let Some(sd) = skip_depth {
            depth_braces += opens - closes;
            if depth_braces < sd {
                skip_depth = None;
            }
            continue;
        }

        // Single-token header or sub-block name
        if !line.contains(' ') && !line.contains('\t') && opens == 0 && closes == 0 {
            let tok = line.trim_matches('"').to_ascii_lowercase();
            if !saw_shader {
                saw_shader = true;
                apply_shader_tok(&tok, out);
                continue;
            }
            if in_proxies_depth.is_some() {
                if tok == "texturescroll" {
                    pending_proxy = ProxyKind::TextureScroll;
                } else if tok == "sine" {
                    pending_proxy = ProxyKind::Sine;
                } else if tok == "animatedtexture" {
                    pending_proxy = ProxyKind::AnimatedTexture;
                } else {
                    if tok == "invulnlevel" {
                        out.has_invuln_proxy = true;
                    } else if tok == "itemtintcolor" {
                        out.has_item_tint_proxy = true;
                    } else if tok == "weaponskin" {
                        out.has_weapon_skin_proxy = true;
                    }
                    pending_proxy = ProxyKind::None;
                }
                continue;
            }
            // Check for DX8 / low-end / pyrovision sub-blocks to skip cleanly
            if tok.contains("dx8")
                || tok.contains("dx7")
                || tok.contains("dx6")
                || tok.starts_with("<dx9")
                || tok.starts_with("<=dx8")
                || tok.contains("pyro_vision")
                || tok == "360?"
                || tok == "srgb?"
            {
                pending_skip_block = true;
                continue;
            }
            if tok == "proxies" {
                pending_proxies_block = true;
                continue;
            }
            continue;
        }

        // Handle inline `{` / `}` on key-value or header lines
        if opens > 0 || closes > 0 {
            let stripped = line.replace('{', " ").replace('}', " ");
            let tok = stripped.trim().trim_matches('"').to_ascii_lowercase();
            if !saw_shader && !tok.is_empty() && !tok.contains(' ') {
                saw_shader = true;
                apply_shader_tok(&tok, out);
                depth_braces = (depth_braces + opens - closes).max(0);
                continue;
            }
            if tok.contains("dx8") || tok.starts_with("<dx9") || tok.contains("pyro_vision") {
                if opens > closes {
                    skip_depth = Some(depth_braces + 1);
                }
                depth_braces = (depth_braces + opens - closes).max(0);
                continue;
            }
            if in_proxies_depth.is_none() && tok == "proxies" && opens > closes {
                depth_braces = (depth_braces + opens - closes).max(0);
                in_proxies_depth = Some(depth_braces);
                continue;
            }
            if in_proxies_depth.is_some() && opens > closes {
                if tok == "texturescroll" {
                    depth_braces = (depth_braces + opens - closes).max(0);
                    active_proxy = ProxyKind::TextureScroll;
                    active_proxy_depth = Some(depth_braces);
                    ts_is_tex2 = None;
                    ts_rate = 1.0;
                    ts_angle = 0.0;
                    continue;
                } else if tok == "sine" {
                    depth_braces = (depth_braces + opens - closes).max(0);
                    active_proxy = ProxyKind::Sine;
                    active_proxy_depth = Some(depth_braces);
                    sine_period = 1.0;
                    sine_min = 0.0;
                    sine_max = 1.0;
                    sine_target = 0;
                    continue;
                } else if tok == "animatedtexture" {
                    depth_braces = (depth_braces + opens - closes).max(0);
                    active_proxy = ProxyKind::AnimatedTexture;
                    active_proxy_depth = Some(depth_braces);
                    anim_is_bump = false;
                    anim_is_base = false;
                    anim_fps = 0.0;
                    continue;
                } else if tok == "invulnlevel" {
                    out.has_invuln_proxy = true;
                } else if tok == "itemtintcolor" {
                    out.has_item_tint_proxy = true;
                } else if tok == "weaponskin" {
                    out.has_weapon_skin_proxy = true;
                }
            }
            depth_braces = (depth_braces + opens - closes).max(0);
            if let Some(apd) = active_proxy_depth {
                if depth_braces < apd {
                    flush_proxy(
                        active_proxy,
                        ts_is_tex2,
                        ts_rate,
                        ts_angle,
                        sine_period,
                        sine_min,
                        sine_max,
                        sine_target,
                        anim_is_bump,
                        anim_is_base,
                        anim_fps,
                        out,
                    );
                    active_proxy = ProxyKind::None;
                    active_proxy_depth = None;
                }
            }
            if let Some(pd) = in_proxies_depth {
                if depth_braces < pd {
                    in_proxies_depth = None;
                }
            }
        }

        // Inside Proxies, parse TextureScroll and Sine parameters
        if in_proxies_depth.is_some() {
            if let Some((k, v)) = parse_kv_slices(line) {
                if active_proxy == ProxyKind::TextureScroll {
                    if k.eq_ignore_ascii_case("texturescrollvar") {
                        let vl = v.trim().to_ascii_lowercase();
                        if vl == "$texture2transform" {
                            ts_is_tex2 = Some(true);
                        } else if vl == "$basetexturetransform" {
                            ts_is_tex2 = Some(false);
                        }
                    } else if k.eq_ignore_ascii_case("texturescrollrate") {
                        if let Ok(r) = v.trim().parse::<f32>() {
                            ts_rate = r;
                            if r.abs() > 0.01 {
                                out.has_scroll = true;
                            }
                        }
                    } else if k.eq_ignore_ascii_case("texturescrollangle") {
                        if let Ok(a) = v.trim().parse::<f32>() {
                            ts_angle = a;
                        }
                    }
                } else if active_proxy == ProxyKind::Sine {
                    if k.eq_ignore_ascii_case("sineperiod") {
                        if let Ok(p) = v.trim().parse::<f32>() {
                            sine_period = p;
                        }
                    } else if k.eq_ignore_ascii_case("sinemin") {
                        if let Ok(mn) = v.trim().parse::<f32>() {
                            sine_min = mn;
                        }
                    } else if k.eq_ignore_ascii_case("sinemax") {
                        if let Ok(mx) = v.trim().parse::<f32>() {
                            sine_max = mx;
                        }
                    } else if k.eq_ignore_ascii_case("resultvar") {
                        let vl = v.trim().to_ascii_lowercase();
                        if vl == "$color" {
                            sine_target = 1;
                        } else if vl == "$alpha" {
                            sine_target = 2;
                        }
                    }
                } else if active_proxy == ProxyKind::AnimatedTexture {
                    if k.eq_ignore_ascii_case("animatedtexturevar")
                        || k.eq_ignore_ascii_case("animatedtextureframenumvar")
                    {
                        let vl = v.trim().to_ascii_lowercase();
                        if vl == "$bumpmap" || vl == "$bumpframe" {
                            anim_is_bump = true;
                        } else if vl == "$basetexture" || vl == "$frame" {
                            anim_is_base = true;
                        }
                    } else if k.eq_ignore_ascii_case("animatedtextureframerate") {
                        if let Ok(fps) = v.trim().parse::<f32>() {
                            anim_fps = fps;
                        }
                    }
                } else if k.eq_ignore_ascii_case("texturescrollrate") {
                    if let Ok(r) = v.trim().parse::<f32>() {
                        if r.abs() > 0.01 {
                            out.has_scroll = true;
                        }
                    }
                }
            }
            continue;
        }

        if let Some((k, v)) = parse_kv_slices(line) {
            let mut kbuf = [0u8; 40];
            let kb = k.as_bytes();
            let kl = if kb.len() <= kbuf.len() {
                for (dst, &b) in kbuf.iter_mut().zip(kb.iter()) {
                    *dst = b.to_ascii_lowercase();
                }
                std::str::from_utf8(&kbuf[..kb.len()]).unwrap_or("")
            } else {
                ""
            };
            match kl {
                "$basetexture" if out.basetexture.is_none() => {
                    out.basetexture = Some(normalize_vtf_path(v));
                }
                "$iris" if out.is_eye && out.basetexture.is_none() => {
                    out.basetexture = Some(normalize_vtf_path(v));
                }
                "$hdrbasetexture" if out.hdr_basetexture.is_none() => {
                    out.hdr_basetexture = Some(normalize_vtf_path(v));
                }
                "$hdrcompressedtexture" if out.hdr_compressed_texture.is_none() => {
                    out.hdr_compressed_texture = Some(normalize_vtf_path(v));
                }
                "$basetexture2" if out.basetexture2.is_none() => {
                    out.basetexture2 = Some(normalize_vtf_path(v));
                }
                "$texture2" if out.texture2.is_none() => {
                    out.texture2 = Some(normalize_vtf_path(v));
                }
                "$blendmodulatetexture" if out.blendmodulatetexture.is_none() => {
                    out.blendmodulatetexture = Some(normalize_vtf_path(v));
                }
                "$bumpmap" | "$normalmap" if out.bumpmap.is_none() => {
                    out.bumpmap = Some(normalize_vtf_path(v));
                }
                "$detail" if out.detail.is_none() => {
                    out.detail = Some(normalize_vtf_path(v));
                }
                "$detailscale" => {
                    if let Ok(sc) = v.trim().parse::<f32>() {
                        if sc.is_finite() && sc > 0.05 {
                            out.detail_scale = sc.clamp(0.25, 32.0);
                        }
                    }
                }
                "$detailblendfactor" => {
                    if let Ok(f) = v.trim().parse::<f32>() {
                        if f.is_finite() {
                            out.detail_blend_factor = f.clamp(0.0, 2.0);
                        }
                    }
                }
                "$detailblendmode" => {
                    if let Ok(m) = v.trim().parse::<i32>() {
                        out.detail_blend_mode = m.clamp(0, 15) as u8;
                    }
                }
                "$lightwarptexture" if out.lightwarptexture.is_none() => {
                    out.lightwarptexture = Some(normalize_vtf_path(v));
                }
                "$phongexponenttexture" if out.phongexponenttexture.is_none() => {
                    out.phongexponenttexture = Some(normalize_vtf_path(v));
                }
                "$ssbump" => {
                    if parse_vmt_bool(v) {
                        out.ssbump = true;
                    }
                }
                "$phong" => {
                    if parse_vmt_bool(v) {
                        out.phong = true;
                    }
                }
                "$phongexponent" => {
                    if let Ok(e) = v.trim().parse::<f32>() {
                        if e.is_finite() && e > 0.1 {
                            out.phong_exponent = e.clamp(1.0, 256.0);
                        }
                    }
                }
                "$phongexponentfactor" => {
                    if let Ok(e) = v.trim().parse::<f32>() {
                        if e.is_finite() && e > 0.1 {
                            out.phong_exponent_factor = e.clamp(1.0, 256.0);
                        }
                    }
                }
                "$phongboost" => {
                    if let Ok(b) = v.trim().parse::<f32>() {
                        if b.is_finite() {
                            out.phong_boost = b.clamp(0.0, 16.0);
                        }
                    }
                }
                "$phongfresnelranges" => {
                    if let Some(r) = parse_vmt_vec3(v) {
                        out.phong_fresnel_ranges = [
                            r[0].clamp(0.0, 32.0),
                            r[1].clamp(0.0, 32.0),
                            r[2].clamp(0.0, 32.0),
                        ];
                    }
                }
                "$phongalbedotint" => {
                    if parse_vmt_bool(v) {
                        out.phong_albedo_tint = true;
                    }
                }
                "$basemapalphaphongmask" => {
                    if parse_vmt_bool(v) {
                        out.basemap_alpha_phong_mask = true;
                    }
                }
                "$halflambert" => {
                    if parse_vmt_bool(v) {
                        out.halflambert = true;
                    }
                }
                "$envmap" => {
                    let vt = v.trim();
                    if !vt.is_empty() && vt != "0" && !vt.eq_ignore_ascii_case("none") {
                        out.envmap = true;
                        if out.envmap_name.is_none() {
                            out.envmap_name = Some(vt.replace('\\', "/").to_ascii_lowercase());
                        }
                    }
                }
                "$envmaptint" => {
                    if let Some(c) = parse_vmt_color_raw(v, 0.0, 4.0) {
                        out.envmap_tint = c;
                    }
                }
                "$normalmapalphaenvmapmask" => {
                    if parse_vmt_bool(v) {
                        out.normalmap_alpha_envmap_mask = true;
                    }
                }
                "$basealphaenvmapmask" => {
                    if parse_vmt_bool(v) {
                        out.basemap_alpha_envmap_mask = true;
                    }
                }
                "$rimlight" => {
                    if parse_vmt_bool(v) {
                        out.rimlight = true;
                    }
                }
                "$rimlightexponent" => {
                    if let Ok(e) = v.trim().parse::<f32>() {
                        if e.is_finite() && e > 0.1 {
                            out.rimlight_exponent = e.clamp(0.5, 64.0);
                        }
                    }
                }
                "$rimlightboost" => {
                    if let Ok(b) = v.trim().parse::<f32>() {
                        if b.is_finite() {
                            out.rimlight_boost = b.clamp(0.0, 12.0);
                        }
                    }
                }
                "$rimmask" => {
                    if parse_vmt_bool(v) {
                        out.rimmask = true;
                    }
                }
                "$blendtintbybasealpha" => {
                    if parse_vmt_bool(v) {
                        out.blend_tint_by_base_alpha = true;
                    }
                }
                "$blendtintcoloroverbase" => {
                    if let Ok(f) = v.trim().parse::<f32>() {
                        if f.is_finite() {
                            out.blend_tint_color_over_base = f.clamp(0.0, 1.0);
                        }
                    }
                }
                "$colortint_base" => {
                    if let Some(c) = parse_vmt_color_raw(v, 0.0, 1.5) {
                        out.colortint_base = Some(c);
                    }
                }
                "texturescrollrate" => {
                    if let Ok(r) = v.trim().parse::<f32>() {
                        if r.abs() > 0.01 {
                            out.has_scroll = true;
                        }
                    }
                }
                "$alphatest" => {
                    if parse_vmt_bool(v) {
                        out.alphatest = true;
                    }
                }
                "$translucent" => {
                    if parse_vmt_bool(v) {
                        out.translucent = true;
                    }
                }
                "$additive" => {
                    if parse_vmt_bool(v) {
                        out.additive = true;
                        out.translucent = true;
                    }
                }
                "$mod2x" => {
                    if parse_vmt_bool(v) {
                        out.mod2x = true;
                    }
                }
                "$nocull" => {
                    if parse_vmt_bool(v) {
                        out.nocull = true;
                    }
                }
                "$selfillum" => {
                    if parse_vmt_bool(v) {
                        out.selfillum = true;
                    }
                }
                "$selfillummask" if out.selfillummask.is_none() => {
                    out.selfillummask = Some(normalize_vtf_path(v));
                }
                "$selfillumtint" => {
                    if let Some(c) = parse_vmt_color_raw(v, 0.0, 8.0) {
                        out.selfillum_tint = c;
                    }
                }
                "$selfillumfresnel" => {
                    if parse_vmt_bool(v) {
                        out.selfillum_fresnel = true;
                    }
                }
                "$selfillumfresnelminmaxexp" => {
                    if let Some(r) = parse_vmt_vec3(v) {
                        out.selfillum_fresnel_minmaxexp = r;
                    }
                }
                "%compilewater" => {
                    if parse_vmt_bool(v) {
                        out.is_water = true;
                        out.translucent = true;
                    }
                }
                "$alpha" => {
                    if let Ok(a) = v.trim().parse::<f32>() {
                        out.alpha = a.clamp(0.05, 1.0);
                        if a < 0.99 {
                            out.translucent = true;
                        }
                    }
                }
                "$fogcolor" if water_fog_color.is_none() => {
                    if let Some(c) = parse_vmt_color(v) {
                        water_fog_color = Some(c);
                    }
                }
                "$fogstart" if out.water_fog_start.is_none() => {
                    if let Ok(fs) = v.trim().parse::<f32>() {
                        out.water_fog_start = Some(fs);
                    }
                }
                "$fogend" if out.water_fog_end.is_none() => {
                    if let Ok(fe) = v.trim().parse::<f32>() {
                        out.water_fog_end = Some(fe);
                    }
                }
                "$waterdepth" if out.water_depth.is_none() => {
                    if let Ok(wd) = v.trim().parse::<f32>() {
                        out.water_depth = Some(wd);
                    }
                }
                "$refracttint" if water_refract_tint.is_none() => {
                    if let Some(c) = parse_vmt_color(v) {
                        water_refract_tint = Some(c);
                    }
                }
                "$basetexturetransform" => {
                    let vl = v.to_ascii_lowercase();
                    if vl.contains("scale 1 2") || vl.contains("scale 1.0 2.0") {
                        out.half_height_sky = true;
                    }
                    if let Some(m) = parse_vmt_tex_transform(v) {
                        out.base_tex_transform = Some(m);
                    }
                }
                "$color" | "$color2" => {
                    if let Some(c) = parse_vmt_color(v) {
                        out.color_tint = c;
                    }
                }
                "include" if include_target.is_none() => {
                    include_target = Some(v.to_string());
                }
                _ => {}
            }
        }
    }

    if out.is_eye {
        // Subtle glossy cornea reflection on TF2 `EyeRefract` eyeballs without chrome washout,
        // plus approximate `$AmbientOcclTexture` (`eye-extra`) socket darkening so the sclera
        // doesn't glow pure white inside shadowed eye sockets (e.g. Demoman on dark maps).
        out.phong = true;
        out.phong_exponent = 64.0;
        out.phong_boost = 0.22;
        if out.envmap {
            out.envmap_tint = [0.08, 0.08, 0.10];
        }
        if out.colortint_base.is_none() {
            out.colortint_base = Some([0.52, 0.49, 0.47]);
        }
    }
    if out.is_water {
        if let Some(wc) = water_fog_color.or(water_refract_tint) {
            out.color_tint = wc;
        } else if out.color_tint == [1.0, 1.0, 1.0] {
            out.color_tint = [0.16, 0.34, 0.42];
        }
    }
    include_target
}

fn normalize_vtf_path(v: &str) -> String {
    let norm = normalize_path_cow(v.trim());
    let s = norm.as_ref();
    let s = s.strip_prefix("materials/").unwrap_or(s);
    let s = s.strip_suffix(".vtf").unwrap_or(s);
    format!("materials/{s}.vtf")
}

fn parse_vmt_bool(v: &str) -> bool {
    let t = v.trim();
    t == "1" || t.eq_ignore_ascii_case("true")
}

/// Parse Source Engine VMT `$basetexturetransform` string
/// (`"center CX CY scale SX SY rotate DEG translate TX TY"`) into a 2x3 affine UV matrix
/// `[m00, m01, m02, m10, m11, m12]` where `u' = m00*u + m01*v + m02`, `v' = m10*u + m11*v + m12`.
/// Returns `None` if the transform is identity or malformed.
pub(crate) fn parse_vmt_tex_transform(v: &str) -> Option<[f32; 6]> {
    let mut cx = 0.5f32;
    let mut cy = 0.5f32;
    let mut sx = 1.0f32;
    let mut sy = 1.0f32;
    let mut rot_deg = 0.0f32;
    let mut tx = 0.0f32;
    let mut ty = 0.0f32;
    let mut parsed_any = false;

    let tokens: Vec<&str> = v.split_whitespace().collect();
    let mut i = 0usize;
    while i < tokens.len() {
        match tokens[i].to_ascii_lowercase().as_str() {
            "center" if i + 2 < tokens.len() => {
                if let (Ok(x), Ok(y)) = (tokens[i + 1].parse::<f32>(), tokens[i + 2].parse::<f32>())
                {
                    cx = x;
                    cy = y;
                    parsed_any = true;
                }
                i += 3;
            }
            "scale" if i + 2 < tokens.len() => {
                if let (Ok(x), Ok(y)) = (tokens[i + 1].parse::<f32>(), tokens[i + 2].parse::<f32>())
                {
                    sx = x;
                    sy = y;
                    parsed_any = true;
                }
                i += 3;
            }
            "rotate" if i + 1 < tokens.len() => {
                if let Ok(deg) = tokens[i + 1].parse::<f32>() {
                    rot_deg = deg;
                    parsed_any = true;
                }
                i += 2;
            }
            "translate" if i + 2 < tokens.len() => {
                if let (Ok(x), Ok(y)) = (tokens[i + 1].parse::<f32>(), tokens[i + 2].parse::<f32>())
                {
                    tx = x;
                    ty = y;
                    parsed_any = true;
                }
                i += 3;
            }
            _ => {
                i += 1;
            }
        }
    }
    if !parsed_any {
        return None;
    }
    if (sx - 1.0).abs() < 1e-5
        && (sy - 1.0).abs() < 1e-5
        && rot_deg.abs() < 1e-4
        && tx.abs() < 1e-5
        && ty.abs() < 1e-5
    {
        return None;
    }
    // Exact Source Engine `MatrixFromString` order: T(cx+tx, cy+ty) * R(rot_deg) * S(sx, sy) * T(-cx, -cy)
    let (s, c) = rot_deg.to_radians().sin_cos();
    let m00 = c * sx;
    let m01 = -s * sy;
    let m02 = -m00 * cx - m01 * cy + cx + tx;
    let m10 = s * sx;
    let m11 = c * sy;
    let m12 = -m10 * cx - m11 * cy + cy + ty;
    Some([m00, m01, m02, m10, m11, m12])
}

fn parse_vmt_vec3(v: &str) -> Option<[f32; 3]> {
    let inner = v
        .trim()
        .trim_matches(|c| matches!(c, '[' | ']' | '{' | '}' | ' ' | '\t'));
    let mut vals = inner.split_whitespace().filter_map(|s| s.parse::<f32>().ok());
    Some([vals.next()?, vals.next()?, vals.next()?])
}

fn parse_vmt_color_raw(v: &str, lo: f32, hi: f32) -> Option<[f32; 3]> {
    let trimmed = v.trim();
    let is_byte = trimmed.starts_with('{');
    let mut vals = parse_vmt_vec3(trimmed)?;
    if is_byte || vals[0] > 4.0 || vals[1] > 4.0 || vals[2] > 4.0 {
        vals[0] /= 255.0;
        vals[1] /= 255.0;
        vals[2] /= 255.0;
    }
    Some([
        vals[0].clamp(lo, hi),
        vals[1].clamp(lo, hi),
        vals[2].clamp(lo, hi),
    ])
}

fn parse_vmt_color(v: &str) -> Option<[f32; 3]> {
    parse_vmt_color_raw(v, 0.02, 1.5)
}

/// Strip `maps/<mapname>/..._<x>_<y>_<z>` cubemap patch suffixes to fall back to the base VMT.
fn strip_bsp_patch_prefix(clean: &str) -> Option<String> {
    let rest = clean.strip_prefix("maps/")?;
    let (_, after_map) = rest.split_once('/')?;
    let parts: Vec<&str> = after_map.rsplitn(4, '_').collect();
    if parts.len() == 4
        && parts[0].parse::<i32>().is_ok()
        && parts[1].parse::<i32>().is_ok()
        && parts[2].parse::<i32>().is_ok()
    {
        return Some(parts[3].to_string());
    }
    Some(after_map.to_string())
}

fn normalize_mat_path(raw: &str) -> String {
    let norm = normalize_path_cow(raw.trim());
    let s = norm.as_ref();
    s.strip_prefix("materials/").unwrap_or(s).to_string()
}

fn strip_vmt_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return &line[..i];
        }
    }
    line
}

#[inline]
fn is_indexed_loose_prefix(key: &str) -> bool {
    key.starts_with("materials/") || key.starts_with("models/") || key.starts_with("scripts/")
}

#[inline]
fn parse_kv_slices(line: &str) -> Option<(&str, &str)> {
    let b = line.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut toks = [""; 2];
    let mut found = 0usize;
    while i < n && found < 2 {
        while i < n && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        if b[i] == b'"' {
            i += 1;
            let start = i;
            while i < n && b[i] != b'"' {
                i += 1;
            }
            toks[found] = &line[start..i];
            found += 1;
            if i < n {
                i += 1;
            }
        } else {
            let start = i;
            while i < n && !b[i].is_ascii_whitespace() && b[i] != b'"' {
                i += 1;
            }
            toks[found] = &line[start..i];
            found += 1;
        }
    }
    if found >= 2 {
        Some((toks[0], toks[1]))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_vmt(text: &str) -> VmtInfo {
        let mut info = VmtInfo {
            color_tint: [1.0, 1.0, 1.0],
            alpha: 1.0,
            ..Default::default()
        };
        parse_vmt_text_into(text, &mut info);
        info
    }

    #[test]
    fn parses_cappoint_hologram_unlit_two_texture_and_proxies() {
        let vmt = r#"
"UnLitTwoTexture"
{
	"$basetexture"	"models/effects/cappoint_logo_red"
	"$texture2"	"models/effects/cappoint_beam_lines_r"
	"$additive" "1"
	"$model" "1"
//	"$nocull" "1"
	"Proxies"
	{
		"TextureScroll"
		{
			"texturescrollvar" "$texture2transform"
			"texturescrollrate" .1
			"texturescrollangle" 90
		}
		"Sine"
		{
			"Sineperiod" "1"
			"SineMax" "1"
			"SineMin" ".8"
			"resultVar" "$color"
		}
	}
}
"#;
        let info = parse_vmt(vmt);
        assert!(info.unlit);
        assert!(info.is_two_texture);
        assert!(info.additive);
        assert!(!info.is_modulate);
        assert!(!info.nocull);
        assert_eq!(info.basetexture.as_deref(), Some("materials/models/effects/cappoint_logo_red.vtf"));
        assert_eq!(info.texture2.as_deref(), Some("materials/models/effects/cappoint_beam_lines_r.vtf"));
        assert!(info.scroll1_vel[0].abs() < 1e-5 && info.scroll1_vel[1].abs() < 1e-5);
        assert!(info.scroll2_vel[0].abs() < 1e-5 && (info.scroll2_vel[1] - 0.1).abs() < 1e-5);
        assert_eq!(info.sine_color, Some([1.0, 0.8, 1.0]));
        assert_eq!(info.sine_alpha, None);
    }

    #[test]
    fn parses_cappoint_beam_blue_base_scroll() {
        let vmt = r#"
"UnLitTwoTexture"
{
	"$basetexture"	"models/effects/cappoint_beam_lines"
	"$texture2"	"models/effects/cappoint_beam_blue"
	"$additive" "1"
	"$model" "1"
	"Proxies"
	{
		"TextureScroll"
		{
			"texturescrollvar" "$basetexturetransform"
			"texturescrollrate" .2
			"texturescrollangle" 90
		}
	}
}
"#;
        let info = parse_vmt(vmt);
        assert!(info.unlit && info.is_two_texture && info.additive);
        assert_eq!(info.basetexture.as_deref(), Some("materials/models/effects/cappoint_beam_lines.vtf"));
        assert_eq!(info.texture2.as_deref(), Some("materials/models/effects/cappoint_beam_blue.vtf"));
        assert!(info.scroll1_vel[0].abs() < 1e-5 && (info.scroll1_vel[1] - 0.2).abs() < 1e-5);
        assert!(info.scroll2_vel[0].abs() < 1e-5 && info.scroll2_vel[1].abs() < 1e-5);
    }

    #[test]
    fn parses_cappoint_modulate_mod2x_sine_alpha() {
        let vmt = r#"
"Modulate"
{
	"$basetexture"	"models/effects/cappoint_logo_red"
	"$alpha" "1"
	"$modblend" ".43"
	"$model" "1"
	"$mod2x" "1"
	"Proxies"
	{
		"Sine"
		{
			"Sineperiod" ".3"
			"SineMax" ".5"
			"SineMin" ".4"
			"resultVar" "$alpha"
		}
	}
}
"#;
        let info = parse_vmt(vmt);
        assert!(info.is_modulate);
        assert!(info.mod2x);
        assert!(!info.additive);
        assert!(!info.unlit);
        assert_eq!(info.basetexture.as_deref(), Some("materials/models/effects/cappoint_logo_red.vtf"));
        assert_eq!(info.sine_alpha, Some([0.3, 0.4, 0.5]));
        assert_eq!(info.sine_color, None);
    }

    #[test]
    fn parses_tf2_uber_invuln_vmt_and_proxies() {
        let vmt = r#"
"VertexLitGeneric"
{
	"$basetexture"	"models/player/scout/scout_red_invun"
	<dx90
	{
		"$bumpmap" "water/dx80_tfwater001_normal"
	}
	"$bumpmap" "water/tfwater001_normal"
	"$envmap" "effects/invun_red"
	"$halflambert" "1"
	"$selfillum" "1"
	"$selfIllumFresnel" "1"
	"$selfIllumFresnelMinMaxExp" "[0 18 13]"
	"$phong" "1"
	"$phongexponent" "35"
	"$phongboost" "1"
	"$lightwarptexture" "models/player/pyro/pyro_lightwarp"
	"$phongfresnelranges" "[11 1 8]"
	"$rimlight" "1"
	"$rimlightexponent" "11"
	"$rimlightboost" "5"
	"Proxies"
	{
		"AnimatedTexture"
		{
			"animatedtexturevar" "$bumpmap"
			"animatedtextureframenumvar" "$bumpframe"
			"animatedtextureframerate" 70
		}
		"InvulnLevel"
		{
			"resultVar" "$invulnlevel"
		}
		"Sine"
		{
			"resultVar" "$invulnfmax"
			"sineperiod" ".3"
			"sinemin" "$invulnfmaxoutput"
			"sinemax" "18"
		}
	}
}
"#;
        let info = parse_vmt(vmt);
        assert_eq!(info.basetexture.as_deref(), Some("materials/models/player/scout/scout_red_invun.vtf"));
        assert_eq!(info.bumpmap.as_deref(), Some("materials/water/tfwater001_normal.vtf"));
        assert_eq!(info.envmap_name.as_deref(), Some("effects/invun_red"));
        assert!(info.selfillum && info.selfillum_fresnel);
        assert_eq!(info.selfillum_fresnel_minmaxexp, [0.0, 18.0, 13.0]);
        assert!(info.has_invuln_proxy);
        assert!((info.animated_bump_fps - 70.0).abs() < 1e-4);
        assert_eq!(info.phong_fresnel_ranges, [11.0, 1.0, 8.0]);
        assert_eq!(info.rimlight_exponent, 11.0);
        assert_eq!(info.rimlight_boost, 5.0);
        assert_eq!(info.sine_color, None);
        assert_eq!(info.sine_alpha, None);
    }

    #[test]
    fn parses_festivizer_animated_basetexture_proxy() {
        let vmt = r#"
"VertexlitGeneric"
{
	"$baseTexture" "models/weapons/c_items/festive_lights_red"
	">=DX90"
	{
		"$selfillum" 1
	}
	"$selfIllumFresnel" "1"
	"$selfIllumFresnelMinMaxExp" "[10 1 1]"
	"Proxies"
	{
		"AnimatedTexture"
		{
			"animatedtexturevar" "$detail"
			"animatedtextureframenumvar" "$detailframe"
			"animatedtextureframerate" 30
		}
		"AnimatedTexture"
		{
			"animatedtexturevar" "$basetexture"
			"animatedtextureframenumvar" "$frame"
			"animatedtextureframerate" 1
		}
	}
}
"#;
        let info = parse_vmt(vmt);
        assert!(info.selfillum && info.selfillum_fresnel);
        assert_eq!(info.selfillum_fresnel_minmaxexp, [10.0, 1.0, 1.0]);
        assert!((info.animated_base_fps - 1.0).abs() < 1e-4);
        assert_eq!(info.animated_bump_fps, 0.0);
    }

    #[test]
    fn parses_vmt_basetexturetransform_scale_and_rotate() {
        let vmt = r#"
"LightmappedGeneric"
{
    "$basetexture" "glass/glasswindow001a"
    "$basetexturetransform" "center .5 .5 scale 4 4 rotate 45 translate 0 0"
    "$translucent" 1
}
"#;
        let info = parse_vmt(vmt);
        let m = info.base_tex_transform.expect("should parse $basetexturetransform");
        // Center (0.5, 0.5) must be a fixed point
        let u_c = m[0] * 0.5 + m[1] * 0.5 + m[2];
        let v_c = m[3] * 0.5 + m[4] * 0.5 + m[5];
        assert!((u_c - 0.5).abs() < 1e-5 && (v_c - 0.5).abs() < 1e-5);
        // Basis vector (1, 0) rotated 45 deg and scaled by 4 -> (2*sqrt(2), 2*sqrt(2))
        let exp = 4.0 * std::f32::consts::FRAC_1_SQRT_2;
        assert!((m[0] - exp).abs() < 1e-4);
        assert!((m[3] - exp).abs() < 1e-4);
        assert!((m[1] + exp).abs() < 1e-4);
        assert!((m[4] - exp).abs() < 1e-4);
        // Identity transform yields None
        assert_eq!(parse_vmt_tex_transform("center .5 .5 scale 1 1 rotate 0 translate 0 0"), None);
    }

    #[test]
    fn collapses_double_slashes_and_parses_eye_refract_and_water_vmts() {
        assert_eq!(
            normalize_vtf_path("models/props_japan//japanese_bridge01"),
            "materials/models/props_japan/japanese_bridge01.vtf"
        );
        assert_eq!(
            normalize_mat_path("materials\\models\\props_japan//japanese_bridge01"),
            "models/props_japan/japanese_bridge01"
        );

        let eye = parse_vmt(
            r#"
"EyeRefract"
{
    "$Iris" "models/player/shared/eye-iris-blue"
    "$CorneaTexture" "Engine/eye-cornea"
    "$Envmap" "Engine/eye-reflection-cubemap-"
}
"#,
        );
        assert!(eye.is_eye);
        assert_eq!(
            eye.basetexture.as_deref(),
            Some("materials/models/player/shared/eye-iris-blue.vtf")
        );
        assert!(eye.phong);
        assert!(eye.phong_boost <= 0.30, "EyeRefract sclera glare must stay subdued");
        assert!(
            eye.colortint_base.is_some_and(|c| c[0] < 0.6 && c[2] < 0.6),
            "EyeRefract should carry approximate socket ambient occlusion tint"
        );

        let lens = parse_vmt(
            r#"
"Refract"
{
    "$normalmap" "models/weapons/c_items/c_bazaar_sniper_scope_normal"
    "$refractamount" ".05"
}
"#,
        );
        assert!(lens.is_refract);
        assert!(lens.basetexture.is_none());
        assert_eq!(
            lens.bumpmap.as_deref(),
            Some("materials/models/weapons/c_items/c_bazaar_sniper_scope_normal.vtf")
        );

        let water = parse_vmt(
            r#"
"Water"
{
    "$abovewater" 0
    "$refracttint" "[0.95 1.0 0.97]"
    "$normalmap" "water/tfwater001_normal"
    "$fogcolor" "{24 38 53}"
    "$fogstart" "0"
    "$fogend" "300"
    "$waterdepth" "72"
}
"#,
        );
        assert!(water.is_water);
        assert_eq!(
            water.bumpmap.as_deref(),
            Some("materials/water/tfwater001_normal.vtf")
        );
        assert!(water.color_tint[0] < 0.2 && water.color_tint[2] > water.color_tint[0]);
        assert_eq!(water.water_fog_start, Some(0.0));
        assert_eq!(water.water_fog_end, Some(300.0));
        assert_eq!(water.water_depth, Some(72.0));
    }

    #[test]
    fn parses_selfillummask_inside_dx90_block() {
        let vmt = r#"
"VertexLitGeneric"
{
    "$basetexture" "models/props_gameplay/security_fence_light01_on"
    ">=DX90"
    {
        "$selfillum" "1"
        "$selfillummask" "models/props_gameplay/security_fence_light01_selfillummask"
    }
    "<DX90"
    {
        "$basetexture" "models/props_gameplay/security_fence_light01_fallback"
    }
}
"#;
        let info = parse_vmt(vmt);
        assert!(info.selfillum);
        assert_eq!(
            info.basetexture.as_deref(),
            Some("materials/models/props_gameplay/security_fence_light01_on.vtf")
        );
        assert_eq!(
            info.selfillummask.as_deref(),
            Some("materials/models/props_gameplay/security_fence_light01_selfillummask.vtf")
        );
    }
}
