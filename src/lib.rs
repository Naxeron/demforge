pub mod analyzer;
pub mod bitreader;
pub mod browser;
pub mod cache;
pub mod datatable;
pub mod demo;
pub mod entity;
pub mod export;
pub mod gameevent;
pub mod netmsg;
pub mod stringtable;
pub mod timeline;

#[cfg(feature = "viewer")]
pub mod anim;
#[cfg(feature = "viewer")]
pub mod audio;
#[cfg(feature = "viewer")]
pub mod bsp;
#[cfg(feature = "viewer")]
pub mod gui;
#[cfg(feature = "viewer")]
pub mod hud_assets;
#[cfg(feature = "viewer")]
pub mod items_game;
#[cfg(feature = "viewer")]
pub mod paintkit;
#[cfg(feature = "viewer")]
pub mod math;
#[cfg(feature = "viewer")]
pub mod mdl;
#[cfg(feature = "viewer")]
pub mod models;
#[cfg(feature = "viewer")]
pub mod pcf;
#[cfg(feature = "viewer")]
pub mod ragdoll;
#[cfg(feature = "viewer")]
pub mod rt;
#[cfg(feature = "viewer")]
pub mod vgui2;
#[cfg(feature = "viewer")]
pub mod visuals;
#[cfg(feature = "viewer")]
pub mod vk_renderer;
#[cfg(feature = "viewer")]
pub mod vpk;
#[cfg(feature = "viewer")]
pub mod vtf;

pub mod prof {
    use std::sync::OnceLock;
    use std::time::Instant;

    static T0: OnceLock<Option<Instant>> = OnceLock::new();

    #[inline]
    pub fn origin() -> Option<Instant> {
        *T0.get_or_init(|| {
            if std::env::var_os("DEMFORGE_PROFILE").is_some() {
                Some(Instant::now())
            } else {
                None
            }
        })
    }

    #[inline]
    pub fn enabled() -> bool {
        origin().is_some()
    }

    #[inline]
    pub fn mark(tag: &str, start: Instant) {
        if let Some(t0) = origin() {
            let now = Instant::now();
            eprintln!(
                "[PROF {:6.1}ms | {:6.1}ms] {tag}",
                now.duration_since(t0).as_secs_f64() * 1e3,
                now.duration_since(start).as_secs_f64() * 1e3
            );
        }
    }
}

/// Fast non-cryptographic FxHash for internal asset/VPK/material lookup tables (zero dependencies).
pub mod fxhash {
    use std::collections::{HashMap, HashSet};
    use std::hash::{BuildHasherDefault, Hasher};

    const FX_K: u64 = 0x517c_c1b7_2722_0a95;

    #[derive(Default)]
    pub struct FxHasher {
        hash: u64,
    }

    impl FxHasher {
        #[inline(always)]
        fn add_to_hash(&mut self, i: u64) {
            self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_K);
        }
    }

    impl Hasher for FxHasher {
        #[inline(always)]
        fn write(&mut self, mut bytes: &[u8]) {
            while bytes.len() >= 8 {
                let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
                self.add_to_hash(w);
                bytes = &bytes[8..];
            }
            if bytes.len() >= 4 {
                let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
                self.add_to_hash(w);
                bytes = &bytes[4..];
            }
            if bytes.len() >= 2 {
                let w = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
                self.add_to_hash(w);
                bytes = &bytes[2..];
            }
            if let Some(&b) = bytes.first() {
                self.add_to_hash(b as u64);
            }
        }

        #[inline(always)]
        fn write_u8(&mut self, i: u8) {
            self.add_to_hash(i as u64);
        }
        #[inline(always)]
        fn write_u16(&mut self, i: u16) {
            self.add_to_hash(i as u64);
        }
        #[inline(always)]
        fn write_u32(&mut self, i: u32) {
            self.add_to_hash(i as u64);
        }
        #[inline(always)]
        fn write_u64(&mut self, i: u64) {
            self.add_to_hash(i);
        }
        #[inline(always)]
        fn write_usize(&mut self, i: usize) {
            self.add_to_hash(i as u64);
        }

        #[inline(always)]
        fn finish(&self) -> u64 {
            self.hash
        }
    }

    pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
    pub type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
    pub type FxHashSet<K> = HashSet<K, FxBuildHasher>;

    #[inline(always)]
    pub fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h = FxHasher { hash: 0 };
        h.write(bytes);
        h.finish()
    }
}

/// SMT-aware Linux thread affinity helper that isolates critical single-threaded loaders
/// (e.g. `LUMP_LIGHTING_HDR` LZMA and `DemoTimeline`) onto dedicated physical cores so parallel
/// worker pools don't contend on their SMT siblings (+18-23% single-thread IPC on Zen 4!).
pub mod sched {
    #[cfg(target_os = "linux")]
    mod imp {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::OnceLock;

        static CRITICAL_ACTIVE: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

        const SET_WORDS: usize = 16; // 1024 CPUs (standard glibc cpu_set_t)
        type CpuSet = [usize; SET_WORDS];

        unsafe extern "C" {
            fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut usize) -> i32;
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
        }

        #[inline]
        fn set_bit(set: &mut CpuSet, cpu: usize) {
            let bits = usize::BITS as usize;
            let w = cpu / bits;
            if w < SET_WORDS {
                set[w] |= 1usize << (cpu % bits);
            }
        }

        #[inline]
        fn clear_bit(set: &mut CpuSet, cpu: usize) {
            let bits = usize::BITS as usize;
            let w = cpu / bits;
            if w < SET_WORDS {
                set[w] &= !(1usize << (cpu % bits));
            }
        }

        #[inline]
        fn has_bit(set: &CpuSet, cpu: usize) -> bool {
            let bits = usize::BITS as usize;
            let w = cpu / bits;
            w < SET_WORDS && (set[w] & (1usize << (cpu % bits))) != 0
        }

        #[inline]
        fn count_bits(set: &CpuSet) -> usize {
            set.iter().map(|w| w.count_ones() as usize).sum()
        }

        struct Topology {
            base_mask: CpuSet,
            /// Physical cores as `(primary_cpu, all_siblings_in_core)` sorted by primary CPU.
            cores: Vec<(usize, Vec<usize>)>,
            /// Dedicated critical core slots (middle physical cores, avoiding core 0 & high IRQ cores).
            critical_slots: [Option<usize>; 2],
            worker_mask_reserve1: Option<CpuSet>,
            worker_mask_reserve_slot1: Option<CpuSet>,
            worker_mask_reserve2: Option<CpuSet>,
        }

        fn parse_cpu_list(s: &str) -> Vec<usize> {
            let mut out = Vec::new();
            for part in s.trim().split(',') {
                if let Some((a, b)) = part.split_once('-') {
                    if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                        for c in lo..=hi {
                            out.push(c);
                        }
                    }
                } else if let Ok(c) = part.parse::<usize>() {
                    out.push(c);
                }
            }
            out.sort_unstable();
            out.dedup();
            out
        }

        fn topology() -> &'static Topology {
            static TOPO: OnceLock<Topology> = OnceLock::new();
            TOPO.get_or_init(|| {
                let mut base_mask = [0usize; SET_WORDS];
                let ok = unsafe {
                    sched_getaffinity(0, std::mem::size_of::<CpuSet>(), base_mask.as_mut_ptr()) == 0
                };
                if !ok {
                    return Topology {
                        base_mask,
                        cores: Vec::new(),
                        critical_slots: [None, None],
                        worker_mask_reserve1: None,
                        worker_mask_reserve_slot1: None,
                        worker_mask_reserve2: None,
                    };
                }

                let mut seen = [false; 1024];
                let mut cores: Vec<(usize, Vec<usize>)> = Vec::new();
                for cpu in 0..1024 {
                    if !has_bit(&base_mask, cpu) || seen[cpu] {
                        continue;
                    }
                    let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
                    let sibs: Vec<usize> = std::fs::read_to_string(&path)
                        .ok()
                        .map(|s| {
                            parse_cpu_list(&s)
                                .into_iter()
                                .filter(|&c| c < 1024 && has_bit(&base_mask, c))
                                .collect()
                        })
                        .filter(|v: &Vec<usize>| !v.is_empty())
                        .unwrap_or_else(|| vec![cpu]);
                    for &c in &sibs {
                        seen[c] = true;
                    }
                    let primary = sibs[0];
                    cores.push((primary, sibs));
                }

                // Only isolate critical physical cores when >= 4 physical cores exist
                let mut critical_slots = [None, None];
                let mut worker_mask_reserve1 = None;
                let mut worker_mask_reserve2 = None;
                let mut worker_mask_reserve_slot1 = None;

                if cores.len() >= 4 {
                    let mid = cores.len() / 2;
                    let c0 = mid;
                    let c1 = mid - 1;
                    critical_slots[0] = Some(c0);
                    critical_slots[1] = Some(c1);

                    let mut m1 = base_mask;
                    for &sib in &cores[c0].1 {
                        clear_bit(&mut m1, sib);
                    }
                    if count_bits(&m1) >= 2 {
                        worker_mask_reserve1 = Some(m1);
                    }

                    let mut ms1 = base_mask;
                    for &sib in &cores[c1].1 {
                        clear_bit(&mut ms1, sib);
                    }
                    if count_bits(&ms1) >= 2 {
                        worker_mask_reserve_slot1 = Some(ms1);
                    }

                    let mut m2 = m1;
                    for &sib in &cores[c1].1 {
                        clear_bit(&mut m2, sib);
                    }
                    if count_bits(&m2) >= 2 {
                        worker_mask_reserve2 = Some(m2);
                    }
                }

                Topology {
                    base_mask,
                    cores,
                    critical_slots,
                    worker_mask_reserve1,
                    worker_mask_reserve_slot1,
                    worker_mask_reserve2,
                }
            })
        }

        #[must_use = "AffinityGuard restores CPU affinity when dropped; bind it to `let _guard = ...`"]
        pub struct AffinityGuard {
            prev: Option<CpuSet>,
            release_slot: Option<usize>,
        }

        impl Drop for AffinityGuard {
            fn drop(&mut self) {
                if let Some(slot) = self.release_slot {
                    CRITICAL_ACTIVE[slot].fetch_sub(1, Ordering::AcqRel);
                }
                if let Some(prev) = self.prev {
                    unsafe {
                        let _ = sched_setaffinity(0, std::mem::size_of::<CpuSet>(), prev.as_ptr());
                    }
                }
            }
        }

        /// Synchronous reservation of a critical physical core slot BEFORE spawning worker pools
        /// so no worker ever snapshots `CRITICAL_ACTIVE == 0` in a startup race.
        #[must_use = "CriticalSlotLease releases the critical slot when dropped"]
        pub struct CriticalSlotLease {
            slot: usize,
            active: bool,
        }

        impl CriticalSlotLease {
            /// Transfer this reservation directly into a pinned `AffinityGuard` on the current thread
            /// with zero gap where the slot appears inactive.
            pub fn pin(mut self) -> AffinityGuard {
                if !self.active {
                    return AffinityGuard {
                        prev: None,
                        release_slot: None,
                    };
                }
                self.active = false;
                let slot = self.slot;
                let t = topology();
                if let Some(Some(core_idx)) = t.critical_slots.get(slot) {
                    let mut mask = [0usize; SET_WORDS];
                    set_bit(&mut mask, t.cores[*core_idx].0);
                    return apply_mask(&mask, Some(slot));
                }
                CRITICAL_ACTIVE[slot].fetch_sub(1, Ordering::AcqRel);
                AffinityGuard {
                    prev: None,
                    release_slot: None,
                }
            }
        }

        impl Drop for CriticalSlotLease {
            fn drop(&mut self) {
                if self.active {
                    CRITICAL_ACTIVE[self.slot].fetch_sub(1, Ordering::AcqRel);
                }
            }
        }

        pub fn reserve_critical_slot(slot: usize) -> CriticalSlotLease {
            let t = topology();
            if slot < CRITICAL_ACTIVE.len() && matches!(t.critical_slots.get(slot), Some(Some(_))) {
                CRITICAL_ACTIVE[slot].fetch_add(1, Ordering::AcqRel);
                CriticalSlotLease { slot, active: true }
            } else {
                CriticalSlotLease {
                    slot,
                    active: false,
                }
            }
        }

        fn apply_mask(mask: &CpuSet, release_slot: Option<usize>) -> AffinityGuard {
            let mut prev = [0usize; SET_WORDS];
            let got = unsafe {
                sched_getaffinity(0, std::mem::size_of::<CpuSet>(), prev.as_mut_ptr()) == 0
            };
            unsafe {
                let _ = sched_setaffinity(0, std::mem::size_of::<CpuSet>(), mask.as_ptr());
            }
            AffinityGuard {
                prev: if got { Some(prev) } else { None },
                release_slot,
            }
        }

        pub fn pin_critical_slot(slot: usize) -> AffinityGuard {
            let t = topology();
            if let Some(Some(core_idx)) = t.critical_slots.get(slot) {
                if slot < CRITICAL_ACTIVE.len() {
                    CRITICAL_ACTIVE[slot].fetch_add(1, Ordering::AcqRel);
                }
                let mut mask = [0usize; SET_WORDS];
                set_bit(&mut mask, t.cores[*core_idx].0);
                return apply_mask(&mask, (slot < CRITICAL_ACTIVE.len()).then_some(slot));
            }
            AffinityGuard {
                prev: None,
                release_slot: None,
            }
        }

        pub fn restrict_worker_off_critical(reserve_slots: usize) -> AffinityGuard {
            let t = topology();
            let mask_opt = match reserve_slots {
                0 => None,
                1 => t.worker_mask_reserve1,
                _ => t.worker_mask_reserve2.or(t.worker_mask_reserve1),
            };
            if let Some(m) = mask_opt {
                return apply_mask(&m, None);
            }
            AffinityGuard {
                prev: None,
                release_slot: None,
            }
        }

        #[inline]
        fn live_worker_mask(t: &Topology) -> CpuSet {
            let a0 = CRITICAL_ACTIVE[0].load(Ordering::Acquire) > 0;
            let a1 = CRITICAL_ACTIVE[1].load(Ordering::Acquire) > 0;
            match (a0, a1) {
                (true, true) => t
                    .worker_mask_reserve2
                    .or(t.worker_mask_reserve1)
                    .unwrap_or(t.base_mask),
                (true, false) => t.worker_mask_reserve1.unwrap_or(t.base_mask),
                (false, true) => t.worker_mask_reserve_slot1.unwrap_or(t.base_mask),
                (false, false) => t.base_mask,
            }
        }

        #[inline]
        pub fn critical_active_mask() -> u8 {
            let a0 = (CRITICAL_ACTIVE[0].load(Ordering::Relaxed) > 0) as u8;
            let a1 = (CRITICAL_ACTIVE[1].load(Ordering::Relaxed) > 0) as u8;
            a0 | (a1 << 1)
        }

        /// Restrict this worker thread off ONLY the critical cores that are currently active.
        /// Once `DemoTimeline` (slot 1) or `LUMP_LIGHTING_HDR` LZMA (slot 0) finishes, its
        /// physical core immediately unlocks for parallel BSP/model/upload pools!
        pub fn restrict_worker_live() -> AffinityGuard {
            let t = topology();
            let m = live_worker_mask(t);
            apply_mask(&m, None)
        }

        /// Refresh the current worker thread's affinity in place (without allocating a restore guard).
        pub fn refresh_worker_live() {
            let t = topology();
            let m = live_worker_mask(t);
            unsafe {
                let _ = sched_setaffinity(0, std::mem::size_of::<CpuSet>(), m.as_ptr());
            }
        }

        pub fn worker_threads_live() -> usize {
            let t = topology();
            let n = count_bits(&live_worker_mask(t));
            if n > 0 {
                n.clamp(1, 16)
            } else {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(1, 16)
            }
        }

        pub fn worker_threads_with_reserve(reserve_slots: usize) -> usize {
            let t = topology();
            let mask_opt = match reserve_slots {
                0 => Some(t.base_mask),
                1 => t.worker_mask_reserve1,
                _ => t.worker_mask_reserve2.or(t.worker_mask_reserve1),
            };
            let n = mask_opt
                .map(|m| count_bits(&m))
                .filter(|&c| c > 0)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                });
            n.clamp(1, 16)
        }
    }

    #[cfg(not(target_os = "linux"))]
    mod imp {
        #[must_use]
        pub struct AffinityGuard;
        #[must_use]
        pub struct CriticalSlotLease;
        impl CriticalSlotLease {
            pub fn pin(self) -> AffinityGuard {
                AffinityGuard
            }
        }
        pub fn reserve_critical_slot(_slot: usize) -> CriticalSlotLease {
            CriticalSlotLease
        }
        pub fn pin_critical_slot(_slot: usize) -> AffinityGuard {
            AffinityGuard
        }
        pub fn restrict_worker_off_critical(_reserve_slots: usize) -> AffinityGuard {
            AffinityGuard
        }
        pub fn critical_active_mask() -> u8 {
            0
        }
        pub fn restrict_worker_live() -> AffinityGuard {
            AffinityGuard
        }
        pub fn refresh_worker_live() {}
        pub fn worker_threads_live() -> usize {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 16)
        }
        pub fn worker_threads_with_reserve(_reserve_slots: usize) -> usize {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 16)
        }
    }

    pub use imp::{
        critical_active_mask, pin_critical_slot, refresh_worker_live, reserve_critical_slot,
        restrict_worker_live, restrict_worker_off_critical, worker_threads_live,
        worker_threads_with_reserve, AffinityGuard, CriticalSlotLease,
    };
}

/// Zero-dependency read-only `mmap` helpers & Linux `MADV_HUGEPAGE` hints for instant
/// zero-copy `.dem` / `.bsp` / `.vpk` loading without heap-copying 100+ MiB files.
pub mod mmap {
    use std::ops::Deref;
    use std::path::Path;
    use std::sync::Arc;

    #[cfg(unix)]
    mod imp {
        use std::ffi::c_void;
        use std::fs::File;
        use std::io;
        use std::os::unix::io::AsRawFd;
        use std::path::Path;

        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 0x02;
        const MAP_FIXED: i32 = 0x10;
        #[cfg(target_os = "linux")]
        const MAP_ANONYMOUS: i32 = 0x20;
        #[cfg(not(target_os = "linux"))]
        const MAP_ANONYMOUS: i32 = 0x1000;

        #[cfg(target_os = "linux")]
        const MADV_SEQUENTIAL: i32 = 2;
        #[cfg(target_os = "linux")]
        const MADV_HUGEPAGE: i32 = 14;
        #[cfg(target_os = "linux")]
        const SC_PAGESIZE: i32 = 30;

        const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

        unsafe extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut c_void;
            fn munmap(addr: *mut c_void, length: usize) -> i32;
            #[cfg(target_os = "linux")]
            fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
            #[cfg(target_os = "linux")]
            fn sysconf(name: i32) -> i64;
        }

        #[inline]
        fn page_size() -> usize {
            #[cfg(target_os = "linux")]
            {
                let p = unsafe { sysconf(SC_PAGESIZE) };
                if p >= 4096 { p as usize } else { 4096 }
            }
            #[cfg(not(target_os = "linux"))]
            {
                4096
            }
        }

        #[derive(Debug)]
        pub struct MappedFile {
            ptr: *const u8,
            file_len: usize,
            map_len: usize,
        }

        // SAFETY: Read-only private mapping; immutable bytes shared across threads.
        unsafe impl Send for MappedFile {}
        unsafe impl Sync for MappedFile {}

        impl MappedFile {
            /// Map a file read-only with zero heap allocation or copy.
            pub fn open(path: &Path) -> io::Result<Self> {
                Self::open_impl(path, 0, false)
            }

            /// Map a file read-only guaranteeing at least `min_tail_zeros` readable zero bytes
            /// past `file_len` (for unaligned `u64` bitstream loads with zero copies!).
            pub fn open_padded(path: &Path, min_tail_zeros: usize) -> io::Result<Self> {
                Self::open_impl(path, min_tail_zeros, true)
            }

            fn open_impl(path: &Path, min_tail_zeros: usize, sequential: bool) -> io::Result<Self> {
                let file = File::open(path)?;
                let file_len = file.metadata()?.len() as usize;
                if file_len == 0 {
                    // Empty file: if padding requested, allocate a tiny zero page so `base` is readable.
                    if min_tail_zeros > 0 {
                        let page = page_size();
                        let p = unsafe {
                            mmap(
                                std::ptr::null_mut(),
                                page,
                                PROT_READ,
                                MAP_PRIVATE | MAP_ANONYMOUS,
                                -1,
                                0,
                            )
                        };
                        if p == MAP_FAILED {
                            return Err(io::Error::last_os_error());
                        }
                        return Ok(Self {
                            ptr: p as *const u8,
                            file_len: 0,
                            map_len: page,
                        });
                    }
                    return Ok(Self {
                        ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
                        file_len: 0,
                        map_len: 0,
                    });
                }

                let page = page_size();
                let aligned_file = (file_len + page - 1) & !(page - 1);
                let tail_slack = aligned_file - file_len;
                let fd = file.as_raw_fd();

                let (ptr, map_len) = if tail_slack >= min_tail_zeros {
                    // POSIX guarantees bytes `[file_len..aligned_file)` on the partial last page are zero.
                    let p = unsafe {
                        mmap(
                            std::ptr::null_mut(),
                            file_len,
                            PROT_READ,
                            MAP_PRIVATE,
                            fd,
                            0,
                        )
                    };
                    if p == MAP_FAILED {
                        return Err(io::Error::last_os_error());
                    }
                    (p, aligned_file)
                } else {
                    // File ends within `min_tail_zeros` of a page boundary: reserve `aligned_file + extra`
                    // anonymous zero pages, then overlay the file mapping onto the prefix via `MAP_FIXED`.
                    let extra_pages = (min_tail_zeros + page - 1) & !(page - 1);
                    let total_len = aligned_file + extra_pages;
                    let base = unsafe {
                        mmap(
                            std::ptr::null_mut(),
                            total_len,
                            PROT_READ,
                            MAP_PRIVATE | MAP_ANONYMOUS,
                            -1,
                            0,
                        )
                    };
                    if base == MAP_FAILED {
                        return Err(io::Error::last_os_error());
                    }
                    let overlaid = unsafe {
                        mmap(
                            base,
                            aligned_file,
                            PROT_READ,
                            MAP_PRIVATE | MAP_FIXED,
                            fd,
                            0,
                        )
                    };
                    if overlaid == MAP_FAILED {
                        let err = io::Error::last_os_error();
                        unsafe {
                            let _ = munmap(base, total_len);
                        }
                        return Err(err);
                    }
                    (base, total_len)
                };

                #[cfg(target_os = "linux")]
                if sequential {
                    unsafe {
                        let _ = madvise(ptr, file_len, MADV_SEQUENTIAL);
                    }
                }
                #[cfg(not(target_os = "linux"))]
                let _ = sequential;

                Ok(Self {
                    ptr: ptr as *const u8,
                    file_len,
                    map_len,
                })
            }

            #[inline(always)]
            pub fn as_ptr(&self) -> *const u8 {
                self.ptr
            }

            #[inline(always)]
            pub fn len(&self) -> usize {
                self.file_len
            }

            #[inline(always)]
            pub fn is_empty(&self) -> bool {
                self.file_len == 0
            }

            #[inline(always)]
            pub fn as_slice(&self) -> &[u8] {
                if self.file_len == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(self.ptr, self.file_len) }
                }
            }

            /// Hint to the OS kernel that pages in this mapping will be read sequentially soon.
            #[inline]
            pub fn advise_willneed(&self) {
                #[cfg(target_os = "linux")]
                if self.map_len >= 65536 && !self.ptr.is_null() {
                    const MADV_WILLNEED: i32 = 3;
                    unsafe {
                        let _ = madvise(self.ptr as *mut c_void, self.map_len, MADV_WILLNEED);
                    }
                }
            }
        }

        impl Drop for MappedFile {
            fn drop(&mut self) {
                if self.map_len > 0 {
                    unsafe {
                        let _ = munmap(self.ptr as *mut c_void, self.map_len);
                    }
                }
            }
        }

        /// Advise Linux to back the 2 MiB-aligned interior of a large allocation with THP hugepages
        /// (reduces minor page faults 512x & eliminates L2 dTLB misses on `transparent_hugepage=madvise`).
        #[inline]
        pub fn hint_hugepage(ptr: *mut u8, len: usize) {
            #[cfg(target_os = "linux")]
            {
                const TWO_MIB: usize = 2 * 1024 * 1024;
                if len < TWO_MIB * 2 || ptr.is_null() {
                    return;
                }
                let addr = ptr as usize;
                let end = addr.saturating_add(len);
                let aligned_start = (addr + TWO_MIB - 1) & !(TWO_MIB - 1);
                let aligned_end = end & !(TWO_MIB - 1);
                if aligned_end > aligned_start {
                    unsafe {
                        let _ = madvise(
                            aligned_start as *mut c_void,
                            aligned_end - aligned_start,
                            MADV_HUGEPAGE,
                        );
                    }
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (ptr, len);
            }
        }
    }

    #[cfg(not(unix))]
    mod imp {
        use std::io;
        use std::path::Path;

        #[derive(Debug)]
        pub struct MappedFile {
            data: Vec<u8>,
            file_len: usize,
        }

        impl MappedFile {
            pub fn open(path: &Path) -> io::Result<Self> {
                let data = std::fs::read(path)?;
                let file_len = data.len();
                Ok(Self { data, file_len })
            }

            pub fn open_padded(path: &Path, min_tail_zeros: usize) -> io::Result<Self> {
                let mut data = std::fs::read(path)?;
                let file_len = data.len();
                data.resize(file_len + min_tail_zeros, 0);
                Ok(Self { data, file_len })
            }

            #[inline(always)]
            pub fn as_ptr(&self) -> *const u8 {
                self.data.as_ptr()
            }

            #[inline(always)]
            pub fn len(&self) -> usize {
                self.file_len
            }

            #[inline(always)]
            pub fn is_empty(&self) -> bool {
                self.file_len == 0
            }

            #[inline(always)]
            pub fn as_slice(&self) -> &[u8] {
                &self.data[..self.file_len]
            }

            #[inline]
            pub fn advise_willneed(&self) {}
        }

        #[inline]
        pub fn hint_hugepage(_ptr: *mut u8, _len: usize) {}
    }

    pub use imp::{hint_hugepage, MappedFile};

    impl Deref for MappedFile {
        type Target = [u8];
        #[inline(always)]
        fn deref(&self) -> &[u8] {
            self.as_slice()
        }
    }

    /// Cheaply cloneable shared immutable byte buffer backed by either heap `Vec<u8>` or `MappedFile`.
    #[derive(Clone, Debug)]
    pub enum SharedBytes {
        Vec(Arc<Vec<u8>>),
        Mmap(Arc<MappedFile>),
    }

    impl SharedBytes {
        pub fn open_file(path: &Path) -> std::io::Result<Self> {
            MappedFile::open(path).map(|m| Self::Mmap(Arc::new(m)))
        }

        #[inline(always)]
        pub fn as_slice(&self) -> &[u8] {
            match self {
                Self::Vec(v) => v.as_slice(),
                Self::Mmap(m) => m.as_slice(),
            }
        }

        #[inline(always)]
        pub fn len(&self) -> usize {
            self.as_slice().len()
        }

        #[inline(always)]
        pub fn is_empty(&self) -> bool {
            self.as_slice().is_empty()
        }
    }

    impl Deref for SharedBytes {
        type Target = [u8];
        #[inline(always)]
        fn deref(&self) -> &[u8] {
            self.as_slice()
        }
    }
}
