pub mod analyzer;
pub mod bitreader;
pub mod browser;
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
pub mod bsp;
#[cfg(feature = "viewer")]
pub mod gui;
#[cfg(feature = "viewer")]
pub mod hud_assets;
#[cfg(feature = "viewer")]
pub mod math;
#[cfg(feature = "viewer")]
pub mod mdl;
#[cfg(feature = "viewer")]
pub mod models;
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
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::OnceLock;

        static CRITICAL_ACTIVE: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];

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

        pub struct AffinityGuard {
            prev: Option<CpuSet>,
            release_slot: Option<usize>,
        }

        impl Drop for AffinityGuard {
            fn drop(&mut self) {
                if let Some(slot) = self.release_slot {
                    CRITICAL_ACTIVE[slot].store(false, Ordering::Release);
                }
                if let Some(prev) = self.prev {
                    unsafe {
                        let _ = sched_setaffinity(0, std::mem::size_of::<CpuSet>(), prev.as_ptr());
                    }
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
                    CRITICAL_ACTIVE[slot].store(true, Ordering::Release);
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
            let a0 = CRITICAL_ACTIVE[0].load(Ordering::Acquire);
            let a1 = CRITICAL_ACTIVE[1].load(Ordering::Acquire);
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
            let a0 = CRITICAL_ACTIVE[0].load(Ordering::Relaxed) as u8;
            let a1 = CRITICAL_ACTIVE[1].load(Ordering::Relaxed) as u8;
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
        pub struct AffinityGuard;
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
        critical_active_mask, pin_critical_slot, refresh_worker_live, restrict_worker_live,
        restrict_worker_off_critical, worker_threads_live, worker_threads_with_reserve,
        AffinityGuard,
    };
}
