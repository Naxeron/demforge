//! Zero-crate real-time Linux audio output backend:
//! 1. Primary: Native PipeWire (`libpipewire-0.3.so.0` via `dlopen`) with
//!    `PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS`,
//!    native `48 kHz` stereo `f32` (`FL`, `FR`), `node.latency=128/48000` (2.67 ms quantum,
//!    running directly on PipeWire's `SCHED_FIFO` data thread with ZERO resampling!).
//! 2. Fallback: Native ALSA (`libasound.so.2` via `dlopen`) stereo `f32` `48 kHz` low-latency PCM.
//! 3. Graceful silent fallback on headless/bench/non-Unix systems.

use crate::audio::mixer::{MixerBridge, MixerRt, OUTPUT_SAMPLE_RATE};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    PipeWire,
    Alsa,
    Silent,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            BackendKind::PipeWire => "PipeWire RT",
            BackendKind::Alsa => "ALSA PCM",
            BackendKind::Silent => "Disabled",
        }
    }
}

pub struct AudioBackend {
    kind: BackendKind,
    #[cfg(target_os = "linux")]
    _imp: BackendImpl,
}

#[cfg(target_os = "linux")]
enum BackendImpl {
    PipeWire(#[allow(dead_code)] pw::PipeWireStream),
    Alsa(#[allow(dead_code)] alsa::AlsaStream),
    Silent,
}

impl AudioBackend {
    pub fn start(bridge: Arc<MixerBridge>) -> Self {
        #[cfg(target_os = "linux")]
        {
            if let Ok(pw_stream) = pw::PipeWireStream::start(Arc::clone(&bridge)) {
                return Self {
                    kind: BackendKind::PipeWire,
                    _imp: BackendImpl::PipeWire(pw_stream),
                };
            }
            if let Ok(alsa_stream) = alsa::AlsaStream::start(bridge) {
                return Self {
                    kind: BackendKind::Alsa,
                    _imp: BackendImpl::Alsa(alsa_stream),
                };
            }
            Self {
                kind: BackendKind::Silent,
                _imp: BackendImpl::Silent,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = bridge;
            Self {
                kind: BackendKind::Silent,
            }
        }
    }

    pub fn silent() -> Self {
        #[cfg(target_os = "linux")]
        {
            Self {
                kind: BackendKind::Silent,
                _imp: BackendImpl::Silent,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {
                kind: BackendKind::Silent,
            }
        }
    }

    #[inline]
    pub fn kind(&self) -> BackendKind {
        self.kind
    }
}

// =============================================================================
// NATIVE PIPEWIRE BACKEND (`libpipewire-0.3.so.0` via `dlopen`)
// =============================================================================

#[cfg(target_os = "linux")]
mod pw {
    use super::*;
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::atomic::Ordering;
    use std::sync::{Once, OnceLock};

    const RTLD_LAZY: c_int = 1;
    const RTLD_LOCAL: c_int = 0;

    const PW_VERSION_STREAM_EVENTS: u32 = 2;
    const PW_DIRECTION_OUTPUT: u32 = 1;
    const PW_ID_ANY: u32 = u32::MAX;
    const PW_STREAM_FLAG_AUTOCONNECT: u32 = 1 << 0;
    const PW_STREAM_FLAG_MAP_BUFFERS: u32 = 1 << 2;
    const PW_STREAM_FLAG_RT_PROCESS: u32 = 1 << 4;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    // ABI-verified against `/usr/include/pipewire-0.3/pipewire/stream.h` and `/usr/include/spa-0.2/`
    #[repr(C)]
    struct SpaChunk {
        offset: u32,
        size: u32,
        stride: i32,
        flags: i32,
    }
    const _: () = assert!(std::mem::size_of::<SpaChunk>() == 16);

    #[repr(C)]
    struct SpaData {
        data_type: u32,
        flags: u32,
        fd: i64,
        mapoffset: u32,
        maxsize: u32,
        data: *mut c_void,
        chunk: *mut SpaChunk,
    }
    const _: () = assert!(std::mem::size_of::<SpaData>() == 40);

    #[repr(C)]
    struct SpaBuffer {
        n_metas: u32,
        n_datas: u32,
        metas: *mut c_void,
        datas: *mut SpaData,
    }
    const _: () = assert!(std::mem::size_of::<SpaBuffer>() == 24);

    #[repr(C)]
    struct PwBuffer {
        buffer: *mut SpaBuffer,
        user_data: *mut c_void,
        size: u64,
        requested: u64,
        time: u64,
    }
    const _: () = assert!(std::mem::size_of::<PwBuffer>() == 40);

    #[repr(C)]
    struct PwStreamEvents {
        version: u32,
        _pad: u32,
        destroy: Option<unsafe extern "C" fn(*mut c_void)>,
        state_changed: Option<unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_char)>,
        control_info: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
        io_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *mut c_void, u32)>,
        param_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
        add_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
        remove_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
        process: Option<unsafe extern "C" fn(*mut c_void)>,
        drained: Option<unsafe extern "C" fn(*mut c_void)>,
        command: Option<unsafe extern "C" fn(*mut c_void, *const c_void)>,
        trigger_done: Option<unsafe extern "C" fn(*mut c_void)>,
    }
    const _: () = assert!(std::mem::size_of::<PwStreamEvents>() == 96);

    /// Exact pre-encoded `SPA_PARAM_EnumFormat` POD for:
    /// `SPA_AUDIO_FORMAT_F32` (interleaved float32), `48000 Hz`, `2 ch`, `[FL, FR]`.
    /// Generated and verified against `spa_format_audio_raw_build()` from `libspa-0.2`.
    #[repr(C, align(8))]
    struct AlignedPod([u32; 42]);

    static ENUM_FORMAT_F32_48K_STEREO: AlignedPod = AlignedPod([
        0x0000_00a0, 0x0000_000f, 0x0004_0003, 0x0000_0003, 0x0000_0001, 0x0000_0000,
        0x0000_0004, 0x0000_0003, 0x0000_0001, 0x0000_0000, 0x0000_0002, 0x0000_0000,
        0x0000_0004, 0x0000_0003, 0x0000_0001, 0x0000_0000, 0x0001_0001, 0x0000_0000,
        0x0000_0004, 0x0000_0003, 0x0000_011b, 0x0000_0000, 0x0001_0003, 0x0000_0000,
        0x0000_0004, 0x0000_0004, OUTPUT_SAMPLE_RATE, 0x0000_0000, 0x0001_0004, 0x0000_0000,
        0x0000_0004, 0x0000_0004, 0x0000_0002, 0x0000_0000, 0x0001_0005, 0x0000_0000,
        0x0000_0010, 0x0000_000d, 0x0000_0004, 0x0000_0003, 0x0000_0003, 0x0000_0004,
    ]);

    struct PwLib {
        init: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char),
        thread_loop_new: unsafe extern "C" fn(*const c_char, *const c_void) -> *mut c_void,
        thread_loop_get_loop: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        thread_loop_lock: unsafe extern "C" fn(*mut c_void),
        thread_loop_unlock: unsafe extern "C" fn(*mut c_void),
        thread_loop_start: unsafe extern "C" fn(*mut c_void) -> c_int,
        thread_loop_stop: unsafe extern "C" fn(*mut c_void),
        thread_loop_destroy: unsafe extern "C" fn(*mut c_void),
        properties_new_string: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        stream_new_simple: unsafe extern "C" fn(
            *mut c_void,
            *const c_char,
            *mut c_void,
            *const PwStreamEvents,
            *mut c_void,
        ) -> *mut c_void,
        stream_connect: unsafe extern "C" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            *mut *const c_void,
            u32,
        ) -> c_int,
        stream_disconnect: unsafe extern "C" fn(*mut c_void) -> c_int,
        stream_destroy: unsafe extern "C" fn(*mut c_void),
        stream_dequeue_buffer: unsafe extern "C" fn(*mut c_void) -> *mut PwBuffer,
        stream_queue_buffer: unsafe extern "C" fn(*mut c_void, *mut PwBuffer) -> c_int,
    }
    unsafe impl Send for PwLib {}
    unsafe impl Sync for PwLib {}

    fn load_pw() -> Option<&'static PwLib> {
        static LIB: OnceLock<Option<PwLib>> = OnceLock::new();
        static INIT_ONCE: Once = Once::new();
        let lib = LIB
            .get_or_init(|| unsafe {
                let mut h = dlopen(c"libpipewire-0.3.so.0".as_ptr(), RTLD_LAZY | RTLD_LOCAL);
                if h.is_null() {
                    h = dlopen(c"libpipewire-0.3.so".as_ptr(), RTLD_LAZY | RTLD_LOCAL);
                }
                if h.is_null() {
                    return None;
                }
                macro_rules! sym {
                    ($name:literal) => {{
                        let p = dlsym(h, concat!($name, "\0").as_ptr() as *const c_char);
                        if p.is_null() {
                            return None;
                        }
                        std::mem::transmute(p)
                    }};
                }
                Some(PwLib {
                    init: sym!("pw_init"),
                    thread_loop_new: sym!("pw_thread_loop_new"),
                    thread_loop_get_loop: sym!("pw_thread_loop_get_loop"),
                    thread_loop_lock: sym!("pw_thread_loop_lock"),
                    thread_loop_unlock: sym!("pw_thread_loop_unlock"),
                    thread_loop_start: sym!("pw_thread_loop_start"),
                    thread_loop_stop: sym!("pw_thread_loop_stop"),
                    thread_loop_destroy: sym!("pw_thread_loop_destroy"),
                    properties_new_string: sym!("pw_properties_new_string"),
                    stream_new_simple: sym!("pw_stream_new_simple"),
                    stream_connect: sym!("pw_stream_connect"),
                    stream_disconnect: sym!("pw_stream_disconnect"),
                    stream_destroy: sym!("pw_stream_destroy"),
                    stream_dequeue_buffer: sym!("pw_stream_dequeue_buffer"),
                    stream_queue_buffer: sym!("pw_stream_queue_buffer"),
                })
            })
            .as_ref()?;
        INIT_ONCE.call_once(|| unsafe {
            (lib.init)(std::ptr::null_mut(), std::ptr::null_mut());
        });
        Some(lib)
    }

    struct CallbackCtx {
        lib: &'static PwLib,
        stream: *mut c_void,
        mixer: MixerRt,
    }

    /// PipeWire `SCHED_FIFO` real-time process callback.
    unsafe extern "C" fn on_process(userdata: *mut c_void) {
        if userdata.is_null() {
            return;
        }
        let ctx = unsafe { &mut *(userdata as *mut CallbackCtx) };
        if ctx.stream.is_null() {
            return;
        }
        let pw_buf = unsafe { (ctx.lib.stream_dequeue_buffer)(ctx.stream) };
        if pw_buf.is_null() {
            return;
        }
        unsafe {
            let spa_buf = (*pw_buf).buffer;
            if !spa_buf.is_null() && (*spa_buf).n_datas >= 1 && !(*spa_buf).datas.is_null() {
                let data = &mut *(*spa_buf).datas;
                let dst = data.data as *mut f32;
                let chunk = data.chunk;
                if !dst.is_null() && !chunk.is_null() {
                    const STRIDE_BYTES: usize = 8; // 2ch * sizeof(f32)
                    let max_frames = (data.maxsize as usize) / STRIDE_BYTES;
                    let req = (*pw_buf).requested as usize;
                    let n_frames = if req > 0 && req <= max_frames {
                        req
                    } else {
                        max_frames.min(1024)
                    };
                    if n_frames > 0 {
                        let out = std::slice::from_raw_parts_mut(dst, n_frames * 2);
                        ctx.mixer.mix_interleaved_f32(out, n_frames);
                        (*chunk).offset = 0;
                        (*chunk).stride = STRIDE_BYTES as i32;
                        (*chunk).size = (n_frames * STRIDE_BYTES) as u32;
                        (*pw_buf).size = n_frames as u64;
                    }
                }
            }
            (ctx.lib.stream_queue_buffer)(ctx.stream, pw_buf);
        }
    }

    static STREAM_EVENTS: PwStreamEvents = PwStreamEvents {
        version: PW_VERSION_STREAM_EVENTS,
        _pad: 0,
        destroy: None,
        state_changed: None,
        control_info: None,
        io_changed: None,
        param_changed: None,
        add_buffer: None,
        remove_buffer: None,
        process: Some(on_process),
        drained: None,
        command: None,
        trigger_done: None,
    };

    pub struct PipeWireStream {
        lib: &'static PwLib,
        thread_loop: *mut c_void,
        stream: *mut c_void,
        ctx: *mut CallbackCtx,
    }

    // SAFETY: `PipeWireStream` is owned on the main thread; `Drop` stops the PipeWire thread loop
    // before destroying `stream` and reclaiming `ctx`.
    unsafe impl Send for PipeWireStream {}

    impl PipeWireStream {
        pub fn start(bridge: Arc<MixerBridge>) -> Result<Self, &'static str> {
            let lib = load_pw().ok_or("libpipewire-0.3 unavailable")?;

            // Quick socket probe: if neither PIPEWIRE_REMOTE nor XDG_RUNTIME_DIR/pipewire-0 exists,
            // skip PipeWire cleanly so fallback to ALSA is instant.
            let has_pw_socket = std::env::var_os("PIPEWIRE_RUNTIME_DIR")
                .or_else(|| std::env::var_os("XDG_RUNTIME_DIR"))
                .map(|d| std::path::PathBuf::from(d).join("pipewire-0").exists())
                .unwrap_or(false);
            if !has_pw_socket {
                return Err("pipewire-0 socket absent");
            }

            unsafe {
                let thread_loop = (lib.thread_loop_new)(c"demforge-audio".as_ptr(), std::ptr::null());
                if thread_loop.is_null() {
                    return Err("pw_thread_loop_new failed");
                }
                let pw_loop = (lib.thread_loop_get_loop)(thread_loop);
                let ctx = Box::into_raw(Box::new(CallbackCtx {
                    lib,
                    stream: std::ptr::null_mut(),
                    mixer: MixerRt::new(Arc::clone(&bridge)),
                }));

                (lib.thread_loop_lock)(thread_loop);
                let props = (lib.properties_new_string)(
                    c"media.type=Audio media.category=Playback media.role=Game app.name=demforge-view node.name=demforge-audio node.latency=128/48000"
                        .as_ptr(),
                );
                let stream = (lib.stream_new_simple)(
                    pw_loop,
                    c"demforge-view".as_ptr(),
                    props,
                    &STREAM_EVENTS,
                    ctx as *mut c_void,
                );
                if stream.is_null() {
                    (lib.thread_loop_unlock)(thread_loop);
                    (lib.thread_loop_destroy)(thread_loop);
                    drop(Box::from_raw(ctx));
                    return Err("pw_stream_new_simple failed");
                }
                (*ctx).stream = stream;

                let mut params: [*const c_void; 1] =
                    [(&ENUM_FORMAT_F32_48K_STEREO as *const AlignedPod) as *const c_void];
                let flags = PW_STREAM_FLAG_AUTOCONNECT
                    | PW_STREAM_FLAG_MAP_BUFFERS
                    | PW_STREAM_FLAG_RT_PROCESS;
                let rc = (lib.stream_connect)(
                    stream,
                    PW_DIRECTION_OUTPUT,
                    PW_ID_ANY,
                    flags,
                    params.as_mut_ptr(),
                    1,
                );
                (lib.thread_loop_unlock)(thread_loop);
                if rc < 0 {
                    (lib.thread_loop_lock)(thread_loop);
                    (lib.stream_destroy)(stream);
                    (lib.thread_loop_unlock)(thread_loop);
                    (lib.thread_loop_destroy)(thread_loop);
                    drop(Box::from_raw(ctx));
                    return Err("pw_stream_connect failed");
                }

                if (lib.thread_loop_start)(thread_loop) != 0 {
                    (lib.thread_loop_lock)(thread_loop);
                    (lib.stream_disconnect)(stream);
                    (lib.stream_destroy)(stream);
                    (lib.thread_loop_unlock)(thread_loop);
                    (lib.thread_loop_destroy)(thread_loop);
                    drop(Box::from_raw(ctx));
                    return Err("pw_thread_loop_start failed");
                }

                // Store initial expected quantum
                bridge.telemetry.last_quantum.store(128, Ordering::Relaxed);
                Ok(Self {
                    lib,
                    thread_loop,
                    stream,
                    ctx,
                })
            }
        }
    }

    impl Drop for PipeWireStream {
        fn drop(&mut self) {
            unsafe {
                // Stop thread loop FIRST without lock held (PipeWire API requirement).
                (self.lib.thread_loop_stop)(self.thread_loop);
                (self.lib.stream_disconnect)(self.stream);
                (self.lib.stream_destroy)(self.stream);
                (self.lib.thread_loop_destroy)(self.thread_loop);
                drop(Box::from_raw(self.ctx));
            }
        }
    }
}

// =============================================================================
// FALLBACK ALSA BACKEND (`libasound.so.2` via `dlopen`)
// =============================================================================

#[cfg(target_os = "linux")]
mod alsa {
    use super::*;
    use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;

    const RTLD_LAZY: c_int = 1;
    const RTLD_LOCAL: c_int = 0;
    const SND_PCM_STREAM_PLAYBACK: c_int = 0;
    const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
    const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
    const EPIPE: c_long = -32;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    struct AlsaLib {
        open: unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int,
        close: unsafe extern "C" fn(*mut c_void) -> c_int,
        set_params:
            unsafe extern "C" fn(*mut c_void, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int,
        writei: unsafe extern "C" fn(*mut c_void, *const c_void, c_ulong) -> c_long,
        prepare: unsafe extern "C" fn(*mut c_void) -> c_int,
        recover: unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int,
    }
    unsafe impl Send for AlsaLib {}
    unsafe impl Sync for AlsaLib {}

    fn load_alsa() -> Option<&'static AlsaLib> {
        static LIB: OnceLock<Option<AlsaLib>> = OnceLock::new();
        LIB.get_or_init(|| unsafe {
            let mut h = dlopen(c"libasound.so.2".as_ptr(), RTLD_LAZY | RTLD_LOCAL);
            if h.is_null() {
                h = dlopen(c"libasound.so".as_ptr(), RTLD_LAZY | RTLD_LOCAL);
            }
            if h.is_null() {
                return None;
            }
            macro_rules! sym {
                ($name:literal) => {{
                    let p = dlsym(h, concat!($name, "\0").as_ptr() as *const c_char);
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute(p)
                }};
            }
            Some(AlsaLib {
                open: sym!("snd_pcm_open"),
                close: sym!("snd_pcm_close"),
                set_params: sym!("snd_pcm_set_params"),
                writei: sym!("snd_pcm_writei"),
                prepare: sym!("snd_pcm_prepare"),
                recover: sym!("snd_pcm_recover"),
            })
        })
        .as_ref()
    }

    pub struct AlsaStream {
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl AlsaStream {
        pub fn start(bridge: Arc<MixerBridge>) -> Result<Self, &'static str> {
            let lib = load_alsa().ok_or("libasound unavailable")?;
            let mut pcm: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { (lib.open)(&mut pcm, c"default".as_ptr(), SND_PCM_STREAM_PLAYBACK, 0) };
            if rc < 0 || pcm.is_null() {
                return Err("snd_pcm_open failed");
            }
            // Request 10.67 ms latency (~512 frames @ 48 kHz)
            let prc = unsafe {
                (lib.set_params)(
                    pcm,
                    SND_PCM_FORMAT_FLOAT_LE,
                    SND_PCM_ACCESS_RW_INTERLEAVED,
                    2,
                    OUTPUT_SAMPLE_RATE,
                    1,
                    10_667,
                )
            };
            if prc < 0 {
                unsafe {
                    (lib.close)(pcm);
                }
                return Err("snd_pcm_set_params failed");
            }

            let pcm_addr = pcm as usize;
            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop);
            let handle = std::thread::Builder::new()
                .name("demforge-alsa".into())
                .spawn(move || {
                    let pcm = pcm_addr as *mut c_void;
                    let mut mixer = MixerRt::new(Arc::clone(&bridge));
                    const CHUNK: usize = 256;
                    let mut buf = [0.0f32; CHUNK * 2];
                    while !stop_c.load(Ordering::Relaxed) {
                        mixer.mix_interleaved_f32(&mut buf, CHUNK);
                        let mut written = 0usize;
                        while written < CHUNK && !stop_c.load(Ordering::Relaxed) {
                            let rem = CHUNK - written;
                            let ptr = unsafe { buf.as_ptr().add(written * 2) as *const c_void };
                            let n = unsafe { (lib.writei)(pcm, ptr, rem as c_ulong) };
                            if n > 0 {
                                written += n as usize;
                            } else if n == EPIPE {
                                bridge.telemetry.xruns.fetch_add(1, Ordering::Relaxed);
                                unsafe {
                                    (lib.prepare)(pcm);
                                }
                            } else {
                                let r = unsafe { (lib.recover)(pcm, n as c_int, 1) };
                                if r < 0 {
                                    break;
                                }
                            }
                        }
                    }
                    unsafe {
                        (lib.close)(pcm);
                    }
                })
                .map_err(|_| {
                    unsafe {
                        (lib.close)(pcm);
                    }
                    "spawn alsa thread failed"
                })?;

            Ok(Self {
                stop,
                handle: Some(handle),
            })
        }
    }

    impl Drop for AlsaStream {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}
