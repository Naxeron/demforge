use demforge::analyzer::{analyze_file, AnalyzerConfig, HighlightKind, ScanMode};
use demforge::anim::{
    bonemerge_onto_skeleton_mapped, bonemerge_onto_skeleton_with_att, eval_bonemerged_attachment,
    mat3x4_to_col_major_mat4, mul_mat3x4, ActionGestureKind, AirMode, BoneMergeResult,
    JumpGestureKind, PlayerAnimState, PlayerGestureInput, WeaponStance,
};
use demforge::audio::{AudioConfig, AudioEngine, AudioFrameInput, AudioTelemetry};
use demforge::browser::{
    auto_detect_tf_dir, default_demo_dir, locate_map_bsp, scan_demo_dir, sort_demos, DemoSort,
    FolderScan, SequenceClip,
};
use demforge::bsp::{
    angle_matrix, load_bsp_streaming_ex, pack_cubemap_and_key_light, BspEnvironment, BspSeedKind,
    BspTree, BspWorld, ReadyLightmap,
};
use demforge::datatable::{BulletTracerStyle, MuzzleFlashStyle};
use demforge::demo::peek_header_file;
use demforge::export::{render_json, render_sequence_json, render_sequence_vdm, render_vdm};
use demforge::fxhash::FxHashMap;
use demforge::gui::{
    build_ui, configure_style, resolve_active_camera, CameraMode, CameraPoseInput, ClipReadyState,
    GuiState, LeftTab, LoadedMapStats, RightTab, TimelineViewMode, SPEEDS,
};
use demforge::hud_assets::{PreloadedHudAssets, Tf2HudAssets};
use demforge::math::{
    cross3, len3, source_angles_forward, source_angles_right, source_fov_43_to_fov_y, Mat4,
};
use demforge::models::{
    srgb_to_linear_ch, ClassModelPack, ModelBlendPass, ModelSlices, DYN_PROP_FLAG_CART,
    DYN_PROP_FLAG_GROUND_SHADOW,
};
use demforge::pcf::{
    ControlPoint0, EffectKey, EmittedSpriteQuad, FlameHistorySample, HitboxWorldPose,
    ModelHitboxSet, ParticleBank, ParticleWorldManager,
};
use demforge::ragdoll::{
    bake_gib_cluster, bake_ragdoll, mat3x4_to_quat, quat_pos_to_3x4, xform_point_3x4,
    BakedGibCluster, BakedRagdoll, GibPieceVisual, GibSpawnPiece, LocalCapsule, RagdollSpawnParams,
};
use demforge::stringtable::{is_phlogistinator_model_path, resolve_model_path};
use demforge::timeline::{
    add_tf2_viewmodel_bob, CombatTextKind, DemoTimeline, ExplosionKind, ModelStreamBatch,
    PlayerAnimEventKind, RagdollEvent, SampledFrame, WearableSnapshot,
};
use demforge::vgui2::{HudProfile, HudRenderInput, Tf2VguiHud, VguiFs};
use demforge::visuals::{
    compile_custom_post_glsl, delete_named_preset, list_saved_presets, load_lut3d_rgba32,
    load_named_preset, resolve_cli_preset, save_named_preset, write_starter_post_shader,
    VisualConfig, VisualFrameState, VisualPreset,
};
use demforge::vpk::ZipPak;
use demforge::vtf::DecodedVtf;
use demforge::vk_renderer::{
    DynamicLight, EguiDrawData, EntityInstance, Frustum, FxVertex, GlowDraw, HudVertex, ModelDraw,
    PlayerShadowCaster, PortraitPass, Sky3dView, SkyCamBasis, SubmodelDraw, VkRenderer,
    MAX_BONE_MATRICES, MAX_DYNAMIC_LIGHTS,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

struct CliOpts {
    demo_path: Option<PathBuf>,
    browse_dir: Option<PathBuf>,
    tf_dir: Option<PathBuf>,
    map_override: Option<PathBuf>,
    pov_highlights_only: bool,
    vsync: bool,
    no_gui: bool,
    bench_frames: Option<u64>,
    screenshot: Option<PathBuf>,
    start_tick: Option<f64>,
    cl_interp_secs: f32,
    hud_profile: Option<HudProfile>,
    hud_minmode: bool,
    match_hud_mode: i8,
    visual_preset: VisualPreset,
    custom_preset_name: String,
    visual_custom: VisualConfig,
    win_width: Option<u32>,
    win_height: Option<u32>,
    no_audio: bool,
    start_muted: bool,
    master_vol: f32,
}

fn parse_cli() -> CliOpts {
    let mut args = std::env::args().skip(1);
    let mut demo_path: Option<PathBuf> = None;
    let mut browse_dir: Option<PathBuf> = None;
    let mut tf_dir: Option<PathBuf> = None;
    let mut map_override: Option<PathBuf> = None;
    let mut pov_highlights_only = false;
    let mut vsync_flag: Option<bool> = None;
    let mut no_gui = false;
    let mut bench_frames: Option<u64> = None;
    let mut screenshot: Option<PathBuf> = None;
    let mut start_tick: Option<f64> = None;
    let mut cl_interp_secs: f32 = 0.0;
    let mut hud_profile: Option<HudProfile> = Some(HudProfile::Vanilla);
    let mut hud_minmode = false;
    let mut match_hud_mode: i8 = 0;
    let mut preset_spec: Option<String> = None;
    let mut lut_override: Option<String> = None;
    let mut post_shader_override: Option<String> = None;
    let mut pt_spp_override: Option<u32> = None;
    let mut win_width: Option<u32> = None;
    let mut win_height: Option<u32> = None;
    let mut no_audio = false;
    let mut start_muted = false;
    let mut master_vol: f32 = 0.70;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "demforge-view — native Vulkan 1.3 TF2 Demo Studio\n\n\
                     USAGE:\n  \
                       demforge-view [OPTIONS] [demo.dem | demo_folder/]\n\n\
                     Double-click or run with no arguments to open the Media Pool & Welcome Studio.\n\n\
                     OPTIONS:\n  \
                       --tf-dir <DIR>         Path to TF2 'tf/' folder (auto-detected if omitted)\n  \
                       --bsp <FILE>           Override .bsp map file path\n  \
                       --pov                  Filter highlight markers to recording POV player\n  \
                       --vsync                Force FIFO VSync ON (default in interactive GUI)\n  \
                       --uncapped             Run uncapped (IMMEDIATE present mode)\n  \
                       --no-gui               Start in fullscreen 3D monitor mode (press H to toggle)\n  \
                       --tick <N>             Start at specific tick (supports fractional sub-ticks, e.g. 44000.5)\n  \
                       --cl-interp <SEC>      Emulate Source entity interpolation delay in seconds (e.g. 0.01515 or 0.0303)\n  \
                       --hud <MODE>           VGUI2 HUD: vanilla (default), auto, off, or custom HUD name\n  \
                       --hud-minmode          Enable TF2 HUD minimal mode (cl_hud_minmode 1)\n  \
                       --match-hud <MODE>     Match status bar: auto (default), on, or off (tf_use_match_hud)\n  \
                       --preset <SPEC>        Visual preset: vanilla (default), upgraded, custom[:name], or <file.cfg>\n  \
                       --pt-spp <N>           Samples per pixel for Path-Traced --screenshot renders (default 64)\n  \
                       --lut <FILE>           Load a custom .cube / .raw 3D LUT (activates Custom if on Vanilla)\n  \
                       --post-shader <FILE>   Load a custom GLSL 460 fragment post shader (activates Custom if on Vanilla)\n  \
                       --width <PX>           Initial window width in logical pixels (default 1600)\n  \
                       --height <PX>          Initial window height in logical pixels (default 920/900)\n  \
                       --no-audio             Disable audio output engine completely\n  \
                       --mute                 Start muted (press M to unmute)\n  \
                       --volume <0..1.5>      Initial master volume (default 0.70)\n  \
                       --screenshot <FILE>    Save a rendered PPM screenshot and exit\n  \
                       --bench-frames <N>     Render N frames, print FPS/frame-time telemetry, and exit\n\n\
                     SHORTCUTS:\n  \
                       H / F1           Toggle fullscreen 3D monitor (hide/show panels)\n  \
                       F2 / F3 / F4     Toggle Media Pool / Inspector / Timeline panels\n  \
                       F5 / F6 / \\      Cycle Visual Preset / Reload Custom GLSL Shader / Hold Vanilla Compare\n  \
                       1 / 2 / 3        Camera: POV / Free-Cam / Follow Player\n  \
                       WASD + Space/Q   Fly in Free-Cam (Shift = 3x speed, RMB or Tab = mouse look)\n  \
                       Space / K        Play / Pause (J / L = slower / faster)\n  \
                       M                Mute / Unmute audio\n  \
                       Left / Right     Seek +/- 1s (Shift = +/- 1 tick)\n  \
                       I / O            Mark Cut In / Out on timeline\n  \
                       N / P            Jump to Next / Previous highlight (<1 ms)\n  \
                       [ / ]            Cycle followed player\n  \
                       V                Toggle VSync / Uncapped\n  \
                       Ctrl+Q           Quit"
                );
                std::process::exit(0);
            }
            "--tf-dir" => tf_dir = args.next().map(PathBuf::from),
            "--bsp" => map_override = args.next().map(PathBuf::from),
            "--pov" => pov_highlights_only = true,
            "--vsync" => vsync_flag = Some(true),
            "--uncapped" => vsync_flag = Some(false),
            "--no-gui" => no_gui = true,
            "--bench-frames" => bench_frames = args.next().and_then(|s| s.parse().ok()),
            "--screenshot" => screenshot = args.next().map(PathBuf::from),
            "--tick" => start_tick = args.next().and_then(|s| s.parse().ok()),
            "--cl-interp" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<f32>().ok()) {
                    if v.is_finite() {
                        cl_interp_secs = v.clamp(0.0, 0.5);
                    }
                }
            }
            "--hud" => {
                if let Some(s) = args.next() {
                    if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
                        hud_profile = None;
                    } else {
                        hud_profile = Some(HudProfile::from_cli(&s));
                    }
                }
            }
            "--hud-minmode" => hud_minmode = true,
            "--match-hud" => {
                if let Some(v) = args.next() {
                    match v.to_ascii_lowercase().as_str() {
                        "off" | "0" | "false" => match_hud_mode = -1,
                        "on" | "1" | "true" => match_hud_mode = 1,
                        _ => match_hud_mode = 0,
                    }
                }
            }
            "--preset" => preset_spec = args.next(),
            "--pt-spp" => pt_spp_override = args.next().and_then(|s| s.parse().ok()),
            "--lut" => lut_override = args.next(),
            "--post-shader" => post_shader_override = args.next(),
            "--width" => win_width = args.next().and_then(|s| s.parse().ok()),
            "--height" => win_height = args.next().and_then(|s| s.parse().ok()),
            "--no-audio" => no_audio = true,
            "--mute" => start_muted = true,
            "--volume" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<f32>().ok()) {
                    if v.is_finite() {
                        master_vol = v.clamp(0.0, 1.5);
                    }
                }
            }
            other if !other.starts_with('-') && demo_path.is_none() && browse_dir.is_none() => {
                let p = PathBuf::from(other);
                if p.is_dir() {
                    browse_dir = Some(p);
                } else {
                    demo_path = Some(p);
                }
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let tf_dir = tf_dir.or_else(|| auto_detect_tf_dir(demo_path.as_deref()));
    // Interactive studio defaults to VSync (native 360Hz on DP-1, quiet GPU while browsing);
    // benchmark mode defaults to uncapped unless --vsync is explicitly requested.
    let vsync = vsync_flag.unwrap_or(bench_frames.is_none());

    let (mut visual_preset, custom_preset_name, mut visual_custom) = if let Some(spec) = preset_spec {
        match resolve_cli_preset(&spec) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("--preset error: {e}");
                std::process::exit(2);
            }
        }
    } else {
        (VisualPreset::Vanilla, "default".to_owned(), VisualConfig::vanilla())
    };
    if let Some(lut) = lut_override {
        if visual_preset == VisualPreset::Upgraded {
            visual_custom = VisualConfig::upgraded();
        }
        visual_custom.custom_lut_path = lut;
        visual_preset = VisualPreset::Custom;
    }
    if let Some(sh) = post_shader_override {
        if visual_preset == VisualPreset::Upgraded {
            visual_custom = VisualConfig::upgraded();
        }
        visual_custom.custom_post_shader = sh;
        visual_preset = VisualPreset::Custom;
    }
    if let Some(spp) = pt_spp_override {
        let s = spp.clamp(1, 2048);
        visual_custom.pt_screenshot_spp = s;
    }

    CliOpts {
        demo_path,
        browse_dir,
        tf_dir,
        map_override,
        pov_highlights_only,
        vsync,
        no_gui,
        bench_frames,
        screenshot,
        start_tick,
        cl_interp_secs,
        hud_profile,
        hud_minmode,
        match_hud_mode,
        visual_preset,
        custom_preset_name,
        visual_custom,
        win_width,
        win_height,
        no_audio,
        start_muted,
        master_vol,
    }
}

struct WorldPrintStats {
    brush_faces: usize,
    disp_faces: usize,
    static_props: usize,
    overlay_count: usize,
    stages_len: usize,
    has_sky_camera: bool,
    triangles: usize,
    textures: usize,
    cubemaps: usize,
    has_lut: bool,
    has_skybox: bool,
    missing_textures: usize,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

impl WorldPrintStats {
    fn from_world(w: &BspWorld) -> Self {
        Self {
            brush_faces: w.brush_faces,
            disp_faces: w.disp_faces,
            static_props: w.static_props,
            overlay_count: w.overlay_count,
            stages_len: w.stages.len(),
            has_sky_camera: w.sky_camera.is_some(),
            triangles: w.indices.len() / 3,
            textures: w.textures.len().max(w.streamed_texture_count),
            cubemaps: w.cubemaps.len(),
            has_lut: w.color_lut_rgba.is_some(),
            has_skybox: w.env.has_skybox,
            missing_textures: w.missing_textures.len(),
            bounds_min: w.bounds_min,
            bounds_max: w.bounds_max,
        }
    }

    fn empty() -> Self {
        Self {
            brush_faces: 0,
            disp_faces: 0,
            static_props: 0,
            overlay_count: 0,
            stages_len: 0,
            has_sky_camera: false,
            triangles: 0,
            textures: 0,
            cubemaps: 0,
            has_lut: false,
            has_skybox: false,
            missing_textures: 0,
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        }
    }
}

enum StreamLoadMsg {
    /// Emitted incrementally as BSP world/prop/skybox textures decode during Stage 3
    /// so Vulkan uploads them in parallel with BSP Stage 3 / prop baking!
    WorldTextures(Vec<Arc<DecodedVtf>>),
    /// Emitted as soon as BSP geometry + cubemaps (and any unstreamed textures) are ready
    /// (with real lightmap if LZMA already finished, or 1x1 placeholder while LZMA finishes).
    WorldBase {
        map_name: String,
        world: Result<Arc<BspWorld>, String>,
        pak: Option<Arc<ZipPak>>,
    },
    /// Emitted once `LUMP_LIGHTING_HDR` LZMA finishes (only when `WorldBase` used a placeholder).
    Lightmap(ReadyLightmap),
    /// Emitted incrementally as base + dynamic model textures decode during `tl.frame_loop`
    /// so Vulkan uploads them while the GPU would otherwise sit idle!
    ModelTextures {
        chunk: Vec<Arc<DecodedVtf>>,
        is_base: bool,
    },
    /// Emitted as soon as streaming model loading completes (`streamed_tex_count` textures were
    /// already emitted via `ModelTextures` in exact prefix order).
    Models {
        pack: Arc<ClassModelPack>,
        streamed_tex_count: usize,
    },
    /// Emitted as soon as timeline parsing + parallel smoothing completes.
    Timeline(Result<Arc<DemoTimeline>, String>),
    /// Always emitted last after every subtask completes.
    Done { elapsed_ms: f64 },
}

fn compute_demo_model_cache_fp(
    demo_path: &Path,
    bsp_path: Option<&Path>,
    tf_dir: Option<&Path>,
) -> Option<u64> {
    let dfp = demforge::cache::file_fingerprint(demo_path)?;
    let mut h = demforge::cache::Hasher64::new();
    h.write_u64(dfp);
    if let Some(bp) = bsp_path {
        if let Some(bfp) = demforge::cache::file_fingerprint(bp) {
            h.write_u64(bfp);
        }
    }
    if let Some(tf) = tf_dir {
        h.write_u64(demforge::cache::tf_dir_fingerprint(tf));
    }
    Some(h.finish())
}

/// Spawn a fully pipelined, streaming demo + BSP + dynamic model loader on a background
/// coordinator thread:
/// - Peeks the 1072-byte `HL2DEMO` header (~0.05 ms) to learn `map_name` immediately
/// - Runs `DemoTimeline::load_with_model_stream_arc`, `load_bsp_streaming_ex`, and
///   `ClassModelPack::load_streaming_arc_cached` simultaneously across CPU cores
/// - Checks zero-copy binary disk caches (`tl_*.dftl`, `bsp_*.dfbsp`, `base_*.dfbase`, `dmod_*.dfmod`)
/// - Pauses background disk cache writes until `Done` so cold loads get 0% CPU/IO contention!
#[allow(clippy::too_many_arguments)]
fn spawn_streaming_demo_load(
    demo_path: PathBuf,
    pov_only: bool,
    tf_dir: Option<PathBuf>,
    map_override: Option<PathBuf>,
    cur_loaded_map: String,
    cur_loaded_pak: Option<Arc<ZipPak>>,
    cur_seed_models: Vec<(String, i32)>,
    resident_base_tex_count: usize,
    stream_model_textures: bool,
) -> Receiver<StreamLoadMsg> {
    // Reserve BOTH critical physical cores SYNCHRONOUSLY before returning to `main()` so
    // `hud_preload`, `browser_scan`, `VkRenderer::new`, `BaseModelCache`, and BSP Stage 1
    // workers can NEVER schedule on top of LZMA (slot 0) or DemoTimeline (slot 1)!
    let lit_lease = demforge::sched::reserve_critical_slot(0);
    let tl_lease = demforge::sched::reserve_critical_slot(1);

    let (out_tx, out_rx) = mpsc::channel();
    std::thread::spawn(move || {
        // Hold background cache writes until this load completes so cold loads face zero contention!
        let _pause_bg = demforge::cache::pause_bg_saves();
        let t0 = Instant::now();
        let peeked_map = peek_header_file(&demo_path).ok().map(|h| h.map_name);

        if let Some(ref map_name) = peeked_map {
            let same_map = !cur_loaded_map.is_empty() && map_name.as_str() == cur_loaded_map;
            let resolved_bsp_path = map_override
                .clone()
                .or_else(|| tf_dir.as_deref().and_then(|tf| locate_map_bsp(tf, map_name)))
                .filter(|p| p.exists());
            let demo_cache_fp = compute_demo_model_cache_fp(
                &demo_path,
                resolved_bsp_path.as_deref(),
                tf_dir.as_deref(),
            );
            let bsp_path = if same_map { None } else { resolved_bsp_path };

            let (pak_tx, pak_rx) = mpsc::channel::<Option<Arc<ZipPak>>>();
            let (batch_tx, batch_rx) = mpsc::channel::<ModelStreamBatch>();

            if same_map {
                let _ = pak_tx.send(cur_loaded_pak.clone());
                if !cur_seed_models.is_empty() {
                    let _ = batch_tx.send(ModelStreamBatch {
                        seed_props: cur_seed_models,
                        ..ModelStreamBatch::default()
                    });
                }
            } else if bsp_path.is_none() || tf_dir.is_none() {
                let _ = pak_tx.send(None);
                let _ = out_tx.send(StreamLoadMsg::WorldBase {
                    map_name: map_name.clone(),
                    world: Err("BSP file not found".into()),
                    pak: None,
                });
            }

            std::thread::scope(|s| {
                let out_ref = &out_tx;
                let tf_ref = tf_dir.as_deref();
                let dp_ref = demo_path.as_path();

                let h_bsp = if let (Some(bp), Some(tf)) = (bsp_path.as_deref(), tf_ref) {
                    let map_c = map_name.clone();
                    let bsp_batch_tx = batch_tx.clone();
                    Some(s.spawn(move || {
                        let t_bsp = Instant::now();
                        let pak_tx_opt = std::sync::Mutex::new(Some(pak_tx));
                        let pak_for_world: std::sync::Mutex<Option<Arc<ZipPak>>> =
                            std::sync::Mutex::new(None);
                        let mut emitted_world = false;
                        let res = load_bsp_streaming_ex(
                            bp,
                            tf,
                            Some(lit_lease),
                            |pak| {
                                demforge::prof::mark("bundle.pak_ready", t_bsp);
                                *pak_for_world.lock().unwrap() = pak.clone();
                                if let Some(tx) = pak_tx_opt.lock().unwrap().take() {
                                    let _ = tx.send(pak);
                                }
                            },
                            Some(move |reqs: Vec<(String, i32)>| {
                                let _ = bsp_batch_tx.send(ModelStreamBatch {
                                    seed_props: reqs,
                                    ..ModelStreamBatch::default()
                                });
                            }),
                            if stream_model_textures {
                                Some(move |chunk: Vec<Arc<DecodedVtf>>| {
                                    let _ = out_ref.send(StreamLoadMsg::WorldTextures(chunk));
                                })
                            } else {
                                None
                            },
                            |world| {
                                demforge::prof::mark("bundle.world_base_ready", t_bsp);
                                emitted_world = true;
                                let _ = out_ref.send(StreamLoadMsg::WorldBase {
                                    map_name: map_c.clone(),
                                    world: Ok(world),
                                    pak: pak_for_world.lock().unwrap().take(),
                                });
                            },
                            |lm| {
                                demforge::prof::mark("bundle.lightmap_ready", t_bsp);
                                let _ = out_ref.send(StreamLoadMsg::Lightmap(lm));
                            },
                        );
                        if let Some(tx) = pak_tx_opt.lock().unwrap().take() {
                            let _ = tx.send(None);
                        }
                        if let Err(e) = res {
                            if !emitted_world {
                                let _ = out_ref.send(StreamLoadMsg::WorldBase {
                                    map_name: map_c,
                                    world: Err(e),
                                    pak: None,
                                });
                            }
                        }
                        demforge::prof::mark("bundle.bsp_total", t_bsp);
                    }))
                } else {
                    drop(lit_lease);
                    drop(pak_tx);
                    None
                };

                let h_mods = tf_ref.map(|tf| {
                    let mod_tx = out_tx.clone();
                    s.spawn(move || {
                        let t_m = Instant::now();
                        let (pack, streamed_tex_count) = ClassModelPack::load_streaming_arc_cached(
                            tf,
                            pak_rx,
                            batch_rx,
                            demo_cache_fp,
                            resident_base_tex_count,
                            if stream_model_textures {
                                Some(move |chunk: Vec<Arc<DecodedVtf>>, is_base: bool| {
                                    let _ = mod_tx
                                        .send(StreamLoadMsg::ModelTextures { chunk, is_base });
                                })
                            } else {
                                None
                            },
                        );
                        demforge::prof::mark("bundle.demo_models", t_m);
                        let _ = out_ref.send(StreamLoadMsg::Models {
                            pack,
                            streamed_tex_count,
                        });
                    })
                });

                let t_tl = Instant::now();
                let tl_res = DemoTimeline::load_with_model_stream_arc(
                    dp_ref,
                    pov_only,
                    Some(tl_lease),
                    move |batch| batch_tx.send(batch).is_ok(),
                    || {
                        demforge::prof::mark("bundle.tl_models_ready", t_tl);
                    },
                )
                .map_err(|e| e.to_string());
                demforge::prof::mark("bundle.tl_total", t_tl);
                let _ = out_ref.send(StreamLoadMsg::Timeline(tl_res));

                if let Some(h) = h_mods {
                    let _ = h.join();
                }
                if let Some(h) = h_bsp {
                    let _ = h.join();
                }
            });
        } else {
            // Header peek failed (corrupt or missing demo file) — release leases cleanly
            drop(lit_lease);
            drop(tl_lease);
            let tl_res = DemoTimeline::load_arc(&demo_path, pov_only).map_err(|e| e.to_string());
            let _ = out_tx.send(StreamLoadMsg::Timeline(tl_res));
        }

        let _ = out_tx.send(StreamLoadMsg::Done {
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    });
    out_rx
}

fn spawn_hud_preload(tf_dir: PathBuf) -> Receiver<PreloadedHudAssets> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let pre = PreloadedHudAssets::load_bg(&tf_dir);
        let _ = tx.send(pre);
    });
    rx
}

struct LoadedVguiHud {
    hud: Tf2VguiHud,
    toast: Option<String>,
}

fn spawn_vgui_preload(
    tf_dir: PathBuf,
    profile: HudProfile,
    minmode: bool,
    toast: Option<String>,
) -> Receiver<LoadedVguiHud> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _guard = demforge::sched::restrict_worker_live();
        let hud = Tf2VguiHud::load(&tf_dir, profile, minmode);
        let _ = tx.send(LoadedVguiHud { hud, toast });
    });
    rx
}

fn spawn_particle_preload(tf_dir: PathBuf) -> Receiver<Arc<ParticleBank>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _guard = demforge::sched::restrict_worker_live();
        let bank = ParticleBank::load_from_tf_dir_arc(&tf_dir);
        let _ = tx.send(bank);
    });
    rx
}

fn spawn_browser_scan(browser_dir: PathBuf, tf_dir: Option<PathBuf>) -> Receiver<FolderScan> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _guard = demforge::sched::restrict_worker_off_critical(2);
        let t = Instant::now();
        let scan = scan_demo_dir(&browser_dir, tf_dir.as_deref());
        demforge::prof::mark("app.scan_demo_dir", t);
        let _ = tx.send(scan);
    });
    rx
}

/// Active non-blocking streaming demo load (used for both interactive `demforge-view demo.dem`
/// startup with live GPU texture streaming AND interactive Studio demo switching!).
struct ActiveStreamLoad {
    path: PathBuf,
    demo_fp: Option<u64>,
    demo_cache_fp: Option<u64>,
    pov_only: bool,
    jump_to_tick: Option<f64>,
    /// True when the viewport has no active demo yet -> stream WorldTextures & ModelTextures
    /// straight into Vulkan incrementally as they arrive (0-stall CPU <-> GPU overlap!).
    stream_to_gpu: bool,
    rx: Receiver<StreamLoadMsg>,
    pending_world: Option<(String, Result<Arc<BspWorld>, String>, Option<Arc<ZipPak>>)>,
    pending_lm: Option<ReadyLightmap>,
    pending_models: Option<(Arc<ClassModelPack>, usize)>,
    pending_timeline: Option<Result<Arc<DemoTimeline>, String>>,
    world_uploaded: bool,
    models_uploaded: bool,
    world_stats: WorldPrintStats,
    has_bsp: bool,
    loaded_map_name: String,
    loaded_pak: Option<Arc<ZipPak>>,
    started_at: Instant,
}

struct BatchScanResult {
    counts: Vec<(PathBuf, usize, u32)>,
    elapsed_ms: f64,
}

/// Fully prefetched & Frame-1 pre-warmed Sequence clip state so multi-demo & multi-map NLE cuts
/// execute in **0.0 ms** with zero `device_wait_idle()`, zero ragdoll/decal warmup hitch, and
/// zero dropped frames!
struct PreparedClipState {
    clip_id: u64,
    demo_path: PathBuf,
    demo_fp: Option<u64>,
    pov_only: bool,
    start_tick: i32,
    map_name: String,
    demo_cache_fp: u64,
    timeline: Arc<DemoTimeline>,
    model_pack: Arc<ClassModelPack>,
    /// Owned ONLY until `VkRenderer::begin_standby_world` takes it (dropped once resident on GPU).
    pending_world: Option<Arc<BspWorld>>,
    has_bsp: bool,
    map_pak: Option<Arc<ZipPak>>,
    map_stats: LoadedMapStats,
    seed_submodel_suppress_tick: Vec<i32>,
    seed_prop_suppress_tick: Vec<i32>,
    ragdoll_cache: FxHashMap<usize, CachedBakedRagdoll>,
    decal_cache: WorldDecalCache,
    particle_mgr: Option<ParticleWorldManager>,
}

struct ActivePrefetchJob {
    clip_id: u64,
    demo_path: PathBuf,
    start_tick: i32,
    pov_only: bool,
    rx: Receiver<Result<PreparedClipState, String>>,
}

#[allow(clippy::too_many_arguments)]
fn spawn_clip_prefetch(
    clip_id: u64,
    demo_path: PathBuf,
    start_tick: i32,
    pov_only: bool,
    tf_dir: Option<PathBuf>,
    map_override: Option<PathBuf>,
    resident_base_tex_count: usize,
    cl_interp_secs: f32,
    fov_deg: f32,
    vm_fov_deg: f32,
    particle_bank: Arc<ParticleBank>,
    existing_timeline: Option<Arc<DemoTimeline>>,
    existing_pack: Option<(u64, Arc<ClassModelPack>)>,
    existing_map: Option<(String, Arc<BspTree>, BspEnvironment, Option<Arc<ZipPak>>, LoadedMapStats)>,
) -> ActivePrefetchJob {
    let (tx, rx) = mpsc::channel();
    let job_path = demo_path.clone();
    std::thread::Builder::new()
        .name(format!("df-prefetch-{clip_id}"))
        .spawn(move || {
            let _guard = demforge::sched::restrict_worker_live();
            let res = run_clip_prefetch(
                clip_id,
                demo_path,
                start_tick,
                pov_only,
                tf_dir,
                map_override,
                resident_base_tex_count,
                cl_interp_secs,
                fov_deg,
                vm_fov_deg,
                particle_bank,
                existing_timeline,
                existing_pack,
                existing_map,
            );
            let _ = tx.send(res);
        })
        .expect("spawn clip prefetch worker");
    ActivePrefetchJob {
        clip_id,
        demo_path: job_path,
        start_tick,
        pov_only,
        rx,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_clip_prefetch(
    clip_id: u64,
    demo_path: PathBuf,
    start_tick: i32,
    pov_only: bool,
    tf_dir: Option<PathBuf>,
    map_override: Option<PathBuf>,
    resident_base_tex_count: usize,
    cl_interp_secs: f32,
    fov_deg: f32,
    vm_fov_deg: f32,
    particle_bank: Arc<ParticleBank>,
    existing_timeline: Option<Arc<DemoTimeline>>,
    existing_pack: Option<(u64, Arc<ClassModelPack>)>,
    existing_map: Option<(String, Arc<BspTree>, BspEnvironment, Option<Arc<ZipPak>>, LoadedMapStats)>,
) -> Result<PreparedClipState, String> {
    let demo_fp = demforge::cache::file_fingerprint(&demo_path);
    let peeked_map = existing_timeline
        .as_ref()
        .map(|tl| tl.header.map_name.clone())
        .or_else(|| peek_header_file(&demo_path).ok().map(|h| h.map_name));
    let resolved_bsp_path = peeked_map.as_deref().and_then(|m| {
        map_override
            .clone()
            .or_else(|| tf_dir.as_deref().and_then(|tf| locate_map_bsp(tf, m)))
            .filter(|p| p.exists())
    });
    let demo_cache_fp =
        compute_demo_model_cache_fp(&demo_path, resolved_bsp_path.as_deref(), tf_dir.as_deref())
            .unwrap_or(0);

    // 1. Reuse already-resident map (or load full BspWorld + merged lightmap from zero-copy cache)
    let reuse_map = existing_map
        .as_ref()
        .is_some_and(|(m, _, _, _, _)| peeked_map.as_deref() == Some(m.as_str()));
    let reuse_pack = existing_pack
        .as_ref()
        .is_some_and(|(fp, p)| *fp == demo_cache_fp && *fp != 0 && p.has_models());

    let (pak_tx, pak_rx) = mpsc::channel::<Option<Arc<ZipPak>>>();
    let (batch_tx, batch_rx) = mpsc::channel::<ModelStreamBatch>();

    if reuse_map {
        let (_, tree, _, pak, _) = existing_map.as_ref().unwrap();
        let _ = pak_tx.send(pak.clone());
        if !reuse_pack {
            let seeds = tree.collect_seed_model_requests();
            if !seeds.is_empty() {
                let _ = batch_tx.send(ModelStreamBatch {
                    seed_props: seeds,
                    ..ModelStreamBatch::default()
                });
            }
        }
    } else if resolved_bsp_path.is_none() || tf_dir.is_none() {
        let _ = pak_tx.send(None);
    }

    let mut pending_world: Option<Arc<BspWorld>> = None;
    let mut loaded_map_pak: Option<Arc<ZipPak>> = None;
    let mut loaded_map_stats: Option<LoadedMapStats> = None;
    let mut bsp_tree_env: Option<(Arc<BspTree>, BspEnvironment)> = None;
    let mut timeline_res: Result<Arc<DemoTimeline>, String> =
        Err("Prefetch timeline missing".into());
    let mut model_pack: Arc<ClassModelPack> = existing_pack
        .as_ref()
        .filter(|_| reuse_pack)
        .map(|(_, p)| Arc::clone(p))
        .unwrap_or_else(|| Arc::new(ClassModelPack::empty()));

    std::thread::scope(|s| {
        let h_bsp = if !reuse_map {
            if let (Some(bp), Some(tf), Some(map_c)) = (
                resolved_bsp_path.as_deref(),
                tf_dir.as_deref(),
                peeked_map.clone(),
            ) {
                let bsp_batch_tx = batch_tx.clone();
                Some(s.spawn(move || {
                    let _g = demforge::sched::restrict_worker_live();
                    let pak_tx_opt = Mutex::new(Some(pak_tx));
                    let mut world_slot: Option<Arc<BspWorld>> = None;
                    let mut lm_slot: Option<ReadyLightmap> = None;
                    let pak_res = load_bsp_streaming_ex(
                        bp,
                        tf,
                        None,
                        |pak| {
                            if let Some(tx) = pak_tx_opt.lock().unwrap().take() {
                                let _ = tx.send(pak);
                            }
                        },
                        Some(move |reqs: Vec<(String, i32)>| {
                            if !reqs.is_empty() {
                                let _ = bsp_batch_tx.send(ModelStreamBatch {
                                    seed_props: reqs,
                                    ..ModelStreamBatch::default()
                                });
                            }
                        }),
                        None::<fn(Vec<Arc<DecodedVtf>>)>,
                        |w| {
                            world_slot = Some(w);
                        },
                        |lm| {
                            lm_slot = Some(lm);
                        },
                    );
                    if let Some(tx) = pak_tx_opt.lock().unwrap().take() {
                        let _ = tx.send(None);
                    }
                    let pak = pak_res.ok().flatten();
                    if let Some(w_arc) = world_slot {
                        let w_final = if let Some(lm) = lm_slot {
                            match Arc::try_unwrap(w_arc) {
                                Ok(mut w) => {
                                    w.lightmap_width = lm.width;
                                    w.lightmap_height = lm.height;
                                    w.lightmap_b10g11r11 = Arc::try_unwrap(lm.pixels)
                                        .unwrap_or_else(|a| (*a).clone())
                                        .into();
                                    Arc::new(w)
                                }
                                Err(a) => a,
                            }
                        } else {
                            w_arc
                        };
                        let stats = LoadedMapStats {
                            map_name: map_c,
                            has_bsp: true,
                            triangles: w_final.indices.len() / 3,
                            textures: w_final.textures.len().max(w_final.streamed_texture_count),
                            static_props: w_final.static_props,
                            missing_textures: w_final.missing_textures.len(),
                        };
                        Some((w_final, pak, stats))
                    } else {
                        None
                    }
                }))
            } else {
                drop(pak_tx);
                None
            }
        } else {
            drop(pak_tx);
            None
        };

        let h_mods = if !reuse_pack {
            tf_dir.as_deref().map(|tf| {
                s.spawn(move || {
                    let (pack, _) = ClassModelPack::load_streaming_arc_cached(
                        tf,
                        pak_rx,
                        batch_rx,
                        (demo_cache_fp != 0).then_some(demo_cache_fp),
                        resident_base_tex_count,
                        None::<fn(Vec<Arc<DecodedVtf>>, bool)>,
                    );
                    pack
                })
            })
        } else {
            drop(pak_rx);
            drop(batch_rx);
            None
        };

        if let Some(tl) = existing_timeline {
            if !reuse_pack && batch_tx.send(ModelStreamBatch::default()).is_ok() {
                let mut vm_seqs = Vec::new();
                for (arm_mi, seqs) in &tl.used_models.vm_seqs_by_arm_mi {
                    for &sq in seqs {
                        vm_seqs.push((*arm_mi, sq));
                    }
                }
                let batch = ModelStreamBatch {
                    model_precache: Some(tl.model_precache.clone()),
                    dynamic_models: if tl.dynamic_models.is_empty() {
                        None
                    } else {
                        Some(tl.dynamic_models.clone())
                    },
                    weapons: tl.used_models.weapons.clone(),
                    wearables: tl.used_models.wearables.clone(),
                    projs: tl.used_models.projs.clone(),
                    props: tl.used_models.props.clone(),
                    seed_props: Vec::new(),
                    vm_seqs,
                    weapon_cosmetics: tl.used_models.weapon_cosmetics.clone(),
                    pov_classes: tl.used_models.pov_classes,
                };
                if !batch.is_empty() {
                    let _ = batch_tx.send(batch);
                }
            }
            drop(batch_tx);
            timeline_res = Ok(tl);
        } else {
            let dp_ref = demo_path.as_path();
            timeline_res = DemoTimeline::load_with_model_stream_arc(
                dp_ref,
                pov_only,
                None,
                move |batch| batch_tx.send(batch).is_ok(),
                || {},
            )
            .map_err(|e| e.to_string());
        }

        if let Some(h) = h_mods {
            if let Ok(p) = h.join() {
                model_pack = p;
            }
        }
        if let Some(h) = h_bsp {
            if let Ok(Some((w, pak, stats))) = h.join() {
                bsp_tree_env = Some((Arc::clone(&w.bsp_tree), w.env));
                loaded_map_pak = pak;
                loaded_map_stats = Some(stats);
                pending_world = Some(w);
            }
        }
    });

    let timeline = timeline_res?;
    let map_name = timeline.header.map_name.clone();
    let (has_bsp, map_pak, map_stats) = if reuse_map {
        let (_, tree, env, pak, stats) = existing_map.unwrap();
        bsp_tree_env = Some((tree, env));
        (stats.has_bsp, pak, stats)
    } else if let Some(stats) = loaded_map_stats {
        (true, loaded_map_pak, stats)
    } else {
        (
            false,
            None,
            LoadedMapStats {
                map_name: map_name.clone(),
                has_bsp: false,
                triangles: 0,
                textures: 0,
                static_props: 0,
                missing_textures: 0,
            },
        )
    };

    // 2. Pre-warm exact Frame-1 state at `start_tick` on this background thread!
    //    (BSP seed tables + in-range XPBD ragdolls + world decals + PCF particle systems)
    let clamped_start = start_tick.clamp(timeline.min_tick(), timeline.max_tick());
    let (
        seed_submodel_suppress_tick,
        seed_prop_suppress_tick,
        ragdoll_cache,
        decal_cache,
        particle_mgr,
    ) = if let Some((ref tree, env)) = bsp_tree_env {
        prewarm_clip_frame1(
            &timeline,
            &model_pack,
            tree,
            env,
            &particle_bank,
            clamped_start,
            cl_interp_secs,
            fov_deg,
            vm_fov_deg,
        )
    } else {
        (
            Vec::new(),
            Vec::new(),
            FxHashMap::default(),
            WorldDecalCache::default(),
            None,
        )
    };

    Ok(PreparedClipState {
        clip_id,
        demo_path,
        demo_fp,
        pov_only,
        start_tick,
        map_name,
        demo_cache_fp,
        timeline,
        model_pack,
        pending_world,
        has_bsp,
        map_pak,
        map_stats,
        seed_submodel_suppress_tick,
        seed_prop_suppress_tick,
        ragdoll_cache,
        decal_cache,
        particle_mgr,
    })
}

/// Precompute BSP seed suppression tables + exact Frame-1 ragdolls, scorch/blood decals, and PCF
/// particle systems at `start_tick` off the main thread so cuts hit 0.0 ms Frame-1 warmup!
#[allow(clippy::too_many_arguments)]
fn prewarm_clip_frame1(
    tl: &DemoTimeline,
    model_pack: &ClassModelPack,
    bsp_tree: &BspTree,
    bsp_env: BspEnvironment,
    particle_bank: &ParticleBank,
    start_tick: i32,
    cl_interp_secs: f32,
    fov_deg: f32,
    vm_fov_deg: f32,
) -> (
    Vec<i32>,
    Vec<i32>,
    FxHashMap<usize, CachedBakedRagdoll>,
    WorldDecalCache,
    Option<ParticleWorldManager>,
) {
    let (seed_sub, seed_prop) = compute_bsp_seed_tables(tl, bsp_tree);

    let tick_f = start_tick as f64;
    let tick_interval = tl.tick_interval.max(0.005);
    let mut sampled = SampledFrame::default();
    tl.sample_into_with_interp(tick_f, cl_interp_secs, &mut sampled);

    let cam_mode = if tl.is_stv {
        CameraMode::Free
    } else {
        CameraMode::Pov
    };
    let free_pos = if sampled.pov_origin != [0.0; 3] {
        sampled.pov_origin
    } else {
        [0.0, 0.0, 128.0]
    };
    let (cam_pos, cam_pitch, cam_yaw, active_fov, _) = resolve_active_camera(
        cam_mode,
        &sampled,
        1,
        CameraPoseInput {
            free_pos,
            free_pitch: sampled.pov_angles[0],
            free_yaw: sampled.pov_angles[1],
        },
        fov_deg,
    );
    let cam_fwd = source_angles_forward(cam_pitch, cam_yaw);
    let mut cam_right = cross3(cam_fwd, [0.0, 0.0, 1.0]);
    let rlen = len3(cam_right);
    if rlen < 1e-5 {
        cam_right = [0.0, -1.0, 0.0];
    } else {
        cam_right = [cam_right[0] / rlen, cam_right[1] / rlen, cam_right[2] / rlen];
    }
    let cam_up = cross3(cam_right, cam_fwd);

    // 1. Pre-bake up to 28 in-range XPBD ragdolls active at `start_tick`
    let mut ragdoll_cache: FxHashMap<usize, CachedBakedRagdoll> = FxHashMap::default();
    if model_pack.has_models() && !tl.ragdolls.is_empty() {
        let cur_tick_i = start_tick;
        let max_age_ticks = (15.0 / tick_interval).ceil() as i32;
        let end_idx = tl.ragdolls.partition_point(|r| r.tick <= cur_tick_i);
        let start_idx = tl.ragdolls[..end_idx]
            .partition_point(|r| r.tick < cur_tick_i.saturating_sub(max_age_ticks));
        let mut baked_count = 0usize;
        for (rel_rev_i, rg) in tl.ragdolls[start_idx..end_idx].iter().rev().enumerate() {
            if baked_count >= 28 {
                break;
            }
            let cid = rg.class_id as usize;
            if cid >= 10
                || model_pack.class_anims[cid].is_none()
                || model_pack.class_ragdolls[cid].is_none()
            {
                continue;
            }
            let age_s = ((tick_f - rg.tick as f64) * tick_interval as f64) as f32;
            if age_s < -0.02
                || age_s > 15.0
                || (rg.is_gib() && age_s > 8.0)
                || (rg.is_plasma_dissolve() && age_s > 2.0)
            {
                continue;
            }
            let v_sq = rg.vel[0] * rg.vel[0] + rg.vel[1] * rg.vel[1] + rg.vel[2] * rg.vel[2];
            let f_sq =
                rg.force[0] * rg.force[0] + rg.force[1] * rg.force[1] + rg.force[2] * rg.force[2];
            let est_speed = (v_sq.sqrt() + f_sq.sqrt() * 0.035).min(1600.0);
            let max_travel = (est_speed * age_s.min(3.0) + 280.0).min(1400.0);
            let cull_r = 2400.0 + max_travel;
            let dx = rg.origin[0] - cam_pos[0];
            let dy = rg.origin[1] - cam_pos[1];
            let dz = rg.origin[2] - cam_pos[2];
            if dx * dx + dy * dy + dz * dz > cull_r * cull_r {
                continue;
            }
            let global_rg_idx = end_idx - 1 - rel_rev_i;
            let anim = model_pack.class_anims[cid].as_ref().unwrap();
            let rig = model_pack.class_ragdolls[cid].as_ref().unwrap();
            let entry = bake_ragdoll_from_timeline(
                tl,
                rg,
                cid,
                tick_interval,
                anim,
                rig,
                model_pack,
                bsp_tree,
                1,
            );
            ragdoll_cache.insert(global_rg_idx, entry);
            baked_count += 1;
        }
    }

    // 2. Pre-resolve visible world scorch & blood decals (inline on prefetch thread -> 0 extra threads)
    let mut decal_cache = WorldDecalCache::default();
    let mut inline_pool = FrameWorkerPool::new_inline();
    let mut fx_scratch = Vec::new();
    emit_world_decals(
        tl,
        tick_f,
        cam_pos,
        cam_fwd,
        bsp_tree,
        &bsp_env,
        particle_bank.decal_tex_ids,
        &mut decal_cache,
        &mut inline_pool,
        &mut fx_scratch,
    );

    // 3. Pre-warm PCF particle manager at `start_tick`
    let mut particle_mgr = None;
    if !particle_bank.systems.is_empty() {
        let time_secs = (start_tick as f32) * tl.tick_interval.max(0.001);
        let empty_muzzle: [Option<ControlPoint0>; 128] = [None; 128];
        let empty_burn_yaws = [0.0f32; 128];
        let mut trail_pts = Vec::new();
        let mut vm_fx_scratch = Vec::new();
        let mut dlights = Vec::new();
        let mut pmgr = ParticleWorldManager::new();
        fx_scratch.clear();
        emit_combat_fx(
            tl,
            &sampled,
            tick_f,
            time_secs,
            cam_mode,
            1,
            cam_pos,
            cam_fwd,
            cam_right,
            cam_up,
            cam_pitch,
            cam_yaw,
            active_fov,
            source_fov_43_to_fov_y(vm_fov_deg),
            16.0 / 9.0,
            bsp_tree,
            &empty_muzzle,
            &[],
            0u128,
            &empty_burn_yaws,
            particle_bank,
            &mut pmgr,
            &mut trail_pts,
            &mut fx_scratch,
            &mut vm_fx_scratch,
            &mut dlights,
        );
        particle_mgr = Some(pmgr);
    }

    (seed_sub, seed_prop, ragdoll_cache, decal_cache, particle_mgr)
}

/// Pure BSP `LUMP_ENTITIES` seed suppression table builder shared by both live loads and
/// background Sequence clip pre-warming.
fn compute_bsp_seed_tables(tl: &DemoTimeline, bsp_tree: &BspTree) -> (Vec<i32>, Vec<i32>) {
    let mut seed_submodel_suppress_tick = vec![i32::MAX; bsp_tree.seed_submodels.len()];
    let mut seed_prop_suppress_tick = vec![i32::MAX; bsp_tree.seed_props.len()];

    // 1. Match `*N` dynamic brush submodel seeds by exact submodel index
    for seed_obs in tl.observed_prop_seeds.iter() {
        let mi = seed_obs.model_index;
        let first_tick = seed_obs.first_tick;
        let Some(mpath) = resolve_model_path(&tl.model_precache, &tl.dynamic_models, mi) else {
            continue;
        };
        if let Some(sub_str) = mpath.strip_prefix('*') {
            if let Ok(model_idx) = sub_str.parse::<usize>() {
                for (si, seed) in bsp_tree.seed_submodels.iter().enumerate() {
                    if seed.model_idx == model_idx {
                        let cur = &mut seed_submodel_suppress_tick[si];
                        if first_tick < *cur {
                            *cur = first_tick;
                        }
                    }
                }
            }
        }
    }

    // 2. 1-to-1 greedy nearest-distance match for `.mdl` BSP seed props
    let mut candidates: Vec<(f32, usize, usize, i32)> = Vec::new();
    for (obs_idx, seed_obs) in tl.observed_prop_seeds.iter().enumerate() {
        let mi = seed_obs.model_index;
        let first_tick = seed_obs.first_tick;
        let obs_orig = seed_obs.origin;
        let Some(mpath) = resolve_model_path(&tl.model_precache, &tl.dynamic_models, mi) else {
            continue;
        };
        if mpath.starts_with('*') {
            continue;
        }
        let lower = mpath.trim().replace('\\', "/").to_ascii_lowercase();
        for (si, seed) in bsp_tree.seed_props.iter().enumerate() {
            let model_match = seed.model == lower
                || seed
                    .cp_models
                    .as_ref()
                    .is_some_and(|cms| cms.iter().any(|m| m == &lower));
            if !model_match {
                continue;
            }
            let max_r = match seed.kind {
                BspSeedKind::DoorParentedProp => 220.0f32,
                _ => 18.0f32,
            };
            let dx = obs_orig[0] - seed.origin[0];
            let dy = obs_orig[1] - seed.origin[1];
            let dz = obs_orig[2] - seed.origin[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= max_r * max_r {
                candidates.push((d2, obs_idx, si, first_tick));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.3.cmp(&b.3)));
    let mut obs_used = vec![false; tl.observed_prop_seeds.len()];
    for (_, obs_idx, si, first_tick) in candidates {
        if !obs_used[obs_idx] && seed_prop_suppress_tick[si] == i32::MAX {
            obs_used[obs_idx] = true;
            seed_prop_suppress_tick[si] = first_tick;
        }
    }

    (seed_submodel_suppress_tick, seed_prop_suppress_tick)
}

struct ViewerApp {
    map_override: Option<PathBuf>,
    loaded_map_name: String,
    loaded_map_pak: Option<Arc<ZipPak>>,
    timeline: Option<Arc<DemoTimeline>>,
    model_pack: Arc<ClassModelPack>,
    particle_bank: Arc<ParticleBank>,
    particle_mgr: ParticleWorldManager,
    vm_particle_mgr: ParticleWorldManager,

    // In-Studio LRU caches for <1 ms demo switching in Media Pool / Sequence EDL
    current_demo_fp: Option<u64>,
    current_demo_pov: bool,
    timeline_lru: Vec<(PathBuf, u64, bool, Arc<DemoTimeline>)>,
    models_lru: Vec<(PathBuf, u64, Arc<ClassModelPack>)>,
    /// Per-map PAK + Inspector stats cached across `MapGpuSlot` swaps so 0.0 ms map cuts
    /// also restore embedded BSP audio & VGUI HUD assets cleanly.
    map_meta_cache: HashMap<String, (Option<Arc<ZipPak>>, LoadedMapStats)>,
    /// Pre-loaded & Frame-1 pre-warmed Sequence clips ready for 0.0 ms multi-demo cuts.
    prepared_clips: HashMap<u64, PreparedClipState>,
    /// Single background Sequence prefetcher worker (never contends with active playback).
    active_prefetch: Option<ActivePrefetchJob>,
    /// Failed clip `(demo_path, start_tick)` guard so corrupt/missing demos never spin-retry.
    failed_prefetch_clips: HashMap<u64, (PathBuf, i32)>,

    // Startup streaming / preload channels (all launched at t = 0 before EventLoop!)
    startup_t0: Instant,
    startup_demo_path: Option<PathBuf>,
    sync_preload: bool,
    startup_stream_rx: Option<Receiver<StreamLoadMsg>>,
    hud_rx: Option<Receiver<PreloadedHudAssets>>,
    vgui_rx: Option<Receiver<LoadedVguiHud>>,
    vgui_hud: Option<Tf2VguiHud>,
    particle_rx: Option<Receiver<Arc<ParticleBank>>>,
    browser_scan_rx: Option<Receiver<FolderScan>>,

    // IMPORTANT: `renderer` MUST be declared before `window` so Vulkan destroys
    // its swapchain & VkSurfaceKHR BEFORE winit destroys the underlying wl_surface!
    renderer: Option<VkRenderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    window: Option<Arc<Window>>,
    vsync: bool,
    bench_frames: Option<u64>,
    screenshot: Option<PathBuf>,
    start_tick_override: Option<f64>,
    cl_interp_secs: f32,
    win_width: Option<u32>,
    win_height: Option<u32>,

    gui: GuiState,
    audio: AudioEngine,

    // Background worker channels
    active_stream: Option<ActiveStreamLoad>,
    scan_rx: Option<Receiver<BatchScanResult>>,
    models_rx: Option<Receiver<Arc<ClassModelPack>>>,

    // Playback & timeline state
    cur_tick: f64,
    playing: bool,
    speed_idx: usize,
    highlight_cursor: isize,
    sampled: SampledFrame,

    // Camera & input state
    cam_mode: CameraMode,
    free_pos: [f32; 3],
    free_pitch: f32,
    free_yaw: f32,
    follow_entity: u8,
    mouse_look_rmb: bool,
    mouse_look_locked: bool,
    cursor_pos_points: Option<egui::Pos2>,
    last_viewport_rect: Option<egui::Rect>,
    keys: HashSet<KeyCode>,

    // Reusable per-frame geometry buffers
    submodel_draws: Vec<SubmodelDraw>,
    model_draws: Vec<ModelDraw>,
    viewmodel_draws: Vec<ModelDraw>,
    portrait_draws: Vec<ModelDraw>,
    glow_draws: Vec<GlowDraw>,
    portrait_anim_state: PlayerAnimState,
    player_shadow_casters: Vec<PlayerShadowCaster>,
    bone_mats: Vec<[[f32; 4]; 3]>,
    player_globals: Vec<[[f32; 4]; 3]>,
    vm_globals: Vec<[[f32; 4]; 3]>,
    player_anim_states: [PlayerAnimState; 128],
    pov_barrel_vel: f32,
    pov_barrel_angle: f32,
    pov_barrel_last_tick_f: f64,
    pov_barrel_eid: u8,
    player_muzzle_cp0: [Option<ControlPoint0>; 128],
    player_burn_hitboxes: Vec<ModelHitboxSet>,
    player_burn_mask: u128,
    player_burn_yaws: [f32; 128],
    fx_verts: Vec<FxVertex>,
    vm_fx_verts: Vec<FxVertex>,
    dlights: Vec<DynamicLight>,
    trail_pts: Vec<[f32; 3]>,
    instances: Vec<EntityInstance>,
    hud_verts: Vec<HudVertex>,

    // Frame timing & telemetry
    last_frame: Instant,
    fps_window_start: Instant,
    fps_frames: u32,
    bench_start: Option<Instant>,
    bench_count: u64,
    bench_frame_ms: Vec<f64>,
    bench_total_ms: Vec<f64>,
    bench_last_end: Option<Instant>,
    bench_prof: BenchFrameProf,

    // Per-entity position-keyed lighting + cubemap cache (invalidated via generation bump on map change)
    light_cache_gen: u32,
    player_light_cache: [EntityLightCache; 128],
    player_pre_jobs: Vec<PlayerPreEvalJob>,
    frame_pool: FrameWorkerPool,
    vm_light_cache: EntityLightCache,
    proj_light_cache: Vec<EntityLightCache>,
    prop_light_cache: Vec<EntityLightCache>,
    // Precomputed BSP LUMP_ENTITIES seed suppression ticks & cached lighting (rebuilt on demo/map load)
    seed_submodel_suppress_tick: Vec<i32>,
    seed_prop_suppress_tick: Vec<i32>,
    seed_prop_light_cache: Vec<EntityLightCache>,
    // Cached POV player's live BSP PVS bitset for suppressing phantom disabled seeds inside PVS
    pov_pvs_cluster: i32,
    pov_pvs_bits: Vec<u64>,
    // Cached static world decal raycasts/lighting/quads & baked XPBD ragdoll trajectories
    decal_cache: WorldDecalCache,
    ragdoll_cache: FxHashMap<usize, CachedBakedRagdoll>,
    ragdoll_cache_gen: u64,
    seed_prop_anim_frame_cache: Vec<(usize, u32)>,
    dyn_prop_anim_frame_cache: Vec<((usize, u16, i32, u32, u32, bool, [u32; 4]), u32)>,
    path_lower_scratch: String,

    // Sub-tick cached egui tessellation (rebuilt immediately on any input, tick change, active
    // floating 3D damage numbers, state change, or at >=125 Hz for smooth timeline playhead!)
    cached_egui_prims: Vec<egui::ClippedPrimitive>,
    cached_egui_screen: [f32; 2],
    cached_egui_ppp: f32,
    egui_gen: u64,
    egui_dirty: bool,
    egui_last_tick: i32,
    egui_last_run: Instant,
}

#[derive(Clone, Copy)]
struct EntityLightCache {
    epoch: u32,
    pos: [f32; 3],
    amb_top: [f32; 3],
    amb_bot: [f32; 3],
    sun_vis: f32,
    cubemap_id: u32,
}

#[derive(Default)]
struct PlayerPreEvalJob {
    eid: usize,
    cid: usize,
    needs_light: bool,
    light_pos: [f32; 3],
    lit: EntityLightCache,
    needs_pose: bool,
    aim_yaw: f32,
    aim_pitch: f32,
    anim_state: PlayerAnimState,
    gpu_mats: Vec<[[f32; 4]; 3]>,
    globals: Vec<[[f32; 4]; 3]>,
    weapon_r: Option<[[f32; 4]; 3]>,
    weapon_l: Option<[[f32; 4]; 3]>,
}

struct SyncMutPtr<T>(*mut T);
// SAFETY: Callers guarantee each thread accesses strictly disjoint indices via `AtomicUsize::fetch_add`.
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline]
    unsafe fn get_mut(&self, idx: usize) -> &mut T {
        unsafe { &mut *self.0.add(idx) }
    }
}

struct FramePoolTask {
    ctx: *const (),
    func: fn(*const ()),
}
// SAFETY: `FrameWorkerPool::scope_run` enforces `F: Sync` and blocks until all helpers finish.
unsafe impl Send for FramePoolTask {}

struct FramePoolState {
    generation: u64,
    shutdown: bool,
    num_active_target: usize,
    task: Option<FramePoolTask>,
}

struct FramePoolShared {
    lock: Mutex<FramePoolState>,
    cv: Condvar,
    active_workers: AtomicUsize,
}

/// Lightweight persistent per-frame worker pool (lazy-spawned, spin-then-park for ~2 us wakeups
/// during active rendering and 0% CPU when paused/idle).
struct FrameWorkerPool {
    shared: Arc<FramePoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
    started: bool,
}

impl FrameWorkerPool {
    fn new() -> Self {
        Self {
            shared: Arc::new(FramePoolShared {
                lock: Mutex::new(FramePoolState {
                    generation: 0,
                    shutdown: false,
                    num_active_target: 0,
                    task: None,
                }),
                cv: Condvar::new(),
                active_workers: AtomicUsize::new(0),
            }),
            handles: Vec::new(),
            started: false,
        }
    }

    /// Single-threaded inline pool that never spawns helper threads (for background pre-warming).
    fn new_inline() -> Self {
        Self {
            shared: Arc::new(FramePoolShared {
                lock: Mutex::new(FramePoolState {
                    generation: 0,
                    shutdown: false,
                    num_active_target: 0,
                    task: None,
                }),
                cv: Condvar::new(),
                active_workers: AtomicUsize::new(0),
            }),
            handles: Vec::new(),
            started: true,
        }
    }

    fn ensure_started(&mut self) {
        if self.started {
            return;
        }
        self.started = true;
        // Spawn up to 7 persistent helpers: steady-state per-frame passes (`player_pre_jobs`)
        // pass `max_helpers <= 3` to preserve APU GPU boost headroom, while cold Frame-1/seek
        // bursts (parallel ragdoll XPBD baking & world decal raycasts) fan out across up to 8 cores!
        let n_helpers = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(1))
            .unwrap_or(0)
            .clamp(0, 7);
        self.handles.reserve(n_helpers);
        for wi in 0..n_helpers {
            let shared = Arc::clone(&self.shared);
            let h = std::thread::Builder::new()
                .name(format!("df-frame-{wi}"))
                .spawn(move || {
                    let mut my_gen = 0u64;
                    loop {
                        let task_opt = {
                            let mut st = shared.lock.lock().unwrap();
                            while st.generation == my_gen && !st.shutdown {
                                st = shared.cv.wait(st).unwrap();
                            }
                            if st.shutdown {
                                break;
                            }
                            my_gen = st.generation;
                            if wi < st.num_active_target {
                                st.task.as_ref().map(|t| (t.ctx, t.func))
                            } else {
                                None
                            }
                        };
                        if let Some((ctx, func)) = task_opt {
                            func(ctx);
                            shared.active_workers.fetch_sub(1, Ordering::Release);
                        }
                    }
                })
                .expect("spawn frame worker");
            self.handles.push(h);
        }
    }

    fn scope_run<F: Fn() + Sync>(&mut self, max_helpers: usize, f: F) {
        self.ensure_started();
        let n_helpers = max_helpers.min(self.handles.len());
        if n_helpers == 0 {
            f();
            return;
        }
        fn trampoline<F: Fn() + Sync>(ctx: *const ()) {
            // SAFETY: `ctx` points to `f` on `scope_run`'s stack, valid until `active_workers == 0`.
            let f = unsafe { &*(ctx as *const F) };
            f();
        }
        self.shared.active_workers.store(n_helpers, Ordering::Relaxed);
        {
            let mut st = self.shared.lock.lock().unwrap();
            st.task = Some(FramePoolTask {
                ctx: (&f as *const F) as *const (),
                func: trampoline::<F>,
            });
            st.num_active_target = n_helpers;
            st.generation = st.generation.wrapping_add(1);
            self.shared.cv.notify_all();
        }
        f();
        while self.shared.active_workers.load(Ordering::Acquire) > 0 {
            std::hint::spin_loop();
        }
        {
            let mut st = self.shared.lock.lock().unwrap();
            st.task = None;
            st.num_active_target = 0;
        }
    }
}

impl Drop for FrameWorkerPool {
    fn drop(&mut self) {
        if !self.started {
            return;
        }
        {
            let mut st = self.shared.lock.lock().unwrap();
            st.shutdown = true;
            st.generation = st.generation.wrapping_add(1);
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Default for EntityLightCache {
    fn default() -> Self {
        Self {
            epoch: 0,
            pos: [f32::NAN; 3],
            amb_top: [0.0; 3],
            amb_bot: [0.0; 3],
            sun_vis: 0.0,
            cubemap_id: 0,
        }
    }
}

#[inline]
fn sample_cached_lighting(
    slot: &mut EntityLightCache,
    epoch: u32,
    pos: [f32; 3],
    max_move_sq: f32,
    bsp_tree: &BspTree,
    bsp_env: &BspEnvironment,
) -> ([f32; 3], [f32; 3], f32, u32) {
    if slot.epoch == epoch {
        let dx = pos[0] - slot.pos[0];
        let dy = pos[1] - slot.pos[1];
        let dz = pos[2] - slot.pos[2];
        if dx * dx + dy * dy + dz * dz <= max_move_sq {
            return (slot.amb_top, slot.amb_bot, slot.sun_vis, slot.cubemap_id);
        }
    }
    let (amb_top, amb_bot, sun_vis, key_dir, key_luma) =
        bsp_tree.sample_entity_lighting_with_key(pos, bsp_env);
    let cubemap_id = pack_cubemap_and_key_light(bsp_tree.nearest_cubemap(pos), key_dir, key_luma);
    *slot = EntityLightCache {
        epoch,
        pos,
        amb_top,
        amb_bot,
        sun_vis,
        cubemap_id,
    };
    (amb_top, amb_bot, sun_vis, cubemap_id)
}

#[derive(Clone)]
struct CachedBakedRagdoll {
    baked: Option<BakedRagdoll>,
    gibs: Option<BakedGibCluster>,
    wearables: Vec<WearableSnapshot>,
    body: u32,
    hidden_bg_mask: u32,
    light_cache: EntityLightCache,
    gib_light_caches: Vec<EntityLightCache>,
    /// Cached `(root_world, local_globals, gpu_skin_mats)` once `baked.is_settled(age_s)` so
    /// resting corpses render in O(1) memcpy for the remaining ~12 s of their lifetime!
    settled_pose: Option<([f32; 3], Vec<[[f32; 4]; 3]>, Vec<[[f32; 4]; 3]>)>,
    last_used_gen: u64,
}

/// Reconstruct the victim's death-frame skeleton, velocity, bodygroups, & cosmetics from `DemoTimeline`,
/// then deterministically bake their articulated XPBD ragdoll trajectory against the map `BspTree`.
#[allow(clippy::too_many_arguments)]
fn bake_ragdoll_from_timeline(
    tl: &DemoTimeline,
    rg: &RagdollEvent,
    cid: usize,
    tick_interval: f32,
    anim: &demforge::anim::ClassAnimSet,
    rig: &demforge::ragdoll::RagdollRig,
    model_pack: &ClassModelPack,
    bsp_tree: &BspTree,
    cache_gen: u64,
) -> CachedBakedRagdoll {
    let dt_tick = tick_interval.max(0.005);

    // 1. Locate the dying player's last alive snapshots at/just before `rg.tick`
    let mut curr_snap: Option<(i32, demforge::timeline::PlayerSnapshot)> = None;
    let mut prev_snap: Option<(i32, demforge::timeline::PlayerSnapshot)> = None;
    let eid = rg.player_id as usize;
    if eid > 0 && eid < 128 {
        let ti = tl.player_track_by_eid[eid];
        if ti != u16::MAX {
            let track = &tl.player_tracks[ti as usize];
            let hi = track.ticks.partition_point(|&t| t <= rg.tick);
            // Scan back up to 16 ticks for the latest alive snapshot (handles 1-2 tick death delay)
            let mut idx = hi;
            while idx > 0 {
                idx -= 1;
                let tk = track.ticks[idx];
                if rg.tick - tk > 16 {
                    break;
                }
                let s = track.samples[idx];
                if s.is_alive() {
                    curr_snap = Some((tk, s));
                    // Grab an earlier alive snapshot ~3 ticks (~45ms, matching Valve `boneDt = 0.05s`) back
                    let mut pidx = idx;
                    while pidx > 0 {
                        pidx -= 1;
                        let ptk = track.ticks[pidx];
                        let gap = tk - ptk;
                        if gap > 8 {
                            break;
                        }
                        if gap >= 2 && track.samples[pidx].is_alive() {
                            prev_snap = Some((ptk, track.samples[pidx]));
                            break;
                        }
                    }
                    break;
                }
            }
        }
    }

    // 2. Capture the dying player's equipped wearables & bodygroup hide mask at the death tick
    let mut wearables = Vec::new();
    let mut hidden_bg_mask = 0u32;
    if eid > 0 && eid < 128 && !tl.ticks.is_empty() {
        let sample_tk = curr_snap.map(|(tk, _)| tk).unwrap_or(rg.tick);
        let t_idx = tl
            .ticks
            .partition_point(|t| t.tick <= sample_tk)
            .saturating_sub(1);
        let tt = &tl.ticks[t_idx];
        let ws = tt.wearable_start as usize;
        let we = (ws + tt.wearable_len as usize).min(tl.wearables_flat.len());
        for &wr in &tl.wearables_flat[ws..we] {
            if wr.owner_entity as usize == eid {
                hidden_bg_mask |= model_pack
                    .item_schema
                    .hidden_player_bodygroups(wr.item_def_index, wr.item_style);
                wearables.push(wr);
            }
        }
    }

    let eval_snap_world = |tk: i32,
                           snap: demforge::timeline::PlayerSnapshot,
                           anchor_origin: [f32; 3],
                           st: &mut PlayerAnimState,
                           out_world: &mut Vec<[[f32; 4]; 3]>| {
        let stance = if snap.is_carrying_object() {
            WeaponStance::BuildingDeployed
        } else {
            model_pack
                .precache_weapons
                .get(&snap.weapon_model_index)
                .map(|wm| wm.stance_by_class[cid])
                .unwrap_or(WeaponStance::Primary)
        };
        let air_mode = if !snap.is_airborne() {
            AirMode::Ground
        } else if snap.is_airwalk() {
            AirMode::Airwalk
        } else if snap.is_jumping() {
            if snap.is_air_dashing() && snap.is_ducking() {
                AirMode::DoubleJumpCrouch
            } else {
                AirMode::Jump
            }
        } else {
            AirMode::Ground
        };
        let is_deployed = (cid == 6 || cid == 2) && snap.is_aiming();
        st.update(
            tk as f64,
            dt_tick,
            anchor_origin,
            snap.vel,
            snap.yaw,
            cid as u8,
            stance,
            air_mode,
            snap.is_ducking(),
            is_deployed,
            anim.stance_cps(stance),
            PlayerGestureInput::default(),
        );
        let world_p_3x4 = transform_3x4(anchor_origin, [0.0, st.feet_yaw, 0.0], 1.0);
        let mut dummy_gpu = Vec::new();
        let mut local_globals = Vec::with_capacity(anim.mesh_bones.len());
        anim.evaluate_pose(
            st,
            st.aim_yaw(snap.yaw),
            snap.pitch,
            &mut dummy_gpu,
            &mut local_globals,
        );
        out_world.clear();
        out_world.reserve(local_globals.len());
        for &g in &local_globals {
            out_world.push(mul_mat3x4(world_p_3x4, g));
        }
    };

    let mut curr_bones_world = Vec::with_capacity(anim.mesh_bones.len());
    let mut prev_bones_world = Vec::new();
    let mut bone_dt = 0.05f32;
    let mut body = 0u32;
    let mut spawn_anchor = rg.origin;
    let mut spawn_yaw = rg.yaw;

    if let Some((ctk, cs)) = curr_snap {
        body = cs.body as u32;
        let dx = cs.origin[0] - rg.origin[0];
        let dy = cs.origin[1] - rg.origin[1];
        let dz = cs.origin[2] - rg.origin[2];
        // Use the live rendered origin when close to `m_vecRagdollOrigin` for zero-pop continuity
        let anchor = if dx * dx + dy * dy + dz * dz < 48.0 * 48.0 {
            cs.origin
        } else {
            rg.origin
        };
        spawn_anchor = anchor;
        let mut st = PlayerAnimState::default();
        if let Some((ptk, ps)) = prev_snap {
            let p_dx = ps.origin[0] - cs.origin[0];
            let p_dy = ps.origin[1] - cs.origin[1];
            let p_dz = ps.origin[2] - cs.origin[2];
            if p_dx * p_dx + p_dy * p_dy + p_dz * p_dz < 120.0 * 120.0 {
                let p_anchor = [
                    anchor[0] + p_dx,
                    anchor[1] + p_dy,
                    anchor[2] + p_dz,
                ];
                eval_snap_world(ptk, ps, p_anchor, &mut st, &mut prev_bones_world);
                bone_dt = ((ctk - ptk).max(1) as f32) * dt_tick;
            }
        }
        eval_snap_world(ctk, cs, anchor, &mut st, &mut curr_bones_world);
        spawn_yaw = st.feet_yaw;
    } else {
        // Fallback for out-of-PVS / dormant deaths: evaluate neutral standing/airwalk pose at `rg.origin`
        let on_ground = (rg.flags & 8) != 0;
        let mut st = PlayerAnimState::default();
        st.update(
            rg.tick as f64,
            dt_tick,
            rg.origin,
            rg.vel,
            rg.yaw,
            cid as u8,
            WeaponStance::Primary,
            if on_ground {
                AirMode::Ground
            } else {
                AirMode::Airwalk
            },
            false,
            false,
            anim.stance_cps(WeaponStance::Primary),
            PlayerGestureInput::default(),
        );
        let world_p_3x4 = transform_3x4(rg.origin, [0.0, rg.yaw, 0.0], 1.0);
        let mut dummy_gpu = Vec::new();
        let mut local_globals = Vec::with_capacity(anim.mesh_bones.len());
        anim.evaluate_pose(&st, 0.0, 0.0, &mut dummy_gpu, &mut local_globals);
        for &g in &local_globals {
            curr_bones_world.push(mul_mat3x4(world_p_3x4, g));
        }
    }

    let is_gold = (rg.flags & 2) != 0 || rg.damage_custom == 35;
    let is_ice = (rg.flags & 4) != 0;
    let on_ground = (rg.flags & 8) != 0;
    let fixed_constraints = is_gold || (is_ice && !on_ground);
    let freeze_after_s = if is_ice && on_ground && !fixed_constraints {
        0.25
    } else {
        0.0
    };

    // Match Valve `C_TFRagdoll::CreateTFRagdoll` (`c_tf_player.cpp:891`): kart kills amplify force
    let force = if rg.damage_custom == 75 {
        [
            rg.force[0] * 10.0,
            rg.force[1] * 10.0,
            rg.force[2] * 10.0,
        ]
    } else {
        rg.force
    };

    let init_vel = if rg.vel != [0.0; 3] {
        rg.vel
    } else {
        curr_snap.map(|(_, s)| s.vel).unwrap_or([0.0; 3])
    };

    let seed = ((rg.tick as u64) << 16) ^ ((rg.player_id as u64) << 8) ^ (cid as u64);
    let burst_center = [spawn_anchor[0], spawn_anchor[1], spawn_anchor[2] + 36.0];
    let class_gibs = &model_pack.class_gibs[cid];

    // Helper: append single-bone equipped hats/cosmetics as tumbling rigid gibs (Valve `DropWearable`)
    let push_dropped_wearables = |pieces: &mut Vec<GibSpawnPiece>| {
        for (wi, wr) in wearables.iter().enumerate() {
            if wr.model_index == 0 {
                continue;
            }
            let Some(wmesh) = model_pack.precache_wearables.get(&wr.model_index) else {
                continue;
            };
            // Drop rigid single-bone hats/helmets/glasses (matches TF2 `ITEM_DROP_TYPE_DROP`)
            if wmesh.bones.len() != 1 {
                continue;
            }
            let pmap = wmesh.bonemerge_map_for_class(cid, &anim.bone_name_to_idx);
            let p_bone_idx = pmap
                .first()
                .copied()
                .and_then(|i| if i >= 0 { Some(i as usize) } else { None })
                .or(anim.head_bone_idx);
            let Some(pb) = p_bone_idx.and_then(|i| curr_bones_world.get(i).copied()) else {
                continue;
            };
            let t_spawn = mul_mat3x4(pb, wmesh.bones[0].pose_to_bone);
            let com_w = xform_point_3x4(t_spawn, wmesh.local_com);
            let q_w = mat3x4_to_quat(t_spawn);
            let r = wmesh.local_radius;
            let mass = 1.2f32;
            let inert = (mass * r * r * 0.4).max(8.0);
            pieces.push(GibSpawnPiece {
                visual: GibPieceVisual::DroppedWearable {
                    wearable_idx: wi as u16,
                    local_com: wmesh.local_com,
                },
                spawn_pos_world: com_w,
                spawn_quat: q_w,
                capsule: LocalCapsule {
                    a_com: [0.0; 3],
                    b_com: [0.0; 3],
                    radius: r,
                },
                inv_mass: 1.0 / mass,
                inv_inertia_local: [1.0 / inert; 3],
                damping: 0.25,
                rotdamping: 0.9,
                fade_time: 15.0,
                is_head_decap: false,
            });
        }
    };

    if rg.is_gib() && !class_gibs.is_empty() {
        let base_xform = transform_3x4(spawn_anchor, [0.0, spawn_yaw, 0.0], 1.0);
        let base_q = mat3x4_to_quat(base_xform);
        let mut pieces = Vec::with_capacity(class_gibs.len() + 3);
        for (gi, gm) in class_gibs.iter().enumerate() {
            let spawn_pos_world = xform_point_3x4(base_xform, gm.proxy.com_local);
            pieces.push(GibSpawnPiece {
                visual: GibPieceVisual::ClassGib(gi as u16),
                spawn_pos_world,
                spawn_quat: base_q,
                capsule: gm.proxy.capsule,
                inv_mass: gm.proxy.inv_mass,
                inv_inertia_local: gm.proxy.inv_inertia_local,
                damping: gm.proxy.damping,
                rotdamping: gm.proxy.rotdamping,
                fade_time: gm.fade_time,
                is_head_decap: false,
            });
        }
        push_dropped_wearables(&mut pieces);
        let cluster = bake_gib_cluster(&pieces, bsp_tree, seed, burst_center, init_vel, force);
        let n_gibs = cluster.num_pieces;
        return CachedBakedRagdoll {
            baked: None,
            gibs: Some(cluster),
            wearables,
            body,
            hidden_bg_mask,
            light_cache: EntityLightCache::default(),
            gib_light_caches: vec![EntityLightCache::default(); n_gibs],
            settled_pose: None,
            last_used_gen: cache_gen,
        };
    }

    let baked = bake_ragdoll(
        rig,
        bsp_tree,
        &RagdollSpawnParams {
            curr_bones_world: &curr_bones_world,
            prev_bones_world: if prev_bones_world.is_empty() {
                None
            } else {
                Some(&prev_bones_world)
            },
            bone_dt,
            init_vel,
            force,
            force_bone: rg.force_bone,
            fixed_constraints,
            freeze_after_s,
            on_ground,
        },
    );

    // Decapitation (`Eyelander`, `Headtaker`, `Bazaar Bargain` headshot decap): headless corpse + flying head gib!
    let gibs = if rg.is_decapitation() {
        if let Some((hi, hgm)) = class_gibs.iter().enumerate().find(|(_, g)| g.is_head) {
            let base_xform = transform_3x4(spawn_anchor, [0.0, spawn_yaw, 0.0], 1.0);
            let base_q = mat3x4_to_quat(base_xform);
            let head_pos = anim
                .head_bone_idx
                .and_then(|bi| curr_bones_world.get(bi))
                .map(|m| [m[0][3], m[1][3], m[2][3]])
                .unwrap_or_else(|| xform_point_3x4(base_xform, hgm.proxy.com_local));
            let piece = GibSpawnPiece {
                visual: GibPieceVisual::ClassGib(hi as u16),
                spawn_pos_world: head_pos,
                spawn_quat: base_q,
                capsule: hgm.proxy.capsule,
                inv_mass: hgm.proxy.inv_mass,
                inv_inertia_local: hgm.proxy.inv_inertia_local,
                damping: hgm.proxy.damping,
                rotdamping: hgm.proxy.rotdamping,
                fade_time: hgm.fade_time,
                is_head_decap: true,
            };
            Some(bake_gib_cluster(
                &[piece],
                bsp_tree,
                seed ^ 0xDEAD_BEEF,
                burst_center,
                init_vel,
                force,
            ))
        } else {
            None
        }
    } else {
        None
    };
    let n_gibs = gibs.as_ref().map(|c| c.num_pieces).unwrap_or(0);

    CachedBakedRagdoll {
        baked: Some(baked),
        gibs,
        wearables,
        body,
        hidden_bg_mask,
        light_cache: EntityLightCache::default(),
        gib_light_caches: vec![EntityLightCache::default(); n_gibs],
        settled_pose: None,
        last_used_gen: cache_gen,
    }
}

#[derive(Clone, Copy)]
struct ResolvedDecalSurface {
    hit_pos: [f32; 3],
    hit_n: [f32; 3],
    is_brush: bool,
    lit: [f32; 3],
    u0: [f32; 3],
    v0: [f32; 3],
    /// Window-relative `idx` for which `verts` / `supported_ok` were built (u32::MAX = unbuilt).
    last_idx: u32,
    supported_ok: bool,
    radius: f32,
    verts: [FxVertex; 6],
}

#[derive(Clone, Default)]
struct WorldDecalCache {
    scorch: FxHashMap<usize, Option<ResolvedDecalSurface>>,
    blood: FxHashMap<usize, Option<ResolvedDecalSurface>>,
}

impl WorldDecalCache {
    fn clear(&mut self) {
        self.scorch.clear();
        self.blood.clear();
    }
}

#[inline]
fn ends_with_ascii_icase(haystack: &str, needle_lower: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle_lower.as_bytes();
    if hb.len() < nb.len() {
        return false;
    }
    let tail = &hb[hb.len() - nb.len()..];
    for i in 0..nb.len() {
        if tail[i].to_ascii_lowercase() != nb[i] {
            return false;
        }
    }
    true
}

#[derive(Default)]
struct BenchFrameProf {
    sample_ns: u64,
    egui_ns: u64,
    players_light_ns: u64,
    players_anim_ns: u64,
    ragdolls_ns: u64,
    viewmodel_ns: u64,
    projectiles_ns: u64,
    dyn_props_light_ns: u64,
    dyn_props_other_ns: u64,
    decals_ns: u64,
    combat_fx_ns: u64,
    map_fx_ns: u64,
    portrait_ns: u64,
    vgui_ns: u64,
    draw_ns: u64,
    event_gap_ns: u64,
    players_lit: u64,
    props_lit: u64,
    model_draws: u64,
    bone_mats: u64,
    fx_verts: u64,
    egui_prims: u64,
}

impl ViewerApp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        startup_t0: Instant,
        sync_preload: bool,
        startup_stream_rx: Option<Receiver<StreamLoadMsg>>,
        hud_rx: Option<Receiver<PreloadedHudAssets>>,
        vgui_rx: Option<Receiver<LoadedVguiHud>>,
        particle_rx: Option<Receiver<Arc<ParticleBank>>>,
        browser_dir: PathBuf,
        browser_scan_rx: Option<Receiver<FolderScan>>,
        opts: &CliOpts,
    ) -> Self {
        let egui_ctx = egui::Context::default();
        configure_style(&egui_ctx);

        let tf_dir_input = opts
            .tf_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let browser_dir_input = browser_dir.to_string_lossy().into_owned();

        let gui = GuiState {
            visible: !opts.no_gui,
            show_left: true,
            show_right: true,
            show_timeline: true,
            left_tab: if opts.demo_path.is_some() {
                LeftTab::Highlights
            } else {
                LeftTab::MediaPool
            },
            right_tab: RightTab::Inspector,
            tf_dir: opts.tf_dir.clone(),
            tf_dir_input,
            browser_dir,
            browser_dir_input,
            subdirs: Vec::new(),
            demo_entries: Vec::new(),
            search_query: String::new(),
            sort_mode: DemoSort::Newest,
            batch_scanning: false,
            batch_scan_progress: String::new(),
            current_demo_path: if sync_preload {
                opts.demo_path.clone()
            } else {
                None
            },
            loading_message: None,
            map_stats: LoadedMapStats::default(),
            pov_highlights_only: opts.pov_highlights_only,
            fov_deg: 90.0,
            vm_fov_deg: 70.0,
            fly_speed: 650.0,
            show_class_models: true,
            show_viewmodel: true,
            min_viewmodels: false,
            show_wearables: true,
            show_player_shadows: true,
            show_combat_fx: true,
            show_bloom: true,
            show_tf2_hud: opts.hud_profile.is_some(),
            vgui_hud_active: vgui_rx.is_some(),
            hud_profile: opts.hud_profile.clone().unwrap_or(HudProfile::Vanilla),
            hud_minmode: opts.hud_minmode,
            match_hud_mode: opts.match_hud_mode,
            show_3d_class_portrait: true,
            hud_show_crosshair: true,
            discovered_huds: opts
                .tf_dir
                .as_deref()
                .map(VguiFs::discover_custom_huds)
                .unwrap_or_default(),
            show_damage_numbers: true,
            batch_damage_numbers: false,
            damage_batch_window: 0.5,
            damage_text_rgb: [255, 0, 0], // Exact stock TF2 `hud_combattext_red/green/blue` (255, 0, 0)
            show_killfeed: true,
            show_sightlines: false,
            visual_preset: opts.visual_preset,
            visual_vanilla: VisualConfig::vanilla(),
            visual_upgraded: VisualConfig::upgraded(),
            visual_custom: opts.visual_custom.clone(),
            custom_preset_name: opts.custom_preset_name.clone(),
            saved_presets: list_saved_presets(),
            compare_vanilla_held: false,
            compare_split_x: 0.0,
            custom_shader_status: None,
            custom_lut_status: None,
            rt_supported: false,
            rt_dyn_tris: 0,
            rt_instances: 0,
            pt_accum_spp: 0,
            pt_target_spp: 0,
            mark_in: None,
            mark_out: None,
            sequence: Vec::new(),
            selected_clip_id: None,
            next_clip_id: 1,
            playing_sequence: false,
            seq_play_index: 0,
            timeline_mode: TimelineViewMode::Demo,
            clip_ready_states: HashMap::new(),
            gpu_slot_stats: (0, 4, 0, 6),
            seq_timeline_zoom: 1.0,
            seq_timeline_scroll: 0.0,
            timeline_zoom: 1.0,
            timeline_scroll: 0.0,
            timeline_follow_playhead: true,
            hud_assets: Tf2HudAssets::default(),
            audio: AudioConfig {
                muted: opts.start_muted,
                master_vol: opts.master_vol,
                ..AudioConfig::default()
            },
            audio_telemetry: AudioTelemetry::default(),
            status_toast: None,
            toast_age_secs: 0.0,
            fps: 0.0,
            frame_ms: 0.0,
            has_active_damage_numbers: false,
            damage_los_cache: Vec::new(),
            damage_los_tl_ptr: 0,
            tf_demos_dir_cache: None,
        };

        let audio_enabled =
            !opts.no_audio && opts.bench_frames.is_none() && opts.screenshot.is_none();
        let audio = AudioEngine::new(opts.tf_dir.as_deref(), audio_enabled);

        let mut app = Self {
            map_override: opts.map_override.clone(),
            loaded_map_name: String::new(),
            loaded_map_pak: None,
            timeline: None,
            model_pack: Arc::new(ClassModelPack::empty()),
            particle_bank: Arc::new(ParticleBank::empty()),
            particle_mgr: ParticleWorldManager::new(),
            vm_particle_mgr: ParticleWorldManager::new(),
            current_demo_fp: None,
            current_demo_pov: opts.pov_highlights_only,
            timeline_lru: Vec::with_capacity(6),
            models_lru: Vec::with_capacity(6),
            map_meta_cache: HashMap::new(),
            prepared_clips: HashMap::new(),
            active_prefetch: None,
            failed_prefetch_clips: HashMap::new(),
            startup_t0,
            startup_demo_path: opts.demo_path.clone(),
            sync_preload,
            startup_stream_rx,
            hud_rx,
            vgui_rx,
            vgui_hud: None,
            particle_rx,
            browser_scan_rx,
            renderer: None,
            egui_ctx,
            egui_state: None,
            window: None,
            vsync: opts.vsync,
            bench_frames: opts.bench_frames,
            screenshot: opts.screenshot.clone(),
            start_tick_override: opts.start_tick,
            cl_interp_secs: opts.cl_interp_secs,
            win_width: opts.win_width,
            win_height: opts.win_height,
            gui,
            audio,
            active_stream: None,
            scan_rx: None,
            models_rx: None,
            cur_tick: 0.0,
            playing: true,
            speed_idx: 3, // 1.0x
            highlight_cursor: -1,
            sampled: SampledFrame::default(),
            cam_mode: CameraMode::Pov,
            free_pos: [0.0, 0.0, 128.0],
            free_pitch: 15.0,
            free_yaw: 0.0,
            follow_entity: 1,
            mouse_look_rmb: false,
            mouse_look_locked: false,
            cursor_pos_points: None,
            last_viewport_rect: None,
            keys: HashSet::new(),
            submodel_draws: Vec::with_capacity(64),
            model_draws: Vec::with_capacity(512),
            viewmodel_draws: Vec::with_capacity(8),
            portrait_draws: Vec::with_capacity(16),
            glow_draws: Vec::with_capacity(64),
            portrait_anim_state: PlayerAnimState::default(),
            player_shadow_casters: Vec::with_capacity(32),
            bone_mats: Vec::with_capacity(4096),
            player_globals: Vec::with_capacity(128),
            vm_globals: Vec::with_capacity(96),
            player_anim_states: [PlayerAnimState::default(); 128],
            pov_barrel_vel: 0.0,
            pov_barrel_angle: 0.0,
            pov_barrel_last_tick_f: -1e9,
            pov_barrel_eid: 0,
            player_muzzle_cp0: [None; 128],
            player_burn_hitboxes: (0..128).map(|_| ModelHitboxSet::default()).collect(),
            player_burn_mask: 0,
            player_burn_yaws: [0.0; 128],
            fx_verts: Vec::with_capacity(4096),
            vm_fx_verts: Vec::with_capacity(512),
            dlights: Vec::with_capacity(32),
            trail_pts: Vec::with_capacity(32),
            instances: Vec::with_capacity(512),
            hud_verts: Vec::new(),
            last_frame: Instant::now(),
            fps_window_start: Instant::now(),
            fps_frames: 0,
            bench_start: None,
            bench_count: 0,
            bench_frame_ms: Vec::with_capacity(opts.bench_frames.unwrap_or(0) as usize),
            bench_total_ms: Vec::with_capacity(opts.bench_frames.unwrap_or(0) as usize),
            bench_last_end: None,
            bench_prof: BenchFrameProf::default(),
            light_cache_gen: 1,
            player_light_cache: [EntityLightCache::default(); 128],
            player_pre_jobs: Vec::with_capacity(64),
            frame_pool: FrameWorkerPool::new(),
            vm_light_cache: EntityLightCache::default(),
            proj_light_cache: vec![EntityLightCache::default(); 2048],
            prop_light_cache: vec![EntityLightCache::default(); 2048],
            seed_submodel_suppress_tick: Vec::new(),
            seed_prop_suppress_tick: Vec::new(),
            seed_prop_light_cache: Vec::new(),
            pov_pvs_cluster: -2,
            pov_pvs_bits: Vec::new(),
            decal_cache: WorldDecalCache::default(),
            ragdoll_cache: FxHashMap::default(),
            ragdoll_cache_gen: 0,
            seed_prop_anim_frame_cache: Vec::with_capacity(32),
            dyn_prop_anim_frame_cache: Vec::with_capacity(32),
            path_lower_scratch: String::with_capacity(128),
            cached_egui_prims: Vec::new(),
            cached_egui_screen: [1600.0, 920.0],
            cached_egui_ppp: 1.0,
            egui_gen: 0,
            egui_dirty: true,
            egui_last_tick: i32::MIN,
            egui_last_run: Instant::now(),
        };

        // Only preload standalone base 9 classes when launching directly into the empty Media Pool;
        // when opening a demo, `spawn_streaming_demo_load` (already launched at t=0!) loads base + demo models together!
        if opts.demo_path.is_none() {
            if let Some(tf) = app.gui.tf_dir.clone() {
                app.spawn_class_model_loader(tf);
            }
        }

        app
    }

    fn set_cursor_grab(&mut self, locked: bool) {
        self.mouse_look_locked = locked;
        if let Some(win) = &self.window {
            if locked {
                let _ = win
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
                win.set_cursor_visible(false);
            } else {
                let _ = win.set_cursor_grab(CursorGrabMode::None);
                win.set_cursor_visible(true);
            }
        }
    }

    fn spawn_class_model_loader(&mut self, tf_dir: PathBuf) {
        let (tx, rx) = mpsc::channel();
        self.models_rx = Some(rx);
        std::thread::spawn(move || {
            let pack = Arc::new(ClassModelPack::load_from_tf_dir(&tf_dir));
            let _ = tx.send(pack);
        });
    }

    /// Precompute per-seed suppression ticks matching BSP `LUMP_ENTITIES` map seeds against
    /// the earliest tick their live networked server edict appeared on the wire.
    /// Guarantees zero duplicate overlap AND prevents disabled/nodrawed live entities from
    /// reverting back to their initial BSP seed pose.
    fn rebuild_bsp_seed_tables(&mut self) {
        self.seed_submodel_suppress_tick.clear();
        self.seed_prop_suppress_tick.clear();
        self.seed_prop_light_cache.clear();
        self.pov_pvs_cluster = -2;
        self.pov_pvs_bits.clear();
        let (Some(renderer), Some(tl)) = (self.renderer.as_ref(), self.timeline.as_ref()) else {
            return;
        };
        let bsp_tree = renderer.bsp_tree();
        let (sub_t, prop_t) = compute_bsp_seed_tables(tl, bsp_tree);
        self.seed_submodel_suppress_tick = sub_t;
        self.seed_prop_suppress_tick = prop_t;
        self.seed_prop_light_cache
            .resize(bsp_tree.seed_props.len(), EntityLightCache::default());
    }

    fn navigate_browser(&mut self, dir: PathBuf) {
        let scan = scan_demo_dir(&dir, self.gui.tf_dir.as_deref());
        self.gui.browser_dir = scan.dir;
        self.gui.browser_dir_input = self.gui.browser_dir.to_string_lossy().into_owned();
        self.gui.subdirs = scan.subdirs;
        self.gui.demo_entries = scan.demos;
        sort_demos(&mut self.gui.demo_entries, self.gui.sort_mode);
        self.gui.batch_scan_progress.clear();
    }

    fn push_timeline_lru(&mut self, path: PathBuf, fp: u64, pov_only: bool, tl: Arc<DemoTimeline>) {
        self.timeline_lru
            .retain(|(p, f, pv, _)| !(p == &path && *f == fp && *pv == pov_only));
        self.timeline_lru.push((path, fp, pov_only, tl));
        if self.timeline_lru.len() > 8 {
            self.timeline_lru.remove(0);
        }
    }

    fn push_models_lru(&mut self, path: PathBuf, cache_fp: u64, pack: Arc<ClassModelPack>) {
        self.models_lru
            .retain(|(p, f, _)| !(p == &path && *f == cache_fp));
        self.models_lru.push((path, cache_fp, pack));
        if self.models_lru.len() > 6 {
            self.models_lru.remove(0);
        }
    }

    fn activate_loaded_timeline(
        &mut self,
        path: PathBuf,
        demo_fp: Option<u64>,
        pov_only: bool,
        tl: Arc<DemoTimeline>,
        jump_to_tick: Option<f64>,
        elapsed_ms: f64,
    ) {
        let map_name = tl.header.map_name.clone();
        let start_tick = jump_to_tick
            .or(self.start_tick_override.take())
            .or_else(|| {
                tl.highlights
                    .first()
                    .map(|h| (h.start_tick - 132).max(tl.min_tick()) as f64)
            })
            .unwrap_or_else(|| tl.min_tick() as f64)
            .clamp(tl.min_tick() as f64, tl.max_tick() as f64);

        let hl_cnt = tl.highlights.len();
        let kill_cnt = tl.kills.len() as u32;
        let is_stv = tl.is_stv;
        if let Some(fp) = demo_fp {
            self.push_timeline_lru(path.clone(), fp, pov_only, Arc::clone(&tl));
        }
        self.current_demo_fp = demo_fp;
        self.current_demo_pov = pov_only;
        self.timeline = Some(tl);
        self.decal_cache.clear();
        self.ragdoll_cache.clear();
        self.rebuild_bsp_seed_tables();
        self.particle_mgr.clear();
        self.vm_particle_mgr.clear();
        self.player_anim_states = [PlayerAnimState::default(); 128];
        self.pov_barrel_vel = 0.0;
        self.pov_barrel_angle = 0.0;
        self.pov_barrel_last_tick_f = -1e9;
        self.pov_barrel_eid = 0;
        self.cur_tick = start_tick;
        self.highlight_cursor = -1;
        self.gui.mark_in = None;
        self.gui.mark_out = None;
        self.gui.timeline_zoom = 1.0;
        self.gui.timeline_scroll = 0.0;
        self.cam_mode = if is_stv {
            CameraMode::Free
        } else {
            CameraMode::Pov
        };

        if let Some(tl_ref) = &self.timeline {
            tl_ref.sample_into_with_interp(self.cur_tick, self.cl_interp_secs, &mut self.sampled);
            if self.sampled.pov_origin != [0.0; 3] {
                self.free_pos = self.sampled.pov_origin;
                self.free_pitch = self.sampled.pov_angles[0];
                self.free_yaw = self.sampled.pov_angles[1];
            }
        }

        if let Some(entry) = self.gui.demo_entries.iter_mut().find(|e| e.path == path) {
            entry.scanned_highlights = Some(hl_cnt);
            entry.scanned_kills = Some(kill_cnt);
        }

        if let Some(win) = &self.window {
            win.set_title(&format!("DemForge Studio — {map_name}"));
        }
        self.gui.current_demo_path = Some(path);
        self.gui.left_tab = LeftTab::Highlights;
        self.gui.set_toast(format!(
            "Loaded {map_name} ({hl_cnt} highlights) in {:.1} ms",
            elapsed_ms
        ));
        self.egui_dirty = true;
    }

    fn request_load_demo(&mut self, path: PathBuf, jump_to_tick: Option<f64>) {
        let t_req = Instant::now();
        self.audio.stop_all();
        let pov_only = self.gui.pov_highlights_only;
        let demo_fp = demforge::cache::file_fingerprint(&path);

        // 0. Instant 0.0 ms short-circuit if this exact demo is already active!
        if self.active_stream.is_none()
            && self.timeline.is_some()
            && self.gui.current_demo_path.as_deref() == Some(path.as_path())
            && self.current_demo_fp == demo_fp
            && self.current_demo_pov == pov_only
        {
            if let Some(tick) = jump_to_tick {
                if let Some(tl) = &self.timeline {
                    self.cur_tick = tick.clamp(tl.min_tick() as f64, tl.max_tick() as f64);
                    self.particle_mgr.clear();
                    self.vm_particle_mgr.clear();
                }
            }
            self.egui_dirty = true;
            return;
        }

        // 1. Zero-delay O(1) GPU slot / in-memory LRU hit (same-map OR resident standby `MapGpuSlot`!)
        if let Some(fp) = demo_fp {
            if let Some(tl_pos) = self
                .timeline_lru
                .iter()
                .position(|(p, f, pv, _)| p == &path && *f == fp && *pv == pov_only)
            {
                let cached_tl = Arc::clone(&self.timeline_lru[tl_pos].3);
                let map_name = cached_tl.header.map_name.clone();
                let same_map =
                    !self.loaded_map_name.is_empty() && self.loaded_map_name == map_name;
                let world_slot_hot = !same_map
                    && self
                        .renderer
                        .as_ref()
                        .is_some_and(|r| r.has_world_slot(&map_name));
                if same_map || world_slot_hot {
                    let resolved_bsp = self
                        .map_override
                        .clone()
                        .or_else(|| {
                            self.gui
                                .tf_dir
                                .as_deref()
                                .and_then(|tf| locate_map_bsp(tf, &map_name))
                        })
                        .filter(|p| p.exists());
                    let model_fp = compute_demo_model_cache_fp(
                        &path,
                        resolved_bsp.as_deref(),
                        self.gui.tf_dir.as_deref(),
                    );
                    if let Some(mfp) = model_fp {
                        if let Some(m_pos) = self
                            .models_lru
                            .iter()
                            .position(|(p, f, _)| p == &path && *f == mfp)
                        {
                            let cached_pack = Arc::clone(&self.models_lru[m_pos].2);
                            self.active_stream = None;
                            self.gui.loading_message = None;
                            if world_slot_hot {
                                if let Some(r) = self.renderer.as_mut() {
                                    if matches!(r.activate_world_slot(&map_name), Ok(true)) {
                                        self.loaded_map_name = map_name.clone();
                                        if let Some((pak, stats)) =
                                            self.map_meta_cache.get(&map_name).cloned()
                                        {
                                            self.loaded_map_pak = pak;
                                            self.gui.map_stats = stats;
                                        } else {
                                            self.loaded_map_pak = None;
                                        }
                                        self.audio.set_map_pak(self.loaded_map_pak.clone());
                                        if let Some(vgui) = self.vgui_hud.as_mut() {
                                            vgui.set_bsp_pak(self.loaded_map_pak.clone());
                                        }
                                        self.light_cache_gen =
                                            self.light_cache_gen.wrapping_add(1).max(1);
                                    }
                                }
                            }
                            if cached_pack.has_models() {
                                if let Some(r) = self.renderer.as_mut() {
                                    if r.has_demo_slot(mfp) {
                                        if let Err(e) = r.activate_demo_slot(mfp) {
                                            eprintln!("LRU demo slot activate error: {e}");
                                        }
                                    } else if !Arc::ptr_eq(&cached_pack, &self.model_pack) {
                                        if let Err(e) = r.upload_class_models(&cached_pack) {
                                            eprintln!("LRU model pack upload error: {e}");
                                        } else {
                                            r.set_active_demo_cache_fp(mfp, &cached_pack);
                                        }
                                    }
                                }
                                self.model_pack = cached_pack;
                            }
                            let elapsed_ms = t_req.elapsed().as_secs_f64() * 1e3;
                            self.activate_loaded_timeline(
                                path,
                                demo_fp,
                                pov_only,
                                cached_tl,
                                jump_to_tick,
                                elapsed_ms,
                            );
                            return;
                        }
                    }
                }
            }
        }

        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        self.gui.loading_message = Some(format!("Loading {fname}..."));

        let cur_loaded_map = self.loaded_map_name.clone();
        let cur_loaded_pak = self.loaded_map_pak.clone();
        let cur_seed_models = self
            .renderer
            .as_ref()
            .map(|r| r.bsp_tree().collect_seed_model_requests())
            .unwrap_or_default();
        let resident_base_tex_count = self
            .renderer
            .as_ref()
            .map(|r| r.resident_base_char_tex_count())
            .unwrap_or(0);
        let tf_dir = self.gui.tf_dir.clone();
        let map_override = self.map_override.clone();
        let peeked_map = peek_header_file(&path).ok().map(|h| h.map_name);
        let resolved_bsp = peeked_map.as_deref().and_then(|m| {
            map_override
                .clone()
                .or_else(|| tf_dir.as_deref().and_then(|tf| locate_map_bsp(tf, m)))
                .filter(|p| p.exists())
        });
        let demo_cache_fp =
            compute_demo_model_cache_fp(&path, resolved_bsp.as_deref(), tf_dir.as_deref());

        // Discard any un-committed shadow-staged textures from a superseded switch
        if let Some(r) = self.renderer.as_mut() {
            r.discard_staged_textures();
        }
        // Stream textures straight to live GPU descriptors when viewport has no live demo yet;
        // otherwise shadow-stage them into private VRAM slabs and swap atomically on `Done`
        // so Studio demo switches get 100% CPU <-> GPU overlap with zero visual flashing!
        let stream_to_gpu = self.timeline.is_none();
        let rx = spawn_streaming_demo_load(
            path.clone(),
            pov_only,
            tf_dir,
            map_override,
            cur_loaded_map,
            cur_loaded_pak,
            cur_seed_models,
            resident_base_tex_count,
            true,
        );
        self.active_stream = Some(ActiveStreamLoad {
            path,
            demo_fp,
            demo_cache_fp,
            pov_only,
            jump_to_tick,
            stream_to_gpu,
            rx,
            pending_world: None,
            pending_lm: None,
            pending_models: None,
            pending_timeline: None,
            world_uploaded: false,
            models_uploaded: false,
            world_stats: WorldPrintStats::empty(),
            has_bsp: false,
            loaded_map_name: String::new(),
            loaded_pak: None,
            started_at: t_req,
        });
    }

    fn poll_async_workers(&mut self) {
        // 0. Poll background HUD asset preload & initial browser directory scan
        if let Some(pre) = self.hud_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.hud_rx = None;
            let t = Instant::now();
            self.gui.hud_assets = Tf2HudAssets::from_preloaded(&self.egui_ctx, pre);
            demforge::prof::mark("app.hud_assets_finalize", t);
        }
        if let Some(loaded) = self.vgui_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.vgui_rx = None;
            if self.vgui_hud.is_some() {
                if let Some(r) = self.renderer.as_mut() {
                    r.clear_vgui_textures();
                }
            }
            let mut vgui = loaded.hud;
            vgui.set_bsp_pak(self.loaded_map_pak.clone());
            let pre_uploads = vgui.take_pending_uploads();
            if !pre_uploads.is_empty() {
                if let Some(r) = self.renderer.as_mut() {
                    if let Err(e) = r.update_vgui_textures(&pre_uploads) {
                        eprintln!("vgui preload texture upload error: {e}");
                    }
                }
            }
            self.vgui_hud = Some(vgui);
            self.gui.vgui_hud_active = true;
            if let Some(msg) = loaded.toast {
                self.gui.set_toast(msg);
            }
            self.egui_dirty = true;
        }
        if let Some(bank) = self.particle_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.particle_rx = None;
            if let Some(r) = self.renderer.as_mut() {
                if let Err(e) = r.upload_fx_textures(&bank.textures, bank.legacy_fx_tex_ids) {
                    eprintln!("FX particle texture upload error: {e}");
                }
            }
            self.particle_bank = bank;
            self.particle_mgr.clear();
            self.vm_particle_mgr.clear();
        }
        if let Some(scan) = self.browser_scan_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.browser_scan_rx = None;
            self.egui_dirty = true;
            self.gui.browser_dir = scan.dir;
            self.gui.browser_dir_input = self.gui.browser_dir.to_string_lossy().into_owned();
            self.gui.subdirs = scan.subdirs;
            self.gui.demo_entries = scan.demos;
            if let (Some(tl), Some(p)) = (&self.timeline, &self.gui.current_demo_path) {
                if let Some(entry) = self.gui.demo_entries.iter_mut().find(|e| &e.path == p) {
                    entry.scanned_highlights = Some(tl.highlights.len());
                    entry.scanned_kills = Some(tl.kills.len() as u32);
                }
            }
        }

        // 1. Poll streaming demo + BSP + models loader incrementally (0-stall CPU <-> GPU overlap!)
        let mut finished_stream: Option<(ActiveStreamLoad, f64)> = None;
        if let Some(mut st) = self.active_stream.take() {
            let mut pending_world_tex: Vec<Arc<DecodedVtf>> = Vec::new();
            let mut pending_base_model_tex: Vec<Arc<DecodedVtf>> = Vec::new();
            let mut pending_dyn_model_tex: Vec<Arc<DecodedVtf>> = Vec::new();
            let mut done_ms: Option<f64> = None;

            // During interactive startup (`self.timeline.is_none()`), briefly drain the stream
            // channel up to ~10 ms per frame so incoming texture chunks & `Done` commit immediately
            // without waiting 16.6 ms per VSync present!
            let drain_budget = if self.timeline.is_none() {
                Some(Instant::now() + std::time::Duration::from_millis(10))
            } else {
                None
            };
            loop {
                let msg = match st.rx.try_recv() {
                    Ok(m) => Ok(m),
                    Err(mpsc::TryRecvError::Empty) => {
                        if !pending_world_tex.is_empty()
                            || !pending_base_model_tex.is_empty()
                            || !pending_dyn_model_tex.is_empty()
                            || st.pending_world.is_some()
                            || st.pending_models.is_some()
                        {
                            // Flush already-arrived chunks to GPU immediately before waiting!
                            break;
                        }
                        if let Some(deadline) = drain_budget {
                            let now_d = Instant::now();
                            if now_d < deadline {
                                let rem = (deadline - now_d)
                                    .min(std::time::Duration::from_millis(2));
                                match st.rx.recv_timeout(rem) {
                                    Ok(m) => Ok(m),
                                    Err(mpsc::RecvTimeoutError::Timeout) => break,
                                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                                        Err(mpsc::TryRecvError::Disconnected)
                                    }
                                }
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    Err(mpsc::TryRecvError::Disconnected) => Err(mpsc::TryRecvError::Disconnected),
                };
                match msg {
                    Ok(StreamLoadMsg::WorldTextures(chunk)) => {
                        pending_world_tex.extend(chunk);
                    }
                    Ok(StreamLoadMsg::WorldBase {
                        map_name,
                        world,
                        pak,
                    }) => {
                        st.pending_world = Some((map_name, world, pak));
                    }
                    Ok(StreamLoadMsg::Lightmap(lm)) => {
                        st.pending_lm = Some(lm);
                    }
                    Ok(StreamLoadMsg::ModelTextures { chunk, is_base }) => {
                        if is_base {
                            pending_base_model_tex.extend(chunk);
                        } else {
                            pending_dyn_model_tex.extend(chunk);
                        }
                    }
                    Ok(StreamLoadMsg::Models {
                        pack,
                        streamed_tex_count,
                    }) => {
                        st.pending_models = Some((pack, streamed_tex_count));
                    }
                    Ok(StreamLoadMsg::Timeline(tl)) => {
                        st.pending_timeline = Some(tl);
                    }
                    Ok(StreamLoadMsg::Done { elapsed_ms }) => {
                        done_ms = Some(elapsed_ms);
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        done_ms = Some(st.started_at.elapsed().as_secs_f64() * 1e3);
                        break;
                    }
                }
            }

            // When streaming straight to GPU (startup / empty viewport), upload every chunk directly;
            // when a live demo is visible (Studio switch), shadow-stage texture chunks into private
            // VRAM slabs for zero-flash atomic commit on `Done`!
            if st.stream_to_gpu {
                if let Some(r) = self.renderer.as_mut() {
                    if !pending_world_tex.is_empty() {
                        if let Err(e) = r.append_world_textures(&pending_world_tex) {
                            eprintln!("stream world tex error: {e}");
                        }
                    }
                    if !pending_base_model_tex.is_empty() {
                        if let Err(e) = r.append_char_base_textures(&pending_base_model_tex) {
                            eprintln!("stream base model tex error: {e}");
                        }
                    }
                    if !pending_dyn_model_tex.is_empty() {
                        if let Err(e) = r.append_char_textures(&pending_dyn_model_tex) {
                            eprintln!("stream model tex error: {e}");
                        }
                    }
                    if !st.world_uploaded {
                        if let Some((map_name, world_res, pak)) = st.pending_world.take() {
                            st.world_uploaded = true;
                            match world_res {
                                Ok(w) => {
                                    st.world_stats = WorldPrintStats::from_world(&w);
                                    st.has_bsp = true;
                                    st.loaded_map_name = map_name.clone();
                                    st.loaded_pak = pak;
                                    if let Err(e) = r.replace_world(&w) {
                                        self.gui.set_toast(format!("Vulkan upload error: {e}"));
                                    } else {
                                        r.set_active_map_name(map_name);
                                    }
                                }
                                Err(_) => {
                                    let _ = r.replace_world(&BspWorld::empty());
                                    r.set_active_map_name(String::new());
                                    st.has_bsp = false;
                                    st.loaded_map_name = map_name;
                                    st.loaded_pak = None;
                                }
                            }
                        }
                    }
                    if st.world_uploaded {
                        if let Some(lm) = st.pending_lm.take() {
                            if let Err(e) = r.update_lightmap(lm.width, lm.height, &lm.pixels) {
                                eprintln!("stream lightmap update error: {e}");
                            }
                        }
                    }
                    if !st.models_uploaded {
                        if let Some((pack, streamed_tex_count)) = st.pending_models.take() {
                            st.models_uploaded = true;
                            if pack.has_models() {
                                if let Err(e) =
                                    r.finalize_class_models(&pack, streamed_tex_count)
                                {
                                    eprintln!("stream models finalize error: {e}");
                                } else if let Some(mfp) = st.demo_cache_fp {
                                    r.set_active_demo_cache_fp(mfp, &pack);
                                }
                                if let Some(mfp) = st.demo_cache_fp {
                                    self.push_models_lru(
                                        st.path.clone(),
                                        mfp,
                                        Arc::clone(&pack),
                                    );
                                }
                                self.model_pack = pack;
                                self.ragdoll_cache.clear();
                            }
                        }
                    }
                }
            } else if let Some(r) = self.renderer.as_mut() {
                if !pending_world_tex.is_empty() {
                    if let Err(e) = r.stage_world_textures(&pending_world_tex) {
                        eprintln!("stage world tex error: {e}");
                    }
                }
                if !pending_base_model_tex.is_empty() {
                    if let Err(e) = r.stage_char_base_textures(&pending_base_model_tex) {
                        eprintln!("stage base model tex error: {e}");
                    }
                }
                if !pending_dyn_model_tex.is_empty() {
                    if let Err(e) = r.stage_char_textures(&pending_dyn_model_tex) {
                        eprintln!("stage model tex error: {e}");
                    }
                }
            }

            if let Some(elapsed_ms) = done_ms {
                finished_stream = Some((st, elapsed_ms));
            } else {
                self.active_stream = Some(st);
            }
        }

        if let Some((mut st, elapsed_ms)) = finished_stream {
            self.gui.loading_message = None;
            self.egui_dirty = true;
            let total_ms = st.started_at.elapsed().as_secs_f64() * 1e3;
            let _ = elapsed_ms;

            // Commit any un-uploaded world / lightmap / models (atomic switch path!)
            if !st.world_uploaded {
                if let Some((new_map, bsp_res, pak)) = st.pending_world.take() {
                    match bsp_res {
                        Ok(new_bsp) => {
                            let stats = LoadedMapStats {
                                map_name: new_map.clone(),
                                has_bsp: true,
                                triangles: new_bsp.indices.len() / 3,
                                textures: new_bsp
                                    .textures
                                    .len()
                                    .max(new_bsp.streamed_texture_count),
                                static_props: new_bsp.static_props,
                                missing_textures: new_bsp.missing_textures.len(),
                            };
                            if let Some(r) = self.renderer.as_mut() {
                                if let Err(e) = r.replace_world(&new_bsp) {
                                    self.gui.set_toast(format!("Vulkan upload error: {e}"));
                                } else {
                                    r.set_active_map_name(new_map.clone());
                                    if let Some(lm) = st.pending_lm.take() {
                                        let _ = r.update_lightmap(lm.width, lm.height, &lm.pixels);
                                    }
                                    self.loaded_map_name = new_map.clone();
                                    self.loaded_map_pak = pak;
                                    self.audio.set_map_pak(self.loaded_map_pak.clone());
                                    if let Some(vgui) = self.vgui_hud.as_mut() {
                                        vgui.set_bsp_pak(self.loaded_map_pak.clone());
                                    }
                                    self.map_meta_cache.insert(
                                        new_map,
                                        (self.loaded_map_pak.clone(), stats.clone()),
                                    );
                                    self.gui.map_stats = stats;
                                    self.light_cache_gen = self.light_cache_gen.wrapping_add(1).max(1);
                                    self.decal_cache.clear();
                                    self.ragdoll_cache.clear();
                                }
                            }
                        }
                        Err(_) => {
                            if let Some(r) = self.renderer.as_mut() {
                                let _ = r.replace_world(&BspWorld::empty());
                                r.set_active_map_name(String::new());
                            }
                            self.loaded_map_name.clear();
                            self.loaded_map_pak = None;
                            self.audio.set_map_pak(None);
                            if let Some(vgui) = self.vgui_hud.as_mut() {
                                vgui.set_bsp_pak(None);
                            }
                            self.light_cache_gen = self.light_cache_gen.wrapping_add(1).max(1);
                            self.decal_cache.clear();
                            self.ragdoll_cache.clear();
                            self.gui.map_stats = LoadedMapStats {
                                map_name: new_map,
                                has_bsp: false,
                                triangles: 0,
                                textures: 0,
                                static_props: 0,
                                missing_textures: 0,
                            };
                        }
                    }
                }
            } else {
                // World was already streamed to GPU: finalize metadata + any final lightmap
                if let Some(lm) = st.pending_lm.take() {
                    if let Some(r) = self.renderer.as_mut() {
                        let _ = r.update_lightmap(lm.width, lm.height, &lm.pixels);
                    }
                }
                self.loaded_map_name = if st.has_bsp {
                    st.loaded_map_name
                } else {
                    String::new()
                };
                self.loaded_map_pak = st.loaded_pak;
                self.audio.set_map_pak(self.loaded_map_pak.clone());
                if let Some(vgui) = self.vgui_hud.as_mut() {
                    vgui.set_bsp_pak(self.loaded_map_pak.clone());
                }
                self.gui.map_stats = LoadedMapStats {
                    map_name: self.loaded_map_name.clone(),
                    has_bsp: st.has_bsp,
                    triangles: st.world_stats.triangles,
                    textures: st.world_stats.textures,
                    static_props: st.world_stats.static_props,
                    missing_textures: st.world_stats.missing_textures,
                };
                if st.has_bsp && !self.loaded_map_name.is_empty() {
                    self.map_meta_cache.insert(
                        self.loaded_map_name.clone(),
                        (self.loaded_map_pak.clone(), self.gui.map_stats.clone()),
                    );
                }
                self.light_cache_gen = self.light_cache_gen.wrapping_add(1).max(1);
            }

            if !st.models_uploaded {
                if let Some((pack, streamed_tex_count)) = st.pending_models.take() {
                    if pack.has_models() {
                        if let Some(r) = self.renderer.as_mut() {
                            let res = if streamed_tex_count > 0 {
                                r.finalize_class_models(&pack, streamed_tex_count)
                            } else {
                                // `upload_class_models` preserves resident base TF2 class textures!
                                r.upload_class_models(&pack)
                            };
                            if let Err(e) = res {
                                eprintln!("demo model pack upload error: {e}");
                            } else if let Some(mfp) = st.demo_cache_fp {
                                r.set_active_demo_cache_fp(mfp, &pack);
                            }
                        }
                        if let Some(mfp) = st.demo_cache_fp {
                            self.push_models_lru(st.path.clone(), mfp, Arc::clone(&pack));
                        }
                        self.model_pack = pack;
                        self.ragdoll_cache.clear();
                    }
                }
            }

            match st
                .pending_timeline
                .unwrap_or_else(|| Err("Demo loader exited unexpectedly".into()))
            {
                Ok(tl) => {
                    if self.gui.map_stats.map_name.is_empty() {
                        self.gui.map_stats.map_name = tl.header.map_name.clone();
                    }
                    self.activate_loaded_timeline(
                        st.path,
                        st.demo_fp,
                        st.pov_only,
                        tl,
                        st.jump_to_tick,
                        total_ms,
                    );
                }
                Err(e) => {
                    self.gui.set_toast(format!("Failed to load demo: {e}"));
                }
            }
        }

        // 2. Poll async TF2 class model pack loader
        let models_done = self.models_rx.as_ref().and_then(|rx| rx.try_recv().ok());
        if let Some(pack) = models_done {
            self.models_rx = None;
            if pack.has_models() && !self.model_pack.has_models() {
                if let Some(r) = self.renderer.as_mut() {
                    if let Err(e) = r.upload_class_models(&pack) {
                        eprintln!("class model upload error: {e}");
                    }
                }
                self.model_pack = pack;
                self.ragdoll_cache.clear();
            }
        }

        // 3. Poll parallel folder highlight scanner
        let scan_done = self.scan_rx.as_ref().and_then(|rx| rx.try_recv().ok());
        if let Some(res) = scan_done {
            self.scan_rx = None;
            self.gui.batch_scanning = false;
            let mut total_hl = 0usize;
            for (path, hl, kills) in res.counts {
                total_hl += hl;
                if let Some(e) = self.gui.demo_entries.iter_mut().find(|d| d.path == path) {
                    e.scanned_highlights = Some(hl);
                    e.scanned_kills = Some(kills);
                }
            }
            if self.gui.sort_mode == DemoSort::Highlights {
                sort_demos(&mut self.gui.demo_entries, self.gui.sort_mode);
            }
            self.gui.batch_scan_progress = format!(
                "Scanned {} demos: {} highlights in {:.0} ms",
                self.gui.demo_entries.len(),
                total_hl,
                res.elapsed_ms
            );
            self.gui.set_toast(self.gui.batch_scan_progress.clone());
        }
    }

    fn start_batch_scan(&mut self) {
        if self.gui.batch_scanning || self.gui.demo_entries.is_empty() {
            return;
        }
        self.gui.batch_scanning = true;
        self.gui.batch_scan_progress = format!("Scanning {} demos...", self.gui.demo_entries.len());

        let paths: Vec<PathBuf> = self
            .gui
            .demo_entries
            .iter()
            .map(|e| e.path.clone())
            .collect();
        let pov_only = self.gui.pov_highlights_only;

        let (tx, rx) = mpsc::channel();
        self.scan_rx = Some(rx);

        std::thread::spawn(move || {
            let t0 = Instant::now();
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8)
                .min(paths.len());
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let results = std::sync::Mutex::new(Vec::with_capacity(paths.len()));

            std::thread::scope(|s| {
                for _ in 0..threads {
                    let paths = &paths;
                    let next_idx = &next_idx;
                    let results = &results;
                    s.spawn(move || {
                        let mut cfg = AnalyzerConfig::default();
                        cfg.mode = ScanMode::FullSpatial;
                        cfg.pov_only = pov_only;
                        loop {
                            let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= paths.len() {
                                break;
                            }
                            if let Ok(rep) = analyze_file(&paths[i], &cfg) {
                                results.lock().unwrap().push((
                                    paths[i].clone(),
                                    rep.highlights.len(),
                                    rep.total_kills,
                                ));
                            }
                        }
                    });
                }
            });

            let counts = results.into_inner().unwrap();
            let _ = tx.send(BatchScanResult {
                counts,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            });
        });
    }

    fn expand_user_path(raw: &str) -> PathBuf {
        let s = raw.trim();
        if let Some(rest) = s.strip_prefix("~/") {
            if let Ok(home) = std::env::var("HOME") {
                return PathBuf::from(home).join(rest);
            }
        }
        PathBuf::from(s)
    }

    fn apply_custom_lut_from_config(&mut self, toast: bool) {
        let raw = self.gui.visual_custom.custom_lut_path.trim().to_owned();
        let Some(r) = self.renderer.as_mut() else {
            return;
        };
        if raw.is_empty() {
            let _ = r.set_custom_lut(None);
            self.gui.custom_lut_status = None;
            if toast {
                self.gui.set_toast("Cleared custom 3D LUT");
            }
            return;
        }
        let path = Self::expand_user_path(&raw);
        match load_lut3d_rgba32(&path).and_then(|rgba| r.set_custom_lut(Some(&rgba))) {
            Ok(()) => {
                let msg = format!(
                    "Loaded 3D LUT: {}",
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&raw)
                );
                self.gui.custom_lut_status = Some(Ok(msg.clone()));
                if toast {
                    self.gui.set_toast(msg);
                }
            }
            Err(e) => {
                eprintln!("custom LUT error: {e}");
                self.gui.custom_lut_status = Some(Err(e.clone()));
                if toast {
                    self.gui.set_toast(format!("LUT error: {e}"));
                }
            }
        }
    }

    fn reload_custom_post_shader(&mut self, toast: bool) {
        let raw = self.gui.visual_custom.custom_post_shader.trim().to_owned();
        let Some(r) = self.renderer.as_mut() else {
            return;
        };
        if raw.is_empty() {
            let _ = r.set_user_post_shader_spv(None);
            self.gui.custom_shader_status = None;
            if toast {
                self.gui
                    .set_toast("No custom post shader set (using built-in composite)");
            }
            return;
        }
        let path = Self::expand_user_path(&raw);
        let t0 = Instant::now();
        match compile_custom_post_glsl(&path).and_then(|spv| r.set_user_post_shader_spv(Some(&spv)))
        {
            Ok(()) => {
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let msg = format!(
                    "Compiled {} ({:.1} ms)",
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&raw),
                    ms
                );
                self.gui.custom_shader_status = Some(Ok(msg.clone()));
                if toast {
                    self.gui.set_toast(msg);
                }
            }
            Err(e) => {
                eprintln!("custom post shader error:\n{e}");
                self.gui.custom_shader_status = Some(Err(e.clone()));
                if toast {
                    self.gui
                        .set_toast("Custom GLSL compile error (see Visuals tab)");
                }
            }
        }
    }

    fn sync_visual_assets(&mut self, toast: bool) {
        if self.gui.visual_preset != VisualPreset::Custom {
            return;
        }
        if !self.gui.visual_custom.custom_lut_path.trim().is_empty() {
            self.apply_custom_lut_from_config(toast);
        } else if let Some(r) = self.renderer.as_mut() {
            let _ = r.set_custom_lut(None);
            self.gui.custom_lut_status = None;
        }
        if !self.gui.visual_custom.custom_post_shader.trim().is_empty() {
            self.reload_custom_post_shader(toast);
        } else if let Some(r) = self.renderer.as_mut() {
            let _ = r.set_user_post_shader_spv(None);
            self.gui.custom_shader_status = None;
        }
    }

    fn jump_highlight(&mut self, dir: isize) {
        let Some(tl) = &self.timeline else {
            return;
        };
        if tl.highlights.is_empty() {
            return;
        }
        let n = tl.highlights.len() as isize;
        let next = if self.highlight_cursor < 0 {
            if dir >= 0 { 0 } else { n - 1 }
        } else {
            (self.highlight_cursor + dir).rem_euclid(n)
        };
        self.highlight_cursor = next;
        let h = &tl.highlights[next as usize];
        self.cur_tick = (h.start_tick - 132).max(tl.min_tick()) as f64;
        self.gui.set_toast(format!(
            "HL {}/{}: [{}] {}",
            next + 1,
            n,
            h.kind.as_str(),
            h.detail
        ));
    }

    fn add_clip_to_sequence(
        &mut self,
        start_tick: i32,
        end_tick: i32,
        label: String,
        color_tag: u8,
    ) {
        let (Some(tl), Some(path)) = (&self.timeline, &self.gui.current_demo_path) else {
            return;
        };
        let a = start_tick.min(end_tick).clamp(tl.min_tick(), tl.max_tick());
        let b = start_tick
            .max(end_tick)
            .max(a + 33)
            .clamp(tl.min_tick(), tl.max_tick());
        let id = self.gui.next_clip_id;
        self.gui.next_clip_id += 1;
        let demo_name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.gui.sequence.push(SequenceClip {
            id,
            demo_path: path.clone(),
            demo_name,
            map_name: tl.header.map_name.clone(),
            label: label.clone(),
            start_tick: a,
            end_tick: b,
            speed: 1.0,
            color_tag,
        });
        self.gui.selected_clip_id = Some(id);
        self.gui.set_toast(format!("Added '{label}' to Sequence"));
    }

    /// Drive background CPU prefetching, Frame-1 pre-warming, and paced per-frame standby GPU
    /// uploads (~20 MiB/frame) for all upcoming Sequence clips inside the sliding VRAM window.
    fn tick_sequence_prefetch(&mut self) {
        if let Some(r) = self.renderer.as_ref() {
            self.gui.gpu_slot_stats = r.gpu_slot_counts();
        }
        let pov_only = self.gui.pov_highlights_only;

        // 1. Prune stale prepared/failed entries if clips were deleted, edited, or POV filter changed
        let valid_ids: HashMap<u64, (&PathBuf, i32)> = self
            .gui
            .sequence
            .iter()
            .map(|c| (c.id, (&c.demo_path, c.start_tick)))
            .collect();
        self.prepared_clips.retain(|cid, prep| {
            valid_ids.get(cid).is_some_and(|&(p, st)| {
                p == &prep.demo_path && st == prep.start_tick && prep.pov_only == pov_only
            })
        });
        self.failed_prefetch_clips.retain(|cid, (p, st)| {
            valid_ids
                .get(cid)
                .is_some_and(|&(vp, vst)| vp == p && vst == *st)
        });

        // 2. Reap completed background CPU prefetch job
        if let Some(res) = self
            .active_prefetch
            .as_ref()
            .and_then(|j| j.rx.try_recv().ok())
        {
            let job = self.active_prefetch.take().unwrap();
            let still_valid = self.gui.sequence.iter().any(|c| {
                c.id == job.clip_id
                    && c.demo_path == job.demo_path
                    && c.start_tick == job.start_tick
            }) && job.pov_only == pov_only;
            if still_valid {
                match res {
                    Ok(mut prep) => {
                        if let Some(fp) = prep.demo_fp {
                            self.push_timeline_lru(
                                prep.demo_path.clone(),
                                fp,
                                prep.pov_only,
                                Arc::clone(&prep.timeline),
                            );
                        }
                        if prep.model_pack.has_models() && prep.demo_cache_fp != 0 {
                            self.push_models_lru(
                                prep.demo_path.clone(),
                                prep.demo_cache_fp,
                                Arc::clone(&prep.model_pack),
                            );
                        }
                        if prep.has_bsp && !prep.map_name.is_empty() {
                            self.map_meta_cache.insert(
                                prep.map_name.clone(),
                                (prep.map_pak.clone(), prep.map_stats.clone()),
                            );
                            if self
                                .renderer
                                .as_ref()
                                .is_some_and(|r| r.has_world_slot(&prep.map_name))
                            {
                                prep.pending_world = None;
                            }
                        }
                        self.prepared_clips.insert(prep.clip_id, prep);
                        self.egui_dirty = true;
                    }
                    Err(e) => {
                        eprintln!("Sequence prefetch skipped ({}): {e}", job.demo_path.display());
                        self.failed_prefetch_clips
                            .insert(job.clip_id, (job.demo_path, job.start_tick));
                    }
                }
            }
        }

        if self.gui.sequence.is_empty() {
            if !self.gui.clip_ready_states.is_empty() {
                self.gui.clip_ready_states.clear();
                self.egui_dirty = true;
            }
            return;
        }

        // Never contend with an active user-triggered demo stream load!
        if self.active_stream.is_none() && self.renderer.is_some() {
            let n = self.gui.sequence.len();
            let base = self.gui.seq_play_index.min(n - 1);
            let (_, max_maps, _, max_demos) = self.gui.gpu_slot_stats;

            // Working-set window starting at `base` (protects the currently playing clip from
            // eviction while letting sliding-window playback stream montages of ANY length!)
            let mut window_order: Vec<usize> = Vec::with_capacity(n);
            for off in 0..n {
                window_order.push((base + off) % n);
            }
            let mut hot_maps: HashSet<String> = HashSet::with_capacity(max_maps);
            let mut hot_demos: HashSet<PathBuf> = HashSet::with_capacity(max_demos);
            if !self.loaded_map_name.is_empty() {
                hot_maps.insert(self.loaded_map_name.clone());
            }
            if let Some(cur_p) = &self.gui.current_demo_path {
                hot_demos.insert(cur_p.clone());
            }
            for &ci in &window_order {
                let c = &self.gui.sequence[ci];
                if hot_maps.len() < max_maps && !c.map_name.is_empty() {
                    hot_maps.insert(c.map_name.clone());
                }
                if hot_demos.len() < max_demos {
                    hot_demos.insert(c.demo_path.clone());
                }
            }

            // Priority order for uploading/prefetching: NEXT cut (`base+1`), `base+2`, `base`, then rest!
            let mut prio_order: Vec<usize> = Vec::with_capacity(n);
            if n >= 2 {
                prio_order.push((base + 1) % n);
            }
            if n >= 3 {
                prio_order.push((base + 2) % n);
            }
            prio_order.push(base);
            for off in 3..n {
                prio_order.push((base + off) % n);
            }

            // If an already-prepared clip inside `hot_maps` had its GPU world evicted earlier
            // (after a long multi-map sequence wrapped around), re-arm its prefetch cleanly.
            if let Some(r) = self.renderer.as_ref() {
                let evicted_ids: Vec<u64> = self
                    .prepared_clips
                    .iter()
                    .filter(|(_, prep)| {
                        prep.has_bsp
                            && !prep.map_name.is_empty()
                            && hot_maps.contains(&prep.map_name)
                            && prep.pending_world.is_none()
                            && !r.has_world_slot(&prep.map_name)
                            && r.standby_world_map_name() != Some(prep.map_name.as_str())
                    })
                    .map(|(&cid, _)| cid)
                    .collect();
                for cid in evicted_ids {
                    self.prepared_clips.remove(&cid);
                }
            }

            // 3. Pump AT MOST ONE paced standby GPU chunk (~20 MiB) per frame -> 0 dropped frames!
            const STANDBY_CHUNK_BYTES: usize = 20 * 1024 * 1024;
            let mut pumped_this_frame = false;
            let mut finished_world_map: Option<String> = None;
            if let Some(r) = self.renderer.as_mut() {
                if let Some(wname) = r.standby_world_map_name().map(str::to_owned) {
                    pumped_this_frame = true;
                    match r.pump_standby_world(STANDBY_CHUNK_BYTES) {
                        Ok(true) => {
                            finished_world_map = Some(wname);
                            self.egui_dirty = true;
                        }
                        Ok(false) => {}
                        Err(e) => {
                            eprintln!("Standby world GPU pump error: {e}");
                            r.cancel_standby_world();
                        }
                    }
                } else if r.standby_demo_cache_fp().is_some() {
                    pumped_this_frame = true;
                    match r.pump_standby_demo(STANDBY_CHUNK_BYTES) {
                        Ok(true) => {
                            self.egui_dirty = true;
                        }
                        Ok(false) => {}
                        Err(e) => {
                            eprintln!("Standby demo GPU pump error: {e}");
                            r.cancel_standby_demo();
                        }
                    }
                }
            }
            if let Some(done_map) = finished_world_map {
                for prep in self.prepared_clips.values_mut() {
                    if prep.map_name == done_map {
                        prep.pending_world = None;
                    }
                }
            }

            // 4. If GPU standby channel is idle, queue the highest-priority prepared map or demo!
            //    The immediate next cut (`prio_rank == 0`) ALWAYS uploads (evicting behind-playhead
            //    LRU slots if needed); deeper lookahead uploads only while standby VRAM has headroom
            //    so low-VRAM GPUs can never thrash `base+1`!
            if !pumped_this_frame {
                let mut start_world: Option<(String, Arc<BspWorld>)> = None;
                let mut start_demo: Option<(u64, Arc<ClassModelPack>)> = None;
                if let Some(r) = self.renderer.as_ref() {
                    let (used_vram, budget_vram) = r.standby_vram_headroom();
                    for (prio_rank, &ci) in prio_order.iter().enumerate() {
                        let cid = self.gui.sequence[ci].id;
                        let Some(prep) = self.prepared_clips.get(&cid) else {
                            continue;
                        };
                        let is_immediate_next = prio_rank == 0;
                        if prep.has_bsp
                            && !prep.map_name.is_empty()
                            && hot_maps.contains(&prep.map_name)
                            && !r.has_world_slot(&prep.map_name)
                            && prep.pending_world.is_some()
                        {
                            let w = prep.pending_world.as_ref().unwrap();
                            let est_w = w.textures.iter().map(|t| t.data.len() as u64).sum::<u64>()
                                + (w.vertices.len() * 64 + w.indices.len() * 4) as u64;
                            if is_immediate_next || used_vram.saturating_add(est_w) <= budget_vram {
                                start_world = Some((prep.map_name.clone(), Arc::clone(w)));
                                break;
                            }
                        }
                        if prep.model_pack.has_models()
                            && prep.demo_cache_fp != 0
                            && hot_demos.contains(&prep.demo_path)
                            && !r.has_demo_slot(prep.demo_cache_fp)
                        {
                            let base_t = prep
                                .model_pack
                                .base_tex_count
                                .min(prep.model_pack.textures.len());
                            let est_d = prep.model_pack.textures[base_t..]
                                .iter()
                                .map(|t| t.data.len() as u64)
                                .sum::<u64>()
                                + 8 * 1024 * 1024;
                            if is_immediate_next || used_vram.saturating_add(est_d) <= budget_vram {
                                start_demo =
                                    Some((prep.demo_cache_fp, Arc::clone(&prep.model_pack)));
                                break;
                            }
                        }
                    }
                }
                if let Some((map_name, world)) = start_world {
                    for prep in self.prepared_clips.values_mut() {
                        if prep.map_name == map_name {
                            prep.pending_world = None;
                        }
                    }
                    if let Some(r) = self.renderer.as_mut() {
                        r.begin_standby_world(map_name, world);
                        let _ = r.pump_standby_world(STANDBY_CHUNK_BYTES);
                    }
                    self.egui_dirty = true;
                } else if let Some((cache_fp, pack)) = start_demo {
                    if let Some(r) = self.renderer.as_mut() {
                        r.begin_standby_demo(cache_fp, pack);
                        if r.standby_demo_cache_fp().is_some() {
                            let _ = r.pump_standby_demo(STANDBY_CHUNK_BYTES);
                            self.egui_dirty = true;
                        }
                    }
                }
            }

            // 5. Spawn next background CPU prefetch & Frame-1 pre-warm job (up to 12 clips in window)
            if self.active_prefetch.is_none() {
                let mut target_clip: Option<SequenceClip> = None;
                let mut checked = 0usize;
                for &ci in &prio_order {
                    let clip = &self.gui.sequence[ci];
                    if !hot_demos.contains(&clip.demo_path) {
                        continue;
                    }
                    checked += 1;
                    if checked > 12 {
                        break;
                    }
                    if self.prepared_clips.contains_key(&clip.id)
                        || self.failed_prefetch_clips.contains_key(&clip.id)
                    {
                        continue;
                    }
                    target_clip = Some(clip.clone());
                    break;
                }

                if let Some(clip) = target_clip {
                    let demo_fp = demforge::cache::file_fingerprint(&clip.demo_path);
                    let existing_timeline = if self.gui.current_demo_path.as_deref()
                        == Some(clip.demo_path.as_path())
                        && self.current_demo_fp == demo_fp
                        && self.current_demo_pov == pov_only
                    {
                        self.timeline.clone()
                    } else if let Some(fp) = demo_fp {
                        self.timeline_lru
                            .iter()
                            .find(|(p, f, pv, _)| p == &clip.demo_path && *f == fp && *pv == pov_only)
                            .map(|(_, _, _, tl)| Arc::clone(tl))
                            .or_else(|| {
                                self.prepared_clips
                                    .values()
                                    .find(|pr| {
                                        pr.demo_path == clip.demo_path
                                            && pr.demo_fp == Some(fp)
                                            && pr.pov_only == pov_only
                                    })
                                    .map(|pr| Arc::clone(&pr.timeline))
                            })
                    } else {
                        None
                    };

                    let map_hint = existing_timeline
                        .as_ref()
                        .map(|t| t.header.map_name.clone())
                        .or_else(|| {
                            if !clip.map_name.is_empty() {
                                Some(clip.map_name.clone())
                            } else {
                                None
                            }
                        });
                    let resolved_bsp = map_hint.as_deref().and_then(|m| {
                        self.map_override
                            .clone()
                            .or_else(|| {
                                self.gui
                                    .tf_dir
                                    .as_deref()
                                    .and_then(|tf| locate_map_bsp(tf, m))
                            })
                            .filter(|p| p.exists())
                    });
                    let target_mfp = compute_demo_model_cache_fp(
                        &clip.demo_path,
                        resolved_bsp.as_deref(),
                        self.gui.tf_dir.as_deref(),
                    )
                    .unwrap_or(0);

                    let existing_pack = if target_mfp != 0 {
                        if self
                            .renderer
                            .as_ref()
                            .is_some_and(|r| r.active_demo_cache_fp() == target_mfp)
                            && self.model_pack.has_models()
                        {
                            Some((target_mfp, Arc::clone(&self.model_pack)))
                        } else if let Some((_, fp, p)) = self
                            .models_lru
                            .iter()
                            .find(|(_, f, p)| *f == target_mfp && p.has_models())
                        {
                            Some((*fp, Arc::clone(p)))
                        } else {
                            self.prepared_clips
                                .values()
                                .find(|pr| {
                                    pr.demo_cache_fp == target_mfp && pr.model_pack.has_models()
                                })
                                .map(|pr| (pr.demo_cache_fp, Arc::clone(&pr.model_pack)))
                        }
                    } else {
                        None
                    };

                    let existing_map = map_hint.as_deref().and_then(|m| {
                        let (tree, env) = self
                            .renderer
                            .as_ref()
                            .and_then(|r| r.world_slot_tree_and_env(m))
                            .or_else(|| {
                                self.prepared_clips.values().find_map(|pr| {
                                    if pr.map_name == m {
                                        pr.pending_world
                                            .as_ref()
                                            .map(|w| (Arc::clone(&w.bsp_tree), w.env))
                                    } else {
                                        None
                                    }
                                })
                            })?;
                        let (pak, stats) =
                            self.map_meta_cache.get(m).cloned().unwrap_or_else(|| {
                                (
                                    if self.loaded_map_name == m {
                                        self.loaded_map_pak.clone()
                                    } else {
                                        None
                                    },
                                    LoadedMapStats {
                                        map_name: m.to_owned(),
                                        has_bsp: true,
                                        ..LoadedMapStats::default()
                                    },
                                )
                            });
                        Some((m.to_owned(), tree, env, pak, stats))
                    });

                    let resident_base_tex_count = self
                        .renderer
                        .as_ref()
                        .map(|r| r.resident_base_char_tex_count())
                        .unwrap_or(0);
                    self.active_prefetch = Some(spawn_clip_prefetch(
                        clip.id,
                        clip.demo_path,
                        clip.start_tick,
                        pov_only,
                        self.gui.tf_dir.clone(),
                        self.map_override.clone(),
                        resident_base_tex_count,
                        self.cl_interp_secs,
                        self.gui.fov_deg,
                        self.gui.vm_fov_deg,
                        Arc::clone(&self.particle_bank),
                        existing_timeline,
                        existing_pack,
                        existing_map,
                    ));
                    self.egui_dirty = true;
                }
            }
        }

        // 6. Refresh live per-clip VRAM readiness states for the NLE Sequence Timeline & panel
        let mut changed = self.gui.clip_ready_states.len() != self.gui.sequence.len();
        let mut new_states: HashMap<u64, ClipReadyState> =
            HashMap::with_capacity(self.gui.sequence.len());
        let r_ref = self.renderer.as_ref();
        for clip in &self.gui.sequence {
            let state = if let Some(prep) = self.prepared_clips.get(&clip.id) {
                let world_ok = !prep.has_bsp
                    || prep.map_name.is_empty()
                    || r_ref.is_some_and(|r| r.has_world_slot(&prep.map_name));
                let demo_ok = !prep.model_pack.has_models()
                    || prep.demo_cache_fp == 0
                    || r_ref.is_some_and(|r| r.has_demo_slot(prep.demo_cache_fp));
                if world_ok && demo_ok {
                    ClipReadyState::Ready
                } else if r_ref.is_some_and(|r| {
                    r.standby_world_map_name() == Some(prep.map_name.as_str())
                        || r.standby_demo_cache_fp() == Some(prep.demo_cache_fp)
                }) || prep.pending_world.is_some()
                    || (!demo_ok && prep.model_pack.has_models())
                {
                    ClipReadyState::Uploading
                } else {
                    ClipReadyState::Cold
                }
            } else if self
                .active_prefetch
                .as_ref()
                .is_some_and(|j| j.clip_id == clip.id)
            {
                ClipReadyState::Loading
            } else if self.active_stream.is_none()
                && self.timeline.is_some()
                && self.gui.current_demo_path.as_deref() == Some(clip.demo_path.as_path())
            {
                ClipReadyState::Ready
            } else {
                ClipReadyState::Cold
            };
            if self.gui.clip_ready_states.get(&clip.id).copied() != Some(state) {
                changed = true;
            }
            new_states.insert(clip.id, state);
        }
        if changed {
            self.gui.clip_ready_states = new_states;
            self.egui_dirty = true;
        }
        if let Some(r) = self.renderer.as_ref() {
            self.gui.gpu_slot_stats = r.gpu_slot_counts();
        }
    }

    /// Attempt an instant **0.0 ms** zero-`device_wait_idle()` Sequence cut into `clip_idx` at
    /// `target_tick`. Returns `true` when executed atomically on GPU + CPU, or `false` when the
    /// clip is still Cold/Loading (caller falls back cleanly to `request_load_demo`).
    fn try_activate_prepared_clip(&mut self, clip_idx: usize, target_tick: f64) -> bool {
        let Some(clip) = self.gui.sequence.get(clip_idx).cloned() else {
            return false;
        };
        let pov_only = self.gui.pov_highlights_only;

        // Fast path A: Same demo already live in the viewport!
        if self.active_stream.is_none()
            && self.timeline.is_some()
            && self.gui.current_demo_path.as_deref() == Some(clip.demo_path.as_path())
            && self.current_demo_pov == pov_only
        {
            let clamped = {
                let tl = self.timeline.as_ref().unwrap();
                target_tick.clamp(tl.min_tick() as f64, tl.max_tick() as f64)
            };
            let jumped = (clamped - self.cur_tick).abs() > 4.0;
            if jumped {
                self.audio.stop_all();
                self.player_anim_states = [PlayerAnimState::default(); 128];
                self.pov_barrel_vel = 0.0;
                self.pov_barrel_angle = 0.0;
                self.pov_barrel_last_tick_f = -1e9;
                self.pov_barrel_eid = 0;
            }
            if let Some(prep) = self.prepared_clips.get_mut(&clip.id) {
                if (clamped - prep.start_tick as f64).abs() <= 4.0 {
                    self.ragdoll_cache = prep.ragdoll_cache.clone();
                    self.decal_cache = prep.decal_cache.clone();
                    if let Some(pm) = prep.particle_mgr.take() {
                        self.particle_mgr = pm;
                    } else if jumped {
                        self.particle_mgr.clear();
                    }
                    self.vm_particle_mgr.clear();
                } else if jumped {
                    self.particle_mgr.clear();
                    self.vm_particle_mgr.clear();
                }
            } else if jumped {
                self.particle_mgr.clear();
                self.vm_particle_mgr.clear();
            }
            self.cur_tick = clamped;
            self.gui.seq_play_index = clip_idx;
            self.gui.selected_clip_id = Some(clip.id);
            if let Some(tl) = &self.timeline {
                tl.sample_into_with_interp(self.cur_tick, self.cl_interp_secs, &mut self.sampled);
            }
            self.egui_dirty = true;
            return true;
        }

        // Fast path B: Cross-demo / cross-map 0.0 ms GPU Scene Bank swap!
        let can_activate = {
            let Some(prep) = self.prepared_clips.get(&clip.id) else {
                return false;
            };
            if prep.demo_path != clip.demo_path
                || prep.start_tick != clip.start_tick
                || prep.pov_only != pov_only
            {
                return false;
            }
            let Some(r) = self.renderer.as_ref() else {
                return false;
            };
            let world_ok = !prep.has_bsp
                || prep.map_name.is_empty()
                || r.has_world_slot(&prep.map_name);
            let demo_ok = !prep.model_pack.has_models()
                || prep.demo_cache_fp == 0
                || r.has_demo_slot(prep.demo_cache_fp);
            world_ok && demo_ok
        };
        if !can_activate {
            return false;
        }

        // Cancel any superseded streaming load before swapping slots
        if self.active_stream.take().is_some() {
            if let Some(r) = self.renderer.as_mut() {
                r.discard_staged_textures();
            }
            self.gui.loading_message = None;
        }
        self.audio.stop_all();

        let prep = self.prepared_clips.get_mut(&clip.id).unwrap();
        let map_name = prep.map_name.clone();
        let has_bsp = prep.has_bsp;
        let demo_cache_fp = prep.demo_cache_fp;
        let has_models = prep.model_pack.has_models();
        let map_changed = has_bsp && !map_name.is_empty() && self.loaded_map_name != map_name;

        if let Some(r) = self.renderer.as_mut() {
            if has_bsp && !map_name.is_empty() {
                if let Err(e) = r.activate_world_slot(&map_name) {
                    eprintln!("0ms world slot activate error: {e}");
                    return false;
                }
            }
            if has_models && demo_cache_fp != 0 {
                if let Err(e) = r.activate_demo_slot(demo_cache_fp) {
                    eprintln!("0ms demo slot activate error: {e}");
                    return false;
                }
            }
        }

        if map_changed {
            self.loaded_map_name = map_name.clone();
            self.loaded_map_pak = prep.map_pak.clone();
            self.audio.set_map_pak(self.loaded_map_pak.clone());
            if let Some(vgui) = self.vgui_hud.as_mut() {
                vgui.set_bsp_pak(self.loaded_map_pak.clone());
            }
            self.gui.map_stats = prep.map_stats.clone();
            self.light_cache_gen = self.light_cache_gen.wrapping_add(1).max(1);
            if let Some(win) = &self.window {
                win.set_title(&format!("DemForge Studio — {map_name}"));
            }
        }
        if has_models {
            self.model_pack = Arc::clone(&prep.model_pack);
        }

        let tl = Arc::clone(&prep.timeline);
        let clamped_tick = target_tick.clamp(tl.min_tick() as f64, tl.max_tick() as f64);
        let near_start = (clamped_tick - prep.start_tick as f64).abs() <= 4.0;
        let is_stv = tl.is_stv;
        self.current_demo_fp = prep.demo_fp;
        self.current_demo_pov = prep.pov_only;
        self.seed_submodel_suppress_tick = prep.seed_submodel_suppress_tick.clone();
        self.seed_prop_suppress_tick = prep.seed_prop_suppress_tick.clone();
        self.seed_prop_light_cache.clear();
        self.seed_prop_light_cache
            .resize(self.seed_prop_suppress_tick.len(), EntityLightCache::default());
        self.pov_pvs_cluster = -2;
        self.pov_pvs_bits.clear();
        if near_start {
            self.ragdoll_cache = prep.ragdoll_cache.clone();
            self.decal_cache = prep.decal_cache.clone();
            if let Some(pm) = prep.particle_mgr.take() {
                self.particle_mgr = pm;
            } else {
                self.particle_mgr.clear();
            }
        } else {
            self.ragdoll_cache.clear();
            self.decal_cache.clear();
            self.particle_mgr.clear();
        }
        self.vm_particle_mgr.clear();
        self.player_anim_states = [PlayerAnimState::default(); 128];
        self.pov_barrel_vel = 0.0;
        self.pov_barrel_angle = 0.0;
        self.pov_barrel_last_tick_f = -1e9;
        self.pov_barrel_eid = 0;
        self.cur_tick = clamped_tick;
        self.highlight_cursor = -1;
        self.gui.seq_play_index = clip_idx;
        self.gui.selected_clip_id = Some(clip.id);
        self.gui.current_demo_path = Some(clip.demo_path.clone());
        self.cam_mode = if is_stv {
            CameraMode::Free
        } else {
            CameraMode::Pov
        };
        tl.sample_into_with_interp(self.cur_tick, self.cl_interp_secs, &mut self.sampled);
        if self.sampled.pov_origin != [0.0; 3] {
            self.free_pos = self.sampled.pov_origin;
            self.free_pitch = self.sampled.pov_angles[0];
            self.free_yaw = self.sampled.pov_angles[1];
        }
        self.timeline = Some(tl);
        self.egui_dirty = true;
        true
    }

    /// Seek to `(clip_idx, target_tick)` in the Sequence montage — 0.0 ms when hot in VRAM,
    /// seamlessly falling back to the async streaming loader when Cold.
    fn seek_sequence_position(&mut self, clip_idx: usize, target_tick: f64) {
        if clip_idx >= self.gui.sequence.len() {
            return;
        }
        self.gui.seq_play_index = clip_idx;
        self.gui.selected_clip_id = Some(self.gui.sequence[clip_idx].id);
        if !self.try_activate_prepared_clip(clip_idx, target_tick) {
            let path = self.gui.sequence[clip_idx].demo_path.clone();
            self.request_load_demo(path, Some(target_tick));
        }
    }

    /// Spacebar / transport Play-Pause aware of both single-Demo and unified Sequence Timeline mode.
    fn toggle_play_or_sequence(&mut self) {
        if self.gui.timeline_mode == TimelineViewMode::Sequence && !self.gui.sequence.is_empty() {
            if self.gui.playing_sequence && self.playing {
                self.playing = false;
            } else {
                let idx = self.gui.seq_play_index.min(self.gui.sequence.len() - 1);
                let clip = self.gui.sequence[idx].clone();
                let on_clip = self.gui.current_demo_path.as_ref() == Some(&clip.demo_path)
                    && self.cur_tick >= clip.start_tick as f64 - 2.0
                    && self.cur_tick < clip.end_tick as f64 - 1.0;
                self.gui.playing_sequence = true;
                self.playing = true;
                if !on_clip {
                    self.seek_sequence_position(idx, clip.start_tick as f64);
                }
            }
        } else {
            self.playing = !self.playing;
        }
        self.egui_dirty = true;
    }

    fn jump_to_sequence_clip(&mut self, clip_id: u64) {
        let Some(idx) = self.gui.sequence.iter().position(|c| c.id == clip_id) else {
            return;
        };
        let start_tick = self.gui.sequence[idx].start_tick as f64;
        self.seek_sequence_position(idx, start_tick);
    }

    fn export_current_vdm(&mut self) {
        let Some(path) = self.gui.current_demo_path.clone() else {
            return;
        };
        let mut cfg = AnalyzerConfig::default();
        cfg.mode = ScanMode::FullSpatial;
        cfg.pov_only = self.gui.pov_highlights_only;
        match analyze_file(&path, &cfg) {
            Ok(report) => {
                let dest = path.with_extension("vdm");
                match std::fs::write(&dest, render_vdm(&report)) {
                    Ok(()) => self.gui.set_toast(format!(
                        "Exported {}",
                        dest.file_name().unwrap_or_default().to_string_lossy()
                    )),
                    Err(e) => self.gui.set_toast(format!("VDM write failed: {e}")),
                }
            }
            Err(e) => self.gui.set_toast(format!("Analyze failed: {e}")),
        }
    }

    fn export_current_json(&mut self) {
        let Some(path) = self.gui.current_demo_path.clone() else {
            return;
        };
        let mut cfg = AnalyzerConfig::default();
        cfg.mode = ScanMode::FullSpatial;
        cfg.pov_only = self.gui.pov_highlights_only;
        match analyze_file(&path, &cfg) {
            Ok(report) => {
                let dest = path.with_extension("timeline.json");
                match std::fs::write(&dest, render_json(&[report])) {
                    Ok(()) => self.gui.set_toast(format!(
                        "Exported {}",
                        dest.file_name().unwrap_or_default().to_string_lossy()
                    )),
                    Err(e) => self.gui.set_toast(format!("JSON write failed: {e}")),
                }
            }
            Err(e) => self.gui.set_toast(format!("Analyze failed: {e}")),
        }
    }

    fn export_sequence_vdm(&mut self) {
        if self.gui.sequence.is_empty() {
            return;
        }
        let target_demo = self
            .gui
            .current_demo_path
            .clone()
            .unwrap_or_else(|| self.gui.sequence[0].demo_path.clone());
        let clips: Vec<SequenceClip> = self
            .gui
            .sequence
            .iter()
            .filter(|c| c.demo_path == target_demo)
            .cloned()
            .collect();
        if clips.is_empty() {
            self.gui
                .set_toast("No sequence clips belong to the active demo");
            return;
        }
        let dest = target_demo.with_extension("vdm");
        match std::fs::write(&dest, render_sequence_vdm(&clips)) {
            Ok(()) => self.gui.set_toast(format!(
                "Exported Sequence VDM -> {}",
                dest.file_name().unwrap_or_default().to_string_lossy()
            )),
            Err(e) => self.gui.set_toast(format!("Sequence VDM write failed: {e}")),
        }
    }

    fn export_sequence_json(&mut self) {
        if self.gui.sequence.is_empty() {
            return;
        }
        let dest = self.gui.browser_dir.join("demforge_sequence.json");
        match std::fs::write(&dest, render_sequence_json(&self.gui.sequence)) {
            Ok(()) => self.gui.set_toast(format!(
                "Exported Sequence -> {}",
                dest.file_name().unwrap_or_default().to_string_lossy()
            )),
            Err(e) => self.gui.set_toast(format!("Sequence JSON write failed: {e}")),
        }
    }

    fn update_and_render(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let prof_frame = demforge::prof::enabled() && self.bench_frames.is_some() && self.bench_start.is_some();
        let gap_ns = if let Some(prev_end) = self.bench_last_end {
            now.duration_since(prev_end).as_nanos() as u64
        } else {
            0
        };
        let dt = now.duration_since(self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;

        // Auto-expire status toast after 4.5s
        if self.gui.status_toast.is_some() {
            self.gui.toast_age_secs += dt as f32;
            if self.gui.toast_age_secs > 4.5 {
                self.gui.status_toast = None;
                self.egui_dirty = true;
            }
        }

        self.poll_async_workers();
        self.tick_sequence_prefetch();

        if self.gui.sequence.is_empty() && self.gui.playing_sequence {
            self.gui.playing_sequence = false;
        }
        // Advance playback (Sequence mode or normal continuous playback)
        if let Some(tl) = &self.timeline {
            if self.gui.playing_sequence && !self.gui.sequence.is_empty() {
                let idx = self.gui.seq_play_index.min(self.gui.sequence.len() - 1);
                let clip = self.gui.sequence[idx].clone();
                if self.gui.current_demo_path.as_ref() == Some(&clip.demo_path) {
                    if self.playing {
                        let tick_dt = tl.tick_interval.max(0.001) as f64;
                        self.cur_tick += (dt * clip.speed as f64) / tick_dt;
                        if self.cur_tick >= clip.end_tick as f64 {
                            let overshoot_s = ((self.cur_tick - clip.end_tick as f64) * tick_dt)
                                / clip.speed.max(0.05) as f64;
                            let next_idx = idx + 1;
                            if next_idx < self.gui.sequence.len() {
                                let next_clip = &self.gui.sequence[next_idx];
                                let next_tick = (next_clip.start_tick as f64
                                    + (overshoot_s * next_clip.speed as f64) / tick_dt)
                                    .clamp(
                                        next_clip.start_tick as f64,
                                        next_clip.end_tick as f64,
                                    );
                                self.seek_sequence_position(next_idx, next_tick);
                            } else {
                                self.cur_tick = clip.end_tick as f64;
                                self.gui.playing_sequence = false;
                                self.playing = false;
                                self.gui.set_toast("Sequence playback finished");
                                self.egui_dirty = true;
                            }
                        }
                    }
                }
            } else if self.playing {
                let speed = SPEEDS[self.speed_idx];
                self.cur_tick += (dt * speed) / tl.tick_interval.max(0.001) as f64;
                if self.cur_tick > tl.max_tick() as f64 {
                    self.cur_tick = tl.min_tick() as f64;
                }
            }
        }

        let t_samp = if prof_frame { Some(Instant::now()) } else { None };
        if let Some(tl) = &self.timeline {
            tl.sample_into_with_interp(self.cur_tick, self.cl_interp_secs, &mut self.sampled);
        }
        let sample_ns = t_samp.map_or(0, |t| t.elapsed().as_nanos() as u64);

        // Free-Cam flight (only when a demo is open & not typing into an egui text box)
        if self.timeline.is_some()
            && self.cam_mode == CameraMode::Free
            && !self.egui_ctx.egui_wants_keyboard_input()
        {
            let mut move_speed = self.gui.fly_speed;
            if self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight) {
                move_speed *= 3.0;
            }
            let fwd = source_angles_forward(self.free_pitch, self.free_yaw);
            let right = source_angles_right(self.free_yaw);
            let step = move_speed * dt as f32;
            if self.keys.contains(&KeyCode::KeyW) {
                for k in 0..3 {
                    self.free_pos[k] += fwd[k] * step;
                }
            }
            if self.keys.contains(&KeyCode::KeyS) {
                for k in 0..3 {
                    self.free_pos[k] -= fwd[k] * step;
                }
            }
            if self.keys.contains(&KeyCode::KeyD) {
                for k in 0..3 {
                    self.free_pos[k] += right[k] * step;
                }
            }
            if self.keys.contains(&KeyCode::KeyA) {
                for k in 0..3 {
                    self.free_pos[k] -= right[k] * step;
                }
            }
            if self.keys.contains(&KeyCode::Space) || self.keys.contains(&KeyCode::KeyE) {
                self.free_pos[2] += step;
            }
            if self.keys.contains(&KeyCode::ControlLeft) || self.keys.contains(&KeyCode::KeyQ) {
                self.free_pos[2] -= step;
            }
        }

        // Run egui NLE layout pass (reuses cached primitives across high-FPS frames!).
        // - In fullscreen `--no-gui` mode with VGUI2 active and no pending input, skip egui completely!
        // - With Studio GUI visible, rebuild immediately on input/state changes, and cap passive
        //   playback chrome updates (playhead/timecode/Players tab) to ~30 Hz (~33.3 ms).
        let t_egui = if prof_frame { Some(Instant::now()) } else { None };
        let egui_legacy_dmg = !self.gui.vgui_hud_active && self.gui.has_active_damage_numbers;
        let egui_fullscreen_idle = !self.gui.visible
            && self.gui.vgui_hud_active
            && self.egui_gen > 0
            && !self.egui_dirty
            && self.gui.loading_message.is_none()
            && self.timeline.is_some()
            && self.screenshot.is_none();
        let need_egui = if egui_fullscreen_idle {
            false
        } else {
            self.egui_dirty
                || self.egui_gen == 0
                || egui_legacy_dmg
                || self.gui.loading_message.is_some()
                || self.timeline.is_none()
                || self.screenshot.is_some()
                || (self.gui.visible
                    && self.sampled.tick != self.egui_last_tick
                    && now.duration_since(self.egui_last_run).as_micros() >= 33_333)
        };

        let (egui_textures_delta, actions) = if need_egui {
            self.egui_dirty = false;
            self.egui_last_tick = self.sampled.tick;
            self.egui_last_run = now;
            let win = self.window.as_ref().unwrap();
            let egui_state = self.egui_state.as_mut().unwrap();
            let raw_input = egui_state.take_egui_input(win);
            let mut ui_actions = None;
            let tl_ref = self.timeline.as_deref();
            let bsp_tree_ref = self.renderer.as_ref().map(|r| r.bsp_tree());
            let free_pose = CameraPoseInput {
                free_pos: self.free_pos,
                free_pitch: self.free_pitch,
                free_yaw: self.free_yaw,
            };
            let full_output = self.egui_ctx.run_ui(raw_input, |ui| {
                ui_actions = Some(build_ui(
                    ui,
                    &mut self.gui,
                    tl_ref,
                    &self.sampled,
                    self.cur_tick,
                    self.playing,
                    self.speed_idx,
                    self.cam_mode,
                    self.follow_entity,
                    free_pose,
                    bsp_tree_ref,
                    self.vsync,
                ));
            });
            egui_state.handle_platform_output(win, full_output.platform_output);
            let ppp = full_output.pixels_per_point;
            self.cached_egui_prims = self.egui_ctx.tessellate(full_output.shapes, ppp);
            let (fb_w, fb_h) = self
                .renderer
                .as_ref()
                .map(|r| r.extent())
                .unwrap_or((1600, 900));
            self.cached_egui_screen = [fb_w as f32 / ppp, fb_h as f32 / ppp];
            self.cached_egui_ppp = ppp;
            self.egui_gen = self.egui_gen.wrapping_add(1).max(1);
            let act = ui_actions.unwrap_or_default();
            self.last_viewport_rect = act.viewport_rect_points;
            (Some(full_output.textures_delta), act)
        } else {
            let mut act = demforge::gui::GuiActions::default();
            act.viewport_rect_points = self.last_viewport_rect;
            (None, act)
        };
        let screen_points = self.cached_egui_screen;
        let ppp = self.cached_egui_ppp;

        // Apply UI actions immediately
        if let Some(t) = actions.seek_tick {
            self.egui_dirty = true;
            self.cur_tick = t;
            self.gui.playing_sequence = false;
            if let Some(tl) = &self.timeline {
                tl.sample_into_with_interp(self.cur_tick, self.cl_interp_secs, &mut self.sampled);
            }
        }
        if let Some((clip_idx, target_tick)) = actions.seek_sequence_pos {
            self.egui_dirty = true;
            self.seek_sequence_position(clip_idx, target_tick);
        }
        if actions.toggle_play {
            self.toggle_play_or_sequence();
        }
        if let Some(idx) = actions.set_speed_idx {
            self.speed_idx = idx.min(SPEEDS.len() - 1);
        }
        if let Some(mode) = actions.set_cam_mode {
            if mode == CameraMode::Free
                && self.cam_mode != CameraMode::Free
                && self.sampled.pov_origin != [0.0; 3]
            {
                self.free_pos = self.sampled.pov_origin;
                self.free_pitch = self.sampled.pov_angles[0];
                self.free_yaw = self.sampled.pov_angles[1];
            }
            if mode != CameraMode::Free {
                self.set_cursor_grab(false);
            }
            self.cam_mode = mode;
        }
        if actions.snap_free_to_pov && self.sampled.pov_origin != [0.0; 3] {
            self.free_pos = self.sampled.pov_origin;
            self.free_pitch = self.sampled.pov_angles[0];
            self.free_yaw = self.sampled.pov_angles[1];
            self.cam_mode = CameraMode::Free;
        }
        if let Some(eid) = actions.follow_entity {
            self.follow_entity = eid;
            self.cam_mode = CameraMode::Follow;
        }
        if let Some(dir) = actions.jump_highlight_dir {
            self.jump_highlight(dir);
            if let Some(tl) = &self.timeline {
                tl.sample_into_with_interp(self.cur_tick, self.cl_interp_secs, &mut self.sampled);
            }
        }
        if actions.toggle_vsync {
            self.vsync = !self.vsync;
            if let Some(r) = self.renderer.as_mut() {
                r.set_vsync(self.vsync);
            }
        }
        if let Some(vp) = actions.set_visual_preset {
            self.gui.visual_preset = vp;
            self.sync_visual_assets(false);
            self.gui
                .set_toast(format!("Visual preset: {}", vp.label()));
        }
        if let Some(name) = actions.save_custom_preset {
            match save_named_preset(&name, &self.gui.visual_custom) {
                Ok(path) => {
                    self.gui.saved_presets = list_saved_presets();
                    self.gui.set_toast(format!("Saved preset -> {}", path.display()));
                }
                Err(e) => self.gui.set_toast(format!("Save preset error: {e}")),
            }
        }
        if let Some(name) = actions.load_custom_preset {
            match load_named_preset(&name) {
                Ok(cfg) => {
                    self.gui.visual_custom = cfg;
                    self.gui.custom_preset_name = name.clone();
                    self.gui.visual_preset = VisualPreset::Custom;
                    self.sync_visual_assets(true);
                    self.gui.set_toast(format!("Loaded preset: {name}"));
                }
                Err(e) => self.gui.set_toast(format!("Load preset error: {e}")),
            }
        }
        if let Some(name) = actions.delete_custom_preset {
            match delete_named_preset(&name) {
                Ok(()) => {
                    self.gui.saved_presets = list_saved_presets();
                    self.gui.set_toast(format!("Deleted preset: {name}"));
                }
                Err(e) => self.gui.set_toast(format!("Delete preset error: {e}")),
            }
        }
        if actions.refresh_visual_presets {
            self.gui.saved_presets = list_saved_presets();
        }
        if let Some(lut_path) = actions.apply_custom_lut {
            self.gui.visual_custom.custom_lut_path = lut_path;
            self.apply_custom_lut_from_config(true);
        }
        if actions.create_starter_post_shader {
            match write_starter_post_shader() {
                Ok(path) => {
                    self.gui.visual_custom.custom_post_shader =
                        path.to_string_lossy().into_owned();
                    self.reload_custom_post_shader(true);
                }
                Err(e) => {
                    self.gui.custom_shader_status = Some(Err(e.clone()));
                    self.gui.set_toast(format!("Starter shader error: {e}"));
                }
            }
        }
        if actions.reload_custom_post_shader {
            self.reload_custom_post_shader(true);
        }
        if actions.clear_custom_post_shader {
            self.gui.visual_custom.custom_post_shader.clear();
            if let Some(r) = self.renderer.as_mut() {
                let _ = r.set_user_post_shader_spv(None);
            }
            self.gui.custom_shader_status = None;
        }
        if actions.reset_pt_accum {
            if let Some(r) = self.renderer.as_mut() {
                r.reset_pt_accum();
            }
        }
        if actions.copy_preset_cfg {
            self.egui_ctx
                .copy_text(self.gui.visual_custom.to_cfg_string());
            self.gui
                .set_toast("Copied Custom preset .cfg diff to clipboard");
        }
        if actions.toggle_pov_filter {
            self.prepared_clips.clear();
            self.active_prefetch = None;
            if let Some(p) = self.gui.current_demo_path.clone() {
                if let Ok(tl_new) = DemoTimeline::load_arc(&p, self.gui.pov_highlights_only) {
                    let fp = demforge::cache::file_fingerprint(&p);
                    if let Some(f) = fp {
                        self.push_timeline_lru(p, f, self.gui.pov_highlights_only, Arc::clone(&tl_new));
                    }
                    self.current_demo_pov = self.gui.pov_highlights_only;
                    self.timeline = Some(tl_new);
                    self.highlight_cursor = -1;
                }
            }
        }
        if actions.export_vdm {
            self.export_current_vdm();
        }
        if actions.export_json {
            self.export_current_json();
        }
        if actions.export_sequence_vdm {
            self.export_sequence_vdm();
        }
        if actions.export_sequence_json {
            self.export_sequence_json();
        }
        if let Some(dir) = actions.navigate_dir {
            self.navigate_browser(dir);
        }
        if actions.refresh_dir {
            let dir = self.gui.browser_dir.clone();
            self.navigate_browser(dir);
        }
        if let Some(new_tf) = actions.set_tf_dir {
            self.models_lru.clear();
            self.map_meta_cache.clear();
            self.prepared_clips.clear();
            self.failed_prefetch_clips.clear();
            self.active_prefetch = None;
            if let Some(r) = self.renderer.as_mut() {
                r.cancel_standby_world();
                r.cancel_standby_demo();
                r.reset_base_char_cache();
            }
            self.hud_rx = Some(spawn_hud_preload(new_tf.clone()));
            self.gui.discovered_huds = VguiFs::discover_custom_huds(&new_tf);
            self.vgui_rx = Some(spawn_vgui_preload(
                new_tf.clone(),
                self.gui.hud_profile.clone(),
                self.gui.hud_minmode,
                None,
            ));
            self.gui.vgui_hud_active = true;
            self.particle_rx = Some(spawn_particle_preload(new_tf.clone()));
            self.gui.tf_dir = Some(new_tf.clone());
            self.gui.tf_dir_input = new_tf.to_string_lossy().into_owned();
            self.audio.set_tf_dir(&new_tf);
            let dir = self.gui.browser_dir.clone();
            self.navigate_browser(dir);
            self.spawn_class_model_loader(new_tf);
            self.gui.set_toast("Updated TF2 assets directory");
        }
        if let Some(new_prof) = actions.set_hud_profile {
            self.gui.hud_profile = new_prof.clone();
            if let Some(tf_dir) = self.gui.tf_dir.clone() {
                self.vgui_rx = Some(spawn_vgui_preload(
                    tf_dir,
                    new_prof.clone(),
                    self.gui.hud_minmode,
                    Some(format!("Loaded VGUI2 HUD: {}", new_prof.label())),
                ));
                self.gui.vgui_hud_active = true;
            }
        }
        if let Some(mm) = actions.set_hud_minmode {
            self.gui.hud_minmode = mm;
            if let Some(tf_dir) = self.gui.tf_dir.clone() {
                self.vgui_rx = Some(spawn_vgui_preload(
                    tf_dir,
                    self.gui.hud_profile.clone(),
                    mm,
                    Some(if mm {
                        "VGUI2 HUD: Minmode ON".to_owned()
                    } else {
                        "VGUI2 HUD: Minmode OFF".to_owned()
                    }),
                ));
                self.gui.vgui_hud_active = true;
            }
        }
        if actions.reload_vgui_hud {
            if let Some(tf_dir) = self.gui.tf_dir.clone() {
                self.gui.discovered_huds = VguiFs::discover_custom_huds(&tf_dir);
                self.vgui_rx = Some(spawn_vgui_preload(
                    tf_dir,
                    self.gui.hud_profile.clone(),
                    self.gui.hud_minmode,
                    Some(format!(
                        "Reloaded VGUI2 HUD: {}",
                        self.gui.hud_profile.label()
                    )),
                ));
                self.gui.vgui_hud_active = true;
            }
        }
        if self.gui.show_tf2_hud && self.vgui_hud.is_none() && self.vgui_rx.is_none() {
            if let Some(tf_dir) = self.gui.tf_dir.clone() {
                self.vgui_rx = Some(spawn_vgui_preload(
                    tf_dir,
                    self.gui.hud_profile.clone(),
                    self.gui.hud_minmode,
                    None,
                ));
                self.gui.vgui_hud_active = true;
            }
        }
        if actions.resort_demos {
            sort_demos(&mut self.gui.demo_entries, self.gui.sort_mode);
        }
        if actions.start_batch_scan {
            self.start_batch_scan();
        }
        if actions.mark_in_now {
            self.gui.mark_in = Some(self.cur_tick as i32);
            self.gui
                .set_toast(format!("Mark In set at tick {}", self.cur_tick as i32));
        }
        if actions.mark_out_now {
            self.gui.mark_out = Some(self.cur_tick as i32);
            self.gui
                .set_toast(format!("Mark Out set at tick {}", self.cur_tick as i32));
        }
        if actions.clear_in_out {
            self.gui.mark_in = None;
            self.gui.mark_out = None;
        }
        if actions.add_range_clip {
            if let Some(tl) = &self.timeline {
                let start = self
                    .gui
                    .mark_in
                    .unwrap_or_else(|| (self.cur_tick as i32 - 132).max(tl.min_tick()));
                let end = self
                    .gui
                    .mark_out
                    .unwrap_or_else(|| (self.cur_tick as i32 + 132).min(tl.max_tick()));
                let idx = self.gui.sequence.len() + 1;
                self.add_clip_to_sequence(start, end, format!("Cut #{idx}"), 1);
            }
        }
        if let Some(hl_idx) = actions.add_highlight_clip {
            if let Some(hl) = self
                .timeline
                .as_ref()
                .and_then(|t| t.highlights.get(hl_idx))
                .cloned()
            {
                let tag = match hl.kind {
                    HighlightKind::Airshot | HighlightKind::AirHeadshot => 3,
                    HighlightKind::MultiKill => 2,
                    _ => 0,
                };
                let start = (hl.start_tick - 132).max(0);
                let end = hl.end_tick + 99;
                let lbl = format!("{}: {}", hl.kind.as_str(), hl.attacker);
                self.add_clip_to_sequence(start, end, lbl, tag);
            }
        }
        if actions.add_all_highlights_to_seq {
            let items: Vec<(i32, i32, String)> = self
                .timeline
                .as_ref()
                .map(|t| {
                    t.highlights
                        .iter()
                        .map(|h| {
                            (
                                (h.start_tick - 132).max(t.min_tick()),
                                (h.end_tick + 99).min(t.max_tick()),
                                format!("{}: {}", h.kind.as_str(), h.attacker),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            let count = items.len();
            for (a, b, lbl) in items {
                self.add_clip_to_sequence(a, b, lbl, 0);
            }
            if count > 0 {
                self.gui.right_tab = RightTab::Sequence;
                self.gui
                    .set_toast(format!("Added {count} highlights to Sequence"));
            }
        }
        if let Some(cid) = actions.jump_sequence_clip {
            self.jump_to_sequence_clip(cid);
        }
        if actions.toggle_play_sequence {
            if self.gui.playing_sequence && self.playing {
                self.gui.playing_sequence = false;
                self.playing = false;
            } else if !self.gui.sequence.is_empty() {
                self.gui.timeline_mode = TimelineViewMode::Sequence;
                self.gui.playing_sequence = true;
                self.gui.seq_play_index = 0;
                self.playing = true;
                let start_tick = self.gui.sequence[0].start_tick as f64;
                self.seek_sequence_position(0, start_tick);
            }
            self.egui_dirty = true;
        }
        if let Some(new_demo) = actions.load_demo {
            self.gui.playing_sequence = false;
            self.request_load_demo(new_demo, None);
        }

        // Compute active camera & viewport rectangle in physical pixels
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        if let Some(mut delta) = egui_textures_delta {
            if let Err(e) = renderer.update_egui_textures(&delta) {
                eprintln!("egui texture upload error: {e}");
            }
            delta.clear();
        }
        let egui_ns = t_egui.map_or(0, |t| t.elapsed().as_nanos() as u64);

        let (fb_w, fb_h) = renderer.extent();
        let render_scene = self.timeline.is_some();
        let viewport_px = if !self.gui.visible {
            None // Fullscreen 3D monitor!
        } else {
            actions
                .viewport_rect_points
                .map(|r| [r.min.x * ppp, r.min.y * ppp, r.width() * ppp, r.height() * ppp])
        };

        let (vp_w, vp_h) = if let Some(vp) = viewport_px {
            (vp[2].max(1.0), vp[3].max(1.0))
        } else {
            (fb_w.max(1) as f32, fb_h.max(1) as f32)
        };
        let aspect = vp_w / vp_h;

        if self.cam_mode == CameraMode::Follow {
            if let Some(p) = self
                .sampled
                .players
                .iter()
                .find(|p| p.entity_id == self.follow_entity && p.is_alive())
                .or_else(|| self.sampled.players.iter().find(|p| p.is_alive()))
            {
                self.follow_entity = p.entity_id;
            }
        }
        let (mut cam_pos, cam_pitch, cam_yaw, active_fov, pov_zoomed) = resolve_active_camera(
            self.cam_mode,
            &self.sampled,
            self.follow_entity,
            CameraPoseInput {
                free_pos: self.free_pos,
                free_pitch: self.free_pitch,
                free_yaw: self.free_yaw,
            },
            self.gui.fov_deg,
        );

        // Compute exact camera basis for seamless far-plane skybox ray projection
        let cam_fwd = source_angles_forward(cam_pitch, cam_yaw);

        // In `OBS_MODE_CHASE` (5) and `OBS_MODE_DEATHCAM` / `OBS_MODE_FREEZECAM` (1 | 2),
        // `pov_origin` sits at the observed player's eye pivot (or corpse dead-eye pivot); pull
        // back along `-cam_fwd` matching Valve `CalcChaseCamView` / `CalcDeathCamView`
        // (`c_baseplayer.cpp:1590, 1780`) clamped against solid BSP brushes so third-person
        // spectating and deathcam never clip walls or floors.
        if self.cam_mode == CameraMode::Pov
            && ((self.sampled.pov_obs_mode == 5 && self.sampled.pov_obs_target != 0)
                || matches!(self.sampled.pov_obs_mode, 1 | 2))
        {
            let chase_dist = if self.sampled.pov_obs_mode == 5 {
                96.0f32
            } else {
                // Smoothly pull back from `CHASE_CAM_DISTANCE_MIN * 2` (32 HU) to `CHASE_CAM_DISTANCE_MAX` (96 HU)
                // at `48 HU/s` matching `C_BasePlayer::CalcDeathCamView` (`c_baseplayer.cpp:1780`).
                let age = self
                    .timeline
                    .as_ref()
                    .map(|tl| tl.deathcam_age_secs(self.cur_tick))
                    .unwrap_or(1.5);
                (32.0 + age * 48.0).clamp(32.0, 96.0)
            };
            let desired = [
                cam_pos[0] - cam_fwd[0] * chase_dist,
                cam_pos[1] - cam_fwd[1] * chase_dist,
                cam_pos[2] - cam_fwd[2] * chase_dist,
            ];
            let frac = renderer
                .bsp_tree()
                .trace_brush_ray(cam_pos, desired)
                .map(|(t, _)| (t - 10.0 / chase_dist).clamp(0.0, 1.0))
                .unwrap_or(1.0);
            cam_pos = [
                cam_pos[0] - cam_fwd[0] * (chase_dist * frac),
                cam_pos[1] - cam_fwd[1] * (chase_dist * frac),
                cam_pos[2] - cam_fwd[2] * (chase_dist * frac),
            ];
        }

        // Update native low-latency PipeWire/ALSA audio engine with exact current camera pose!
        if let Some(tl) = &self.timeline {
            let eff_speed = if self.gui.playing_sequence && !self.gui.sequence.is_empty() {
                let idx = self.gui.seq_play_index.min(self.gui.sequence.len() - 1);
                self.gui.sequence[idx].speed
            } else {
                SPEEDS[self.speed_idx] as f32
            };
            self.audio.update(AudioFrameInput {
                timeline: tl,
                sampled: &self.sampled,
                cur_tick: self.cur_tick,
                playing: self.playing,
                playback_speed: eff_speed,
                cam_pos,
                cam_yaw,
                cam_mode: self.cam_mode,
                follow_entity: self.follow_entity,
                item_schema: &self.model_pack.item_schema,
                bsp_tree: Some(renderer.bsp_tree()),
                config: &self.gui.audio,
            });
        } else {
            self.audio.poll_idle();
        }
        self.gui.audio_telemetry = self.audio.telemetry();

        let view = Mat4::look_from_source_angles(cam_pos, cam_pitch, cam_yaw);
        let proj = Mat4::perspective_reverse_z_vk(active_fov, aspect, 4.0);
        let view_proj = proj.mul(view);
        let mut cam_right = cross3(cam_fwd, [0.0, 0.0, 1.0]);
        let rlen = len3(cam_right);
        if rlen < 1e-5 {
            cam_right = [0.0, -1.0, 0.0];
        } else {
            cam_right = [cam_right[0] / rlen, cam_right[1] / rlen, cam_right[2] / rlen];
        }
        let cam_up = cross3(cam_right, cam_fwd);
        let tan_half = (active_fov.to_radians() * 0.5).tan();
        let sky_basis = SkyCamBasis {
            fwd: cam_fwd,
            right_scaled: [
                cam_right[0] * tan_half * aspect,
                cam_right[1] * tan_half * aspect,
                cam_right[2] * tan_half * aspect,
            ],
            up_scaled: [
                cam_up[0] * tan_half,
                cam_up[1] * tan_half,
                cam_up[2] * tan_half,
            ],
        };

        let sky3d_view = renderer.sky_camera().map(|sc| {
            let inv_s = 1.0 / sc.scale.max(1.0);
            let sky_cam_pos = [
                sc.origin[0] + cam_pos[0] * inv_s,
                sc.origin[1] + cam_pos[1] * inv_s,
                sc.origin[2] + cam_pos[2] * inv_s,
            ];
            let s_view = Mat4::look_from_source_angles(sky_cam_pos, cam_pitch, cam_yaw);
            let s_proj = Mat4::perspective_reverse_z_vk(active_fov, aspect, 1.0);
            Sky3dView {
                view_proj: s_proj.mul(s_view),
                cam_pos: sky_cam_pos,
            }
        });

        // Build animated TF2 mercenary models + live m_nBody bodygroups + multi-stance weapons
        // + cosmetics/hats + POV viewmodel + dynamic props/buildings/payload + projectiles
        // + real-time Combat FX, ground contact shadows, & dynamic point lights!
        self.submodel_draws.clear();
        self.model_draws.clear();
        self.viewmodel_draws.clear();
        self.glow_draws.clear();
        self.player_shadow_casters.clear();
        self.bone_mats.clear();
        self.fx_verts.clear();
        self.vm_fx_verts.clear();
        self.player_muzzle_cp0.fill(None);
        self.player_burn_mask = 0;
        self.dlights.clear();
        self.instances.clear();

        let tick_interval = self
            .timeline
            .as_ref()
            .map(|tl| tl.tick_interval)
            .unwrap_or(0.015);
        let time_secs = (self.cur_tick * tick_interval as f64) as f32;
        let mut vm_view_proj: Option<Mat4> = None;

        let mut players_light_ns = 0u64;
        let mut players_anim_ns = 0u64;
        let mut ragdolls_ns = 0u64;
        let mut viewmodel_ns = 0u64;
        let mut projectiles_ns = 0u64;
        let mut dyn_props_light_ns = 0u64;
        let mut dyn_props_other_ns = 0u64;
        let mut decals_ns = 0u64;
        let mut combat_fx_ns = 0u64;
        let mut map_fx_ns = 0u64;
        let mut portrait_ns = 0u64;
        let mut vgui_ns = 0u64;
        let mut players_lit = 0u64;
        let mut props_lit = 0u64;

        if render_scene {
            let bsp_tree = renderer.bsp_tree();
            let bsp_env = *renderer.bsp_env();
            let frame_frustum = Frustum::from_view_proj(view_proj);

            // O(log N) lookup of recent TF2 jump/firing/reload animation events across all players
            // (deterministic during normal playback, slow-mo, pause, reverse, and timeline scrubbing!)
            let mut player_gestures = [PlayerGestureInput::default(); 128];
            let mut atk_parity = [0u8; 128];
            let mut last_atk1_tick = [i32::MIN / 2; 128];
            let mut atk1_burst_start = [i32::MIN / 2; 128];
            let mut healing_mask = 0u128;
            for beam in &self.sampled.medibeams {
                if beam.target_entity == 0 {
                    continue;
                }
                let h = beam.healer_entity as usize;
                if h >= 1 && h < 128 {
                    healing_mask |= 1u128 << h;
                }
            }
            let entity_tick = self.sampled.entity_tick_f;
            let entity_tick_i = entity_tick.floor() as i32;
            let pov_eid_u8 = self
                .timeline
                .as_ref()
                .and_then(|tl| tl.pov_entity_id)
                .map(|e| e as u8);
            let mut player_tick_by_eid = [entity_tick; 128];
            let mut min_player_tick_i = entity_tick_i;
            for (p, &pt) in self
                .sampled
                .players
                .iter()
                .zip(self.sampled.player_ticks_f.iter())
            {
                let eid = p.entity_id as usize;
                if eid < 128 {
                    player_tick_by_eid[eid] = pt;
                    min_player_tick_i = min_player_tick_i.min(pt.floor() as i32);
                }
            }
            if let Some(pe) = pov_eid_u8 {
                if (pe as usize) < 128 {
                    player_tick_by_eid[pe as usize] = self.cur_tick;
                }
            }
            let lookback_ticks = ((2.6 / tick_interval.max(0.005)).ceil() as i32).max(16);
            let cur_tick_i = self.cur_tick.floor() as i32;
            if let Some(tl) = &self.timeline {
                for ev in tl.anim_events_in_range(min_player_tick_i - lookback_ticks, cur_tick_i) {
                    let eid = ev.entity_id as usize;
                    if eid == 0 || eid >= 128 {
                        continue;
                    }
                    let ref_tick = player_tick_by_eid[eid];
                    let elapsed = ((ref_tick - ev.tick as f64) * tick_interval as f64) as f32;
                    if elapsed < 0.0 {
                        continue;
                    }
                    let g = &mut player_gestures[eid];
                    match ev.kind() {
                        PlayerAnimEventKind::Jump => {
                            g.jump_elapsed = Some(elapsed);
                        }
                        PlayerAnimEventKind::DoubleJump => {
                            if g.jump_elapsed.is_none() {
                                g.jump_elapsed = Some(elapsed);
                            }
                            g.jump_gesture = Some((JumpGestureKind::DoubleJump, elapsed));
                        }
                        PlayerAnimEventKind::JumpLand => {
                            g.jump_gesture = Some((JumpGestureKind::JumpLand, elapsed));
                        }
                        PlayerAnimEventKind::AttackPrimary
                        | PlayerAnimEventKind::AttackPrimarySuper => {
                            atk_parity[eid] = atk_parity[eid].wrapping_add(1);
                            if ev.tick - last_atk1_tick[eid] > 20 {
                                atk1_burst_start[eid] = ev.tick;
                            }
                            last_atk1_tick[eid] = ev.tick;
                            g.action = Some((
                                ActionGestureKind::AttackPrimary,
                                elapsed,
                                atk_parity[eid],
                            ));
                        }
                        PlayerAnimEventKind::AttackSecondary => {
                            g.action = Some((ActionGestureKind::AttackSecondary, elapsed, 0));
                        }
                        PlayerAnimEventKind::AttackPre => {
                            atk1_burst_start[eid] = i32::MIN / 2;
                            g.action = Some((ActionGestureKind::AttackPre, elapsed, 0));
                        }
                        PlayerAnimEventKind::AttackPost => {
                            atk1_burst_start[eid] = i32::MIN / 2;
                            g.action = Some((ActionGestureKind::AttackPost, elapsed, 0));
                        }
                        PlayerAnimEventKind::Reload => {
                            g.action = Some((ActionGestureKind::ReloadStart, elapsed, 0));
                        }
                        PlayerAnimEventKind::ReloadLoop => {
                            g.action = Some((ActionGestureKind::ReloadLoop, elapsed, 0));
                        }
                        PlayerAnimEventKind::ReloadEnd => {
                            g.action = Some((ActionGestureKind::ReloadEnd, elapsed, 0));
                        }
                        PlayerAnimEventKind::Flinch => {}
                    }
                }
            }

            // Bucket `sampled.wearables` by `owner_entity` in O(W) stack arrays so each player
            // visits only its own 0..3 wearables instead of scanning all wearables O(P * W).
            let mut wearable_head = [u16::MAX; 128];
            let mut wearable_next = [u16::MAX; 512];
            let wearable_bucketed = self.gui.show_wearables && self.sampled.wearables.len() <= 512;
            if wearable_bucketed {
                for (wi, wr) in self.sampled.wearables.iter().enumerate().rev() {
                    let oe = wr.owner_entity as usize;
                    if oe < 128 {
                        wearable_next[wi] = wearable_head[oe];
                        wearable_head[oe] = wi as u16;
                    }
                }
            }

            // Precompute exact bitmask of players whose weapon `"muzzle"` attachment may be
            // queried by combat FX this frame (Medigun beams, recent bullet tracers, muzzle flashes)
            // so off-screen players outside the frustum never drop beam/tracer/flash attachment poses.
            let mut muzzle_need_mask: u128 = healing_mask;
            if self.gui.show_combat_fx {
                if let Some(tl) = &self.timeline {
                    let tick_dt_f = tl.tick_interval.max(0.001) as f64;
                    if !tl.tracers.is_empty() {
                        let min_bt = cur_tick_i - (0.06 / tick_dt_f).ceil() as i32 - 1;
                        let max_bt = self.cur_tick.ceil() as i32;
                        let s = tl.tracers.partition_point(|e| e.tick < min_bt);
                        for ev in &tl.tracers[s..] {
                            if ev.tick > max_bt {
                                break;
                            }
                            if (ev.entity_id as usize) < 128 {
                                muzzle_need_mask |= 1u128 << ev.entity_id;
                            }
                        }
                    }
                    if !tl.muzzle_flashes.is_empty() {
                        let min_mf = cur_tick_i - (1.5 / tick_dt_f).ceil() as i32;
                        let max_mf = self.cur_tick.ceil() as i32;
                        let s = tl.muzzle_flashes.partition_point(|e| e.tick < min_mf);
                        for ev in &tl.muzzle_flashes[s..] {
                            if ev.tick > max_mf {
                                break;
                            }
                            if (ev.entity_id as usize) < 128 {
                                muzzle_need_mask |= 1u128 << ev.entity_id;
                            }
                        }
                    }
                }
            }

            // Compute Valve TF2 `CGlowObjectManager` / `CTFHudSpectatorExtras` X-Ray state
            let pov_snap_for_glow = self.sampled.players.iter().find(|p| p.is_pov()).copied();
            let pov_alive_for_glow = pov_snap_for_glow.is_some_and(|p| p.is_alive());
            let pov_team_for_glow = pov_snap_for_glow.map(|p| p.team).unwrap_or(0);
            let pov_class_for_glow = pov_snap_for_glow.map(|p| p.class_id).unwrap_or(0);
            let xray_active = self.cam_mode == CameraMode::Pov
                && pov_team_for_glow >= 2
                && ((!pov_alive_for_glow && self.sampled.pov_obs_mode >= 3)
                    || pov_snap_for_glow.is_some_and(|p| p.is_alive() && p.has_team_glows()));
            let team_glow_rgb = |team: u8| -> [f32; 3] {
                match team {
                    2 => [0.74, 0.23, 0.23], // Valve `CTFGameRules::GetTeamGlowColor(TF_TEAM_RED)`
                    3 => [0.49, 0.66, 0.77], // Valve `CTFGameRules::GetTeamGlowColor(TF_TEAM_BLUE)`
                    _ => [0.76, 0.76, 0.76],
                }
            };

            // Combined parallel pre-pass for player lighting cache misses & `ClassAnimSet::evaluate_pose`:
            // on crowded 24..64 player scenes (`sbmrk`, `sbmrk24`), fans out lighting + skeleton pose
            // evaluation across physical cores in ONE fork-join with 100.000% bit-exact sequential output!
            let mut player_pre_slot = [u8::MAX; 128];
            let mut pre_job_count = 0usize;
            if self.sampled.players.len() >= 6 {
                let t_pre = if prof_frame { Some(Instant::now()) } else { None };
                let mut light_misses = 0usize;
                let mut pose_jobs = 0usize;
                let mut est_bones = self.bone_mats.len();
                for p in &self.sampled.players {
                    if !p.is_alive() || (p.team != 2 && p.team != 3) {
                        continue;
                    }
                    if self.cam_mode == CameraMode::Pov {
                        if p.is_pov()
                            || (self.sampled.pov_obs_mode == 4
                                && self.sampled.pov_obs_target != 0
                                && p.entity_id == self.sampled.pov_obs_target)
                        {
                            continue;
                        }
                        let dx = p.origin[0] - cam_pos[0];
                        let dy = p.origin[1] - cam_pos[1];
                        let dz = (p.origin[2] + 56.0) - cam_pos[2];
                        if dx * dx + dy * dy + dz * dz < 28.0 * 28.0 {
                            continue;
                        }
                    }
                    let raw_invis = p.invis_level();
                    let is_enemy_pov = self.cam_mode == CameraMode::Pov
                        && pov_team_for_glow >= 2
                        && p.team != pov_team_for_glow;
                    let eff_invis = if is_enemy_pov {
                        raw_invis
                    } else {
                        raw_invis.min(0.95)
                    };
                    if eff_invis >= 0.995 {
                        continue;
                    }
                    let is_cloaked = eff_invis > 0.005;
                    let cid = (p.class_id as usize).clamp(1, 9);
                    let is_invuln = p.is_invulnerable();
                    let p_bound_c = [p.origin[0], p.origin[1], p.origin[2] + 44.0];
                    let eid_slot = (p.entity_id as usize).min(127);
                    if player_pre_slot[eid_slot] != u8::MAX {
                        continue;
                    }
                    let hide_cloak_fire = p.is_feign_death() && is_cloaked;
                    let p_vis = frame_frustum.sphere_visible(p_bound_c, 130.0);
                    let p_shadow_vis = self.gui.show_player_shadows
                        && eff_invis < 0.5
                        && !bsp_env.shadows_disabled
                        && frame_frustum.sphere_visible(p_bound_c, 280.0);
                    let p_needs_burn =
                        p.is_burning() && !hide_cloak_fire && self.gui.show_combat_fx;
                    let p_needs_muzzle =
                        cid == 5 || (muzzle_need_mask & (1u128 << eid_slot)) != 0;
                    let player_needs_pose = p_vis
                        || p_shadow_vis
                        || p_needs_burn
                        || p_needs_muzzle
                        || self.gui.show_sightlines;
                    if !player_needs_pose {
                        continue;
                    }

                    let cached = &self.player_light_cache[eid_slot];
                    let needs_light = if cached.epoch == self.light_cache_gen {
                        let dx = p_bound_c[0] - cached.pos[0];
                        let dy = p_bound_c[1] - cached.pos[1];
                        let dz = p_bound_c[2] - cached.pos[2];
                        dx * dx + dy * dy + dz * dz > 2.25
                    } else {
                        true
                    };

                    let class_has_geo = self.gui.show_class_models
                        && renderer.class_mesh(p.class_id, p.team, is_invuln).index_count > 0;
                    let mut needs_pose = false;
                    let mut aim_yaw = 0.0f32;
                    let mut anim_state_copy = PlayerAnimState::default();
                    if class_has_geo {
                        if let Some(anim) = &self.model_pack.class_anims[cid] {
                            if est_bones + anim.mesh_bones.len() <= MAX_BONE_MATRICES {
                                est_bones += anim.mesh_bones.len();
                                let p_tick = if p.is_pov() {
                                    self.cur_tick
                                } else {
                                    player_tick_by_eid[eid_slot]
                                };
                                let p_tick_i = p_tick.floor() as i32;
                                let weap_opt = self
                                    .model_pack
                                    .precache_weapons
                                    .get(&p.weapon_model_index)
                                    .or_else(|| self.model_pack.class_default_weapons[cid].as_ref());
                                let stance = if p.is_carrying_object() {
                                    WeaponStance::BuildingDeployed
                                } else {
                                    weap_opt
                                        .map(|wm| wm.stance_by_class[cid])
                                        .unwrap_or(WeaponStance::Primary)
                                };
                                let is_deployed = if cid == 3 {
                                    false
                                } else if cid == 2 && weap_opt.is_some_and(|wm| wm.is_tfc_sniper) {
                                    p.is_zoomed()
                                } else {
                                    p.is_aiming()
                                };
                                let air_mode = if cid == 6 && is_deployed {
                                    AirMode::Ground
                                } else if p.is_airwalk() {
                                    AirMode::Airwalk
                                } else if p.is_jumping() {
                                    if cid == 1 && p.is_air_dashing() && p.is_ducking() {
                                        AirMode::DoubleJumpCrouch
                                    } else {
                                        AirMode::Jump
                                    }
                                } else {
                                    AirMode::Ground
                                };
                                let mut gestures = player_gestures[eid_slot];
                                gestures.is_healing_beam = (healing_mask & (1u128 << eid_slot)) != 0;
                                if cid == 6 && stance == WeaponStance::Primary {
                                    if let Some((ActionGestureKind::AttackPrimary, _el, par)) =
                                        gestures.action
                                    {
                                        let attack_clip = if p.is_ducking() {
                                            anim.stances[0]
                                                .attack_crouch
                                                .as_ref()
                                                .or(anim.stances[0].attack_stand.as_ref())
                                        } else {
                                            anim.stances[0].attack_stand.as_ref()
                                        };
                                        let dur = attack_clip
                                            .map(|o| o.duration_secs)
                                            .unwrap_or(0.67)
                                            .max(0.1);
                                        let mut burst_start = atk1_burst_start[eid_slot];
                                        if burst_start > i32::MIN / 4 {
                                            let win_start = p_tick_i - lookback_ticks;
                                            if burst_start - win_start <= 20 {
                                                if let Some(tl) = &self.timeline {
                                                    let mut idx = tl
                                                        .anim_events
                                                        .partition_point(|e| e.tick < burst_start);
                                                    while idx > 0 {
                                                        idx -= 1;
                                                        let ev = &tl.anim_events[idx];
                                                        if burst_start - ev.tick > 20 {
                                                            break;
                                                        }
                                                        if ev.entity_id as usize != eid_slot {
                                                            continue;
                                                        }
                                                        match ev.kind() {
                                                            PlayerAnimEventKind::AttackPrimary
                                                            | PlayerAnimEventKind::AttackPrimarySuper => {
                                                                burst_start = ev.tick;
                                                            }
                                                            PlayerAnimEventKind::AttackPre
                                                            | PlayerAnimEventKind::AttackPost => {
                                                                break;
                                                            }
                                                            _ => {}
                                                        }
                                                    }
                                                }
                                            }
                                            let last_el = ((last_atk1_tick[eid_slot] - burst_start)
                                                as f64
                                                * tick_interval as f64)
                                                .max(0.0)
                                                as f32;
                                            let total_el = ((p_tick - burst_start as f64)
                                                * tick_interval as f64)
                                                .max(0.0)
                                                as f32;
                                            let final_cycle_end =
                                                ((last_el / dur).floor() + 1.0) * dur;
                                            if total_el < final_cycle_end {
                                                let burst_el = total_el.rem_euclid(dur);
                                                gestures.action = Some((
                                                    ActionGestureKind::AttackPrimary,
                                                    burst_el,
                                                    par,
                                                ));
                                            } else {
                                                gestures.action = None;
                                            }
                                        }
                                    }
                                }
                                let anim_st = &mut self.player_anim_states[eid_slot];
                                anim_st.update(
                                    p_tick,
                                    tick_interval,
                                    p.origin,
                                    p.vel,
                                    p.yaw,
                                    cid as u8,
                                    stance,
                                    air_mode,
                                    p.is_ducking(),
                                    is_deployed,
                                    anim.stance_cps(stance),
                                    gestures,
                                );
                                aim_yaw = anim_st.aim_yaw(p.yaw);
                                anim_state_copy = *anim_st;
                                needs_pose = true;
                            }
                        }
                    }

                    if !needs_light && !needs_pose {
                        continue;
                    }
                    if pre_job_count >= u8::MAX as usize {
                        break;
                    }
                    if pre_job_count == self.player_pre_jobs.len() {
                        self.player_pre_jobs.push(PlayerPreEvalJob::default());
                    }
                    let job = &mut self.player_pre_jobs[pre_job_count];
                    job.eid = eid_slot;
                    job.cid = cid;
                    job.needs_light = needs_light;
                    job.light_pos = p_bound_c;
                    job.needs_pose = needs_pose;
                    job.aim_yaw = aim_yaw;
                    job.aim_pitch = p.pitch;
                    job.anim_state = anim_state_copy;
                    if needs_light {
                        light_misses += 1;
                    }
                    if needs_pose {
                        pose_jobs += 1;
                    }
                    player_pre_slot[eid_slot] = pre_job_count as u8;
                    pre_job_count += 1;
                }

                if pre_job_count > 0 {
                    let work_units = light_misses + pose_jobs;
                    let light_gen = self.light_cache_gen;
                    let class_anims = &self.model_pack.class_anims;
                    let run_one = |job: &mut PlayerPreEvalJob| {
                        if job.needs_light {
                            let (amb_top, amb_bot, sun_vis, key_dir, key_luma) =
                                bsp_tree.sample_entity_lighting_with_key(job.light_pos, &bsp_env);
                            let cubemap_id = pack_cubemap_and_key_light(
                                bsp_tree.nearest_cubemap(job.light_pos),
                                key_dir,
                                key_luma,
                            );
                            job.lit = EntityLightCache {
                                epoch: light_gen,
                                pos: job.light_pos,
                                amb_top,
                                amb_bot,
                                sun_vis,
                                cubemap_id,
                            };
                        }
                        if job.needs_pose {
                            if let Some(anim) = &class_anims[job.cid] {
                                job.gpu_mats.clear();
                                let (_, wr, wl) = anim.evaluate_pose(
                                    &job.anim_state,
                                    job.aim_yaw,
                                    job.aim_pitch,
                                    &mut job.gpu_mats,
                                    &mut job.globals,
                                );
                                job.weapon_r = wr;
                                job.weapon_l = wl;
                            }
                        }
                    };
                    if work_units >= 10 {
                        let next_idx = AtomicUsize::new(0);
                        let jobs_ptr = SyncMutPtr(self.player_pre_jobs.as_mut_ptr());
                        let n_helpers = ((pre_job_count + 3) / 4).min(3);
                        self.frame_pool.scope_run(n_helpers, || loop {
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= pre_job_count {
                                break;
                            }
                            // SAFETY: `idx` is strictly unique across threads and `< pre_job_count <= len`.
                            let job = unsafe { jobs_ptr.get_mut(idx) };
                            run_one(job);
                        });
                    } else {
                        for job in &mut self.player_pre_jobs[..pre_job_count] {
                            run_one(job);
                        }
                    }
                    for job in &self.player_pre_jobs[..pre_job_count] {
                        if job.needs_light {
                            self.player_light_cache[job.eid] = job.lit;
                        }
                    }
                }
                if let Some(t) = t_pre {
                    let el = t.elapsed().as_nanos() as u64;
                    let total_w = (light_misses + pose_jobs).max(1) as u64;
                    let light_share = el * (light_misses as u64) / total_w;
                    players_light_ns += light_share;
                    players_anim_ns += el - light_share;
                }
            }

            for p in &self.sampled.players {
                if !p.is_alive() || (p.team != 2 && p.team != 3) {
                    continue;
                }
                if self.cam_mode == CameraMode::Pov {
                    if p.is_pov()
                        || (self.sampled.pov_obs_mode == 4
                            && self.sampled.pov_obs_target != 0
                            && p.entity_id == self.sampled.pov_obs_target)
                    {
                        continue;
                    }
                    // Hide teammates clipping directly inside the POV camera head in spawn
                    let dx = p.origin[0] - cam_pos[0];
                    let dy = p.origin[1] - cam_pos[1];
                    let dz = (p.origin[2] + 56.0) - cam_pos[2];
                    if dx * dx + dy * dy + dz * dz < 28.0 * 28.0 {
                        continue;
                    }
                }
                // Respect live Spy cloak (`CTFPlayerShared::UpdateInvisibility` + `GetEffectiveInvisibilityLevel`):
                // - Enemy Spy at full cloak (`>= 1.0`): completely hidden in POV (`c_tf_player.cpp:7341`)
                // - Enemy Spy during 1s cloak / 2s decloak fade or bumped/Jarate (`0.85`): renders via
                //   exact Valve `cloak_blended_pass_ps2x.fxc` screen-space refraction + team tint!
                // - Friendly / Spectator / Free-Cam Spy: capped at `tf_teammate_max_invis = 0.95`!
                let raw_invis = p.invis_level();
                let is_enemy_pov = self.cam_mode == CameraMode::Pov
                    && pov_team_for_glow >= 2
                    && p.team != pov_team_for_glow;
                let eff_invis = if is_enemy_pov {
                    raw_invis
                } else {
                    raw_invis.min(0.95)
                };
                if eff_invis >= 0.995 {
                    continue;
                }
                let is_cloaked = eff_invis > 0.005;
                let encode_cloak = |cf: f32, mode: u8| -> u8 {
                    let q = ((cf.clamp(0.0, 1.0) * 64.0).floor() as i32 - 1).clamp(0, 63) as u8;
                    16u8 + mode * 64u8 + q
                };
                let cid = (p.class_id as usize).clamp(1, 9);
                let team_slot = if p.team == 3 { 1usize } else { 0usize };
                let yaw_rad = p.yaw.to_radians();
                let pitch_rad = p.pitch.to_radians();
                let airborne = p.is_airborne();
                let is_invuln = p.is_invulnerable();
                let invuln_state: u8 = if is_invuln {
                    if p.is_invuln_wearing_off() { 2 } else { 1 }
                } else if is_cloaked {
                    encode_cloak(eff_invis, team_slot as u8)
                } else {
                    0
                };
                // Exact Valve `CSpyInvisProxy::OnBind` (`c_tf_player.cpp:1975`): weapons & wearables
                // inherit owner's `eff_invis` with neutral `(1, 1, 1)` tint (mode 2)!
                let attach_invuln_state: u8 = if is_invuln {
                    invuln_state
                } else if is_cloaked {
                    encode_cloak(eff_invis, 2)
                } else {
                    0
                };
                // Exact Valve `C_TFPlayer::GetSkin()` (`c_tf_player.cpp:7827-7833`):
                // skins 0/1 = RED/BLU normal, skins 2/3 = RED/BLU invulnerable (`*_invun.vmt` + `eyeball_invun.vmt`)!
                let skin_slot = team_slot + if is_invuln { 2 } else { 0 };
                // Exact Valve `ForcedMaterialOverride(*pOwner->GetInvulnMaterialRef())` for weapons & wearables!
                let invuln_override_mat: u16 = if is_invuln {
                    self.model_pack.invuln_mat_ids[team_slot]
                } else {
                    0
                };
                let is_crit = p.is_critboosted();
                let uber_ready = p.uber_pct >= 90;
                // Encoded glow (non-invuln only): 1.0 = Crit, 0.55 = Uber ready (invuln uses authentic VMT shading!)
                let uber_glow = if is_invuln {
                    0.0
                } else if is_crit {
                    1.0
                } else if uber_ready {
                    0.55
                } else {
                    0.0
                };
                let p_bound_c = [p.origin[0], p.origin[1], p.origin[2] + 44.0];
                let eid_slot = (p.entity_id as usize).min(127);
                let p_tick = if p.is_pov() {
                    self.cur_tick
                } else {
                    player_tick_by_eid[eid_slot]
                };
                let p_tick_i = p_tick.floor() as i32;
                let hide_cloak_fire = p.is_feign_death() && is_cloaked;
                let p_vis = frame_frustum.sphere_visible(p_bound_c, 130.0);
                let p_shadow_vis = self.gui.show_player_shadows
                    && eff_invis < 0.5
                    && !bsp_env.shadows_disabled
                    && frame_frustum.sphere_visible(p_bound_c, 280.0);
                let p_needs_burn =
                    p.is_burning() && !hide_cloak_fire && self.gui.show_combat_fx;
                let p_needs_muzzle =
                    cid == 5 || (muzzle_need_mask & (1u128 << eid_slot)) != 0;
                let player_needs_pose = p_vis
                    || p_shadow_vis
                    || p_needs_burn
                    || p_needs_muzzle
                    || self.gui.show_sightlines;

                let (amb_top, amb_bot, sun_vis, p_cubemap_id) = if player_needs_pose {
                    let t_pl = if prof_frame { Some(Instant::now()) } else { None };
                    let lit = sample_cached_lighting(
                        &mut self.player_light_cache[eid_slot],
                        self.light_cache_gen,
                        p_bound_c,
                        2.25,
                        bsp_tree,
                        &bsp_env,
                    );
                    if let Some(t) = t_pl {
                        players_light_ns += t.elapsed().as_nanos() as u64;
                        players_lit += 1;
                    }
                    lit
                } else {
                    ([0.0; 3], [0.0; 3], 0.0, 0)
                };
                let t_pa = if prof_frame { Some(Instant::now()) } else { None };

                // Note: live TF2 does NOT allocate dynamic lights for Ubered or burning players,
                // and Dead Ringer (`TF_COND_FEIGN_DEATH`) extinguishes/suppresses fire while cloaked!
                let burn_level = if p_needs_burn && !is_invuln {
                    self.timeline
                        .as_ref()
                        .map(|tl| tl.burn_level_at(p.entity_id, p_tick))
                        .unwrap_or(0.0)
                } else {
                    0.0
                };

                let class_slice = if self.gui.show_class_models {
                    renderer.class_mesh(p.class_id, p.team, is_invuln)
                } else {
                    Default::default()
                };

                let player_first_draw = self.model_draws.len() as u32;
                if class_slice.index_count > 0 {
                    // Resolve active weapon + weapon-slot-aware animation stance
                    // (PRIMARY / SECONDARY / MELEE / BUILDING / BUILDING_DEPLOYED / PDA).
                    let weap_opt = self
                        .model_pack
                        .precache_weapons
                        .get(&p.weapon_model_index)
                        .or_else(|| self.model_pack.class_default_weapons[cid].as_ref());
                    // Exact Valve `CTFPlayerAnimState::ActivityOverride` (`tf_playeranimstate.cpp:248`):
                    // hauling a picked-up Engineer building (`m_bCarryingObject`) overrides all
                    // locomotion/jump/airwalk activities to `ACT_MP_*_BUILDING_DEPLOYED` (shoulder-carry).
                    let stance = if p.is_carrying_object() {
                        WeaponStance::BuildingDeployed
                    } else {
                        weap_opt
                            .map(|wm| wm.stance_by_class[cid])
                            .unwrap_or(WeaponStance::Primary)
                    };

                    // Exact Valve `CTFPlayerShared::RecalculatePlayerBodygroups` (`tf_player_shared.cpp:13695`):
                    // `CTFPlayer` excludes `m_nBody` from networking (`SendPropExclude`), so default hats,
                    // headphones, backpacks, grenades, shoes, Pyro gas mask, & Engineer Gunslinger arm
                    // are hidden client-side from `items_game.txt` via equipped wearables!
                    let mut hidden_bg_mask = 0u32;
                    if self.gui.show_wearables {
                        if wearable_bucketed && (p.entity_id as usize) < 128 {
                            let mut wi = wearable_head[p.entity_id as usize];
                            while wi != u16::MAX {
                                let wr = &self.sampled.wearables[wi as usize];
                                hidden_bg_mask |= self
                                    .model_pack
                                    .item_schema
                                    .hidden_player_bodygroups(wr.item_def_index, wr.item_style);
                                wi = wearable_next[wi as usize];
                            }
                        } else {
                            for wr in &self.sampled.wearables {
                                if wr.owner_entity == p.entity_id {
                                    hidden_bg_mask |= self
                                        .model_pack
                                        .item_schema
                                        .hidden_player_bodygroups(wr.item_def_index, wr.item_style);
                                }
                            }
                        }
                    }

                    // Helper closure: emit player body using live `m_nBody` + `items_game.txt` bodygroups
                    // (hiding default helmets/hats/Pyro gas mask under cosmetics, Gunslinger arm, etc.!)
                    let bodyparts = &self.model_pack.class_bodyparts[cid];
                    let push_player_body = |draws: &mut Vec<ModelDraw>, boff: u32, m4: [[f32; 4]; 4]| {
                        if !bodyparts.is_empty() {
                            for bp in bodyparts {
                                if bp.variants.is_empty() {
                                    continue;
                                }
                                let mut var_idx =
                                    ((p.body as usize) / (bp.base as usize).max(1)) % bp.variants.len();
                                if bp.hide_bit != 0
                                    && (hidden_bg_mask & bp.hide_bit) != 0
                                    && bp.variants.len() > 1
                                {
                                    var_idx = 1;
                                }
                                let sl = bp.variants[var_idx][skin_slot];
                                if sl.index_count > 0 {
                                    draws.push(ModelDraw {
                                        slice: sl,
                                        blend: ModelBlendPass::Opaque,
                                        model_mat: m4,
                                        bound_center: [p.origin[0], p.origin[1], p.origin[2] + 44.0],
                                        bound_radius: 120.0,
                                        tint: [1.0, 1.0, 1.0],
                                        uber_glow,
                                        burn_level,
                                        amb_top,
                                        sun_vis,
                                        amb_bot,
                                        bone_offset: boff,
                                        cubemap_id: p_cubemap_id,
                                        override_mat_id: 0,
                                        invuln_state,
                                        has_item_paint: false,
                                    });
                                }
                            }
                        } else {
                            draws.push(ModelDraw {
                                slice: class_slice,
                                blend: ModelBlendPass::Opaque,
                                model_mat: m4,
                                bound_center: [p.origin[0], p.origin[1], p.origin[2] + 44.0],
                                bound_radius: 120.0,
                                tint: [1.0, 1.0, 1.0],
                                uber_glow,
                                burn_level,
                                amb_top,
                                sun_vis,
                                amb_bot,
                                bone_offset: boff,
                                cubemap_id: p_cubemap_id,
                                override_mat_id: 0,
                                invuln_state,
                                has_item_paint: false,
                            });
                        }
                    };

                    if let Some(anim) = &self.model_pack.class_anims[cid] {
                        if self.bone_mats.len() + anim.mesh_bones.len() <= MAX_BONE_MATRICES {
                            let eid = (p.entity_id as usize).min(127);
                            let pre_idx = player_pre_slot[eid];
                            let has_pre_pose = pre_idx != u8::MAX
                                && (pre_idx as usize) < pre_job_count
                                && self.player_pre_jobs[pre_idx as usize].needs_pose;
                            if !has_pre_pose {
                                // Valve `CTFPlayerShared::IsAiming()` (`tf_player_shared.cpp:11431-11443`):
                                // Soldier never uses deployed aim stance; Classic Sniper uses `TF_COND_ZOOMED`;
                                // Heavy spun-up Minigun & scoped Sniper use `TF_COND_AIMING`.
                                let is_deployed = if cid == 3 {
                                    false
                                } else if cid == 2 && weap_opt.is_some_and(|wm| wm.is_tfc_sniper) {
                                    p.is_zoomed()
                                } else {
                                    p.is_aiming()
                                };
                                // Valve `CTFPlayerAnimState::HandleJumping` (`tf_playeranimstate.cpp:1439`):
                                // a spun-up Heavy never plays jump or airwalk animations (even midair jump-revving).
                                let air_mode = if cid == 6 && is_deployed {
                                    AirMode::Ground
                                } else if p.is_airwalk() {
                                    AirMode::Airwalk
                                } else if p.is_jumping() {
                                    if cid == 1 && p.is_air_dashing() && p.is_ducking() {
                                        AirMode::DoubleJumpCrouch
                                    } else {
                                        AirMode::Jump
                                    }
                                } else {
                                    AirMode::Ground
                                };
                                let mut gestures = player_gestures[eid];
                                gestures.is_healing_beam = (healing_mask & (1u128 << eid)) != 0;
                                // Heavy Minigun (`tf_playeranimstate.cpp:1008`): keep looping across
                                // continuous 0.1s firing ticks rather than restarting frame 0 every tick,
                                // use crouch firing duration when crouched, and walk back past the 2.6s
                                // event window on sustained bursts so phase never shifts mid-spray.
                                if cid == 6 && stance == WeaponStance::Primary {
                                    if let Some((ActionGestureKind::AttackPrimary, _el, par)) =
                                        gestures.action
                                    {
                                        let attack_clip = if p.is_ducking() {
                                            anim.stances[0]
                                                .attack_crouch
                                                .as_ref()
                                                .or(anim.stances[0].attack_stand.as_ref())
                                        } else {
                                            anim.stances[0].attack_stand.as_ref()
                                        };
                                        let dur = attack_clip
                                            .map(|o| o.duration_secs)
                                            .unwrap_or(0.67)
                                            .max(0.1);
                                        let mut burst_start = atk1_burst_start[eid];
                                        if burst_start > i32::MIN / 4 {
                                            let win_start = p_tick_i - lookback_ticks;
                                            if burst_start - win_start <= 20 {
                                                if let Some(tl) = &self.timeline {
                                                    let mut idx = tl
                                                        .anim_events
                                                        .partition_point(|e| e.tick < burst_start);
                                                    while idx > 0 {
                                                        idx -= 1;
                                                        let ev = &tl.anim_events[idx];
                                                        if burst_start - ev.tick > 20 {
                                                            break;
                                                        }
                                                        if ev.entity_id as usize != eid {
                                                            continue;
                                                        }
                                                        match ev.kind() {
                                                            PlayerAnimEventKind::AttackPrimary
                                                            | PlayerAnimEventKind::AttackPrimarySuper => {
                                                                burst_start = ev.tick;
                                                            }
                                                            PlayerAnimEventKind::AttackPre
                                                            | PlayerAnimEventKind::AttackPost => {
                                                                break;
                                                            }
                                                            _ => {}
                                                        }
                                                    }
                                                }
                                            }
                                            let last_el = ((last_atk1_tick[eid] - burst_start) as f64
                                                * tick_interval as f64)
                                                .max(0.0) as f32;
                                            let total_el = ((p_tick - burst_start as f64)
                                                * tick_interval as f64)
                                                .max(0.0) as f32;
                                            let final_cycle_end = ((last_el / dur).floor() + 1.0) * dur;
                                            if total_el < final_cycle_end {
                                                let burst_el = total_el.rem_euclid(dur);
                                                gestures.action = Some((
                                                    ActionGestureKind::AttackPrimary,
                                                    burst_el,
                                                    par,
                                                ));
                                            } else {
                                                gestures.action = None;
                                            }
                                        }
                                    }
                                }

                                let anim_st = &mut self.player_anim_states[eid];
                                anim_st.update(
                                    p_tick,
                                    tick_interval,
                                    p.origin,
                                    p.vel,
                                    p.yaw,
                                    cid as u8,
                                    stance,
                                    air_mode,
                                    p.is_ducking(),
                                    is_deployed,
                                    anim.stance_cps(stance),
                                    gestures,
                                );
                            }
                            if !player_needs_pose {
                                if let Some(t) = t_pa {
                                    players_anim_ns += t.elapsed().as_nanos() as u64;
                                }
                                continue;
                            }
                            let anim_st = &self.player_anim_states[eid];
                            // World transform rotates legs by Valve `feet_yaw`, while the 3x4 aimmatrix
                            // handles `±45°` upper-body yaw twist and full up/down pitch aiming!
                            // Also apply Valve `C_TFPlayer::BuildTransformations` mid-air duck-jump
                            // smooth Z counter-offset (`±20 HU` over `0.15 s`).
                            let duck_z_off = self
                                .timeline
                                .as_ref()
                                .map(|tl| {
                                    tl.duck_jump_z_offset(
                                        p.entity_id,
                                        p_tick,
                                        airborne,
                                        p.is_ducking(),
                                    )
                                })
                                .unwrap_or(0.0);
                            let p_render_origin =
                                [p.origin[0], p.origin[1], p.origin[2] + duck_z_off];
                            let world_p_3x4 =
                                transform_3x4(p_render_origin, [0.0, anim_st.feet_yaw, 0.0], 1.0);
                            let world_p_mat4 = mat3x4_to_col_major_mat4(world_p_3x4);
                            let aim_yaw = anim_st.aim_yaw(p.yaw);

                            let (bone_offset, weap_r, weap_l) = if has_pre_pose {
                                let job = &self.player_pre_jobs[pre_idx as usize];
                                let bo = self.bone_mats.len() as u32;
                                self.bone_mats.extend_from_slice(&job.gpu_mats);
                                self.player_globals.clear();
                                self.player_globals.extend_from_slice(&job.globals);
                                (bo, job.weapon_r, job.weapon_l)
                            } else {
                                anim.evaluate_pose(
                                    anim_st,
                                    aim_yaw,
                                    p.pitch,
                                    &mut self.bone_mats,
                                    &mut self.player_globals,
                                )
                            };
                            push_player_body(&mut self.model_draws, bone_offset, world_p_mat4);

                            // Capture animated world-space StudioMDL hitboxes for burning players
                            // (`Position on Model Random` + `Movement Lock to Bone` + floor glow!)
                            if p.is_burning() && !hide_cloak_fire && self.gui.show_combat_fx {
                                let hbs = &self.model_pack.class_hitboxes[cid];
                                let slot = &mut self.player_burn_hitboxes[eid];
                                slot.boxes.clear();
                                slot.boxes.reserve(hbs.len());
                                for hb in hbs {
                                    if let Some(&bm) = self.player_globals.get(hb.bone_idx) {
                                        slot.boxes.push(HitboxWorldPose {
                                            bone_world: mul_mat3x4(world_p_3x4, bm),
                                            bbmin: hb.bbmin,
                                            bbmax: hb.bbmax,
                                        });
                                    }
                                }
                                slot.grounded_floor_z =
                                    if !airborne { Some(p.origin[2]) } else { None };
                                self.player_burn_yaws[eid] = anim_st.feet_yaw;
                                self.player_burn_mask |= 1u128 << eid;
                            }

                            // Bone-merge the player's active TF2 weapon (or stock primary) into their animated hand!
                            if let Some(wm) = weap_opt {
                                let weap_cos = self
                                    .timeline
                                    .as_ref()
                                    .and_then(|tl| {
                                        tl.weapon_cosmetics
                                            .get(p.weapon_cosmetic_id as usize)
                                            .copied()
                                    });
                                let p_team_u8 = if p.team == 3 { 3u8 } else { 2u8 };
                                let weap_slice = if p.weapon_cosmetic_id != 0 && p.weapon_model_index != 0 {
                                    self.model_pack
                                        .paintkit_weapons
                                        .get(&(p.weapon_cosmetic_id, p.weapon_model_index, p_team_u8))
                                        .copied()
                                        .or_else(|| {
                                            let spec = weap_cos?;
                                            let sk = self.model_pack.item_schema.resolve_weapon_skin(
                                                spec.item_def_index,
                                                spec.item_style,
                                                spec.is_australium(),
                                                p_team_u8,
                                                false,
                                            )?;
                                            if sk >= 2 {
                                                self.model_pack
                                                    .weapon_extra_skins
                                                    .get(&(p.weapon_model_index, sk))
                                                    .copied()
                                            } else {
                                                Some(wm.skins[sk.min(1)])
                                            }
                                        })
                                        .unwrap_or(wm.skins[team_slot])
                                } else {
                                    wm.skins[team_slot]
                                };
                                if !weap_slice.is_empty() {
                                    let fb_hand = if wm.use_left_hand {
                                        anim.weapon_bone_l_idx.or(anim.weapon_bone_idx)
                                    } else {
                                        anim.weapon_bone_idx.or(anim.weapon_bone_l_idx)
                                    };
                                    let barrel_angle = if cid == 6 && stance == WeaponStance::Primary {
                                        anim_st.barrel_angle
                                    } else {
                                        0.0
                                    };
                                    let mut att_done = false;
                                    let pmap = wm.bonemerge_map_for_class(cid, &anim.bone_name_to_idx);
                                    if let Some((bm, att_local)) = bonemerge_onto_skeleton_mapped(
                                        &self.player_globals,
                                        pmap,
                                        fb_hand,
                                        &wm.bones,
                                        &wm.local_binds,
                                        wm.barrel_bone_idx,
                                        MAX_BONE_MATRICES,
                                        barrel_angle,
                                        wm.muzzle_attachment.as_ref(),
                                        &mut self.bone_mats,
                                    ) {
                                        let (m4, boff) = match bm {
                                            BoneMergeResult::Rigid(local_m) => (
                                                mat3x4_to_col_major_mat4(mul_mat3x4(
                                                    world_p_3x4,
                                                    local_m,
                                                )),
                                                u32::MAX,
                                            ),
                                            BoneMergeResult::Skinned(bo) => (world_p_mat4, bo),
                                        };
                                        weap_slice.for_each_non_empty(|slice, blend| {
                                            self.model_draws.push(ModelDraw {
                                                slice,
                                                blend: if invuln_override_mat != 0 {
                                                    ModelBlendPass::Opaque
                                                } else {
                                                    blend
                                                },
                                                model_mat: m4,
                                                bound_center: [p.origin[0], p.origin[1], p.origin[2] + 44.0],
                                                bound_radius: 120.0,
                                                tint: [1.0, 1.0, 1.0],
                                                uber_glow,
                                                burn_level: 0.0,
                                                amb_top,
                                                sun_vis,
                                                amb_bot,
                                                bone_offset: boff,
                                                cubemap_id: p_cubemap_id,
                                                override_mat_id: invuln_override_mat,
                                                invuln_state: attach_invuln_state,
                                                has_item_paint: false,
                                            });
                                        });
                                        // Bone-merge weapon attachments (Festivizer lights, Flamethrower pilot light)
                                        if let Some(spec) = weap_cos {
                                            for att_path in self.model_pack.item_schema.weapon_attached_models(
                                                spec.item_def_index,
                                                spec.is_festivized(),
                                            ) {
                                                if let Some(att_mesh) =
                                                    self.model_pack.weapon_attachments.get(att_path)
                                                {
                                                    if !att_mesh.skins.is_empty() {
                                                        let ask = team_slot.min(att_mesh.skins.len() - 1);
                                                        let asl = att_mesh.skins[ask];
                                                        if !asl.is_empty() {
                                                            let apmap = att_mesh.bonemerge_map_for_class(
                                                                cid,
                                                                &anim.bone_name_to_idx,
                                                            );
                                                            if let Some((abm, _)) =
                                                                bonemerge_onto_skeleton_mapped(
                                                                    &self.player_globals,
                                                                    apmap,
                                                                    fb_hand,
                                                                    &att_mesh.bones,
                                                                    &att_mesh.local_binds,
                                                                    None,
                                                                    MAX_BONE_MATRICES,
                                                                    0.0,
                                                                    None,
                                                                    &mut self.bone_mats,
                                                                )
                                                            {
                                                                let (am4, aboff) = match abm {
                                                                    BoneMergeResult::Rigid(local_m) => (
                                                                        mat3x4_to_col_major_mat4(
                                                                            mul_mat3x4(
                                                                                world_p_3x4,
                                                                                local_m,
                                                                            ),
                                                                        ),
                                                                        u32::MAX,
                                                                    ),
                                                                    BoneMergeResult::Skinned(bo) => {
                                                                        (world_p_mat4, bo)
                                                                    }
                                                                };
                                                                asl.for_each_non_empty(|slice, blend| {
                                                                    self.model_draws.push(ModelDraw {
                                                                        slice,
                                                                        blend: if invuln_override_mat != 0 {
                                                                            ModelBlendPass::Opaque
                                                                        } else {
                                                                            blend
                                                                        },
                                                                        model_mat: am4,
                                                                        bound_center: [
                                                                            p.origin[0],
                                                                            p.origin[1],
                                                                            p.origin[2] + 44.0,
                                                                        ],
                                                                        bound_radius: 120.0,
                                                                        tint: [1.0, 1.0, 1.0],
                                                                        uber_glow,
                                                                        burn_level: 0.0,
                                                                        amb_top,
                                                                        sun_vis,
                                                                        amb_bot,
                                                                        bone_offset: aboff,
                                                                        cubemap_id: p_cubemap_id,
                                                                        override_mat_id: invuln_override_mat,
                                                                        invuln_state: attach_invuln_state,
                                                                        has_item_paint: false,
                                                                    });
                                                                });
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if let Some(m_local) = att_local {
                                            let idx = p.entity_id as usize;
                                            if idx < self.player_muzzle_cp0.len() {
                                                self.player_muzzle_cp0[idx] = Some(
                                                    ControlPoint0::from_matrix3x4(mul_mat3x4(
                                                        world_p_3x4,
                                                        m_local,
                                                    )),
                                                );
                                            }
                                            att_done = true;
                                        }
                                    } else {
                                        let hand_m = if wm.use_left_hand {
                                            weap_l.or(weap_r)
                                        } else {
                                            weap_r.or(weap_l)
                                        };
                                        if let Some(hm) = hand_m {
                                            let weap_local = mul_mat3x4(hm, wm.root_pose_to_bone);
                                            let weap_world = mul_mat3x4(world_p_3x4, weap_local);
                                            let w_mat = mat3x4_to_col_major_mat4(weap_world);
                                            weap_slice.for_each_non_empty(|slice, blend| {
                                                self.model_draws.push(ModelDraw {
                                                    slice,
                                                    blend: if invuln_override_mat != 0 {
                                                        ModelBlendPass::Opaque
                                                    } else {
                                                        blend
                                                    },
                                                    model_mat: w_mat,
                                                    bound_center: [p.origin[0], p.origin[1], p.origin[2] + 44.0],
                                                    bound_radius: 120.0,
                                                    tint: [1.0, 1.0, 1.0],
                                                    uber_glow,
                                                    burn_level: 0.0,
                                                    amb_top,
                                                    sun_vis,
                                                    amb_bot,
                                                    bone_offset: u32::MAX,
                                                    cubemap_id: p_cubemap_id,
                                                    override_mat_id: invuln_override_mat,
                                                    invuln_state: attach_invuln_state,
                                                    has_item_paint: false,
                                                });
                                            });
                                        }
                                    }
                                    if !att_done {
                                        if let Some(att) = wm.muzzle_attachment.as_ref() {
                                            if let Some(m) = eval_bonemerged_attachment(
                                                world_p_3x4,
                                                &self.player_globals,
                                                &anim.bone_name_to_idx,
                                                fb_hand,
                                                &wm.bones,
                                                att,
                                            ) {
                                                let idx = p.entity_id as usize;
                                                if idx < self.player_muzzle_cp0.len() {
                                                    self.player_muzzle_cp0[idx] =
                                                        Some(ControlPoint0::from_matrix3x4(m));
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // True Valve multi-bone Bone-Merge for all equipped player cosmetics & hats (`CTFWearable`)!
                            if self.gui.show_wearables {
                                let mut emit_wearable = |wr: &demforge::timeline::WearableSnapshot| {
                                    if wr.model_index == 0 {
                                        return;
                                    }
                                    let Some(wmesh) =
                                        self.model_pack.precache_wearables.get(&wr.model_index)
                                    else {
                                        return;
                                    };
                                    if wmesh.skins.is_empty() {
                                        return;
                                    }
                                    let raw_skin = self
                                        .model_pack
                                        .item_schema
                                        .resolve_skin(wr.item_def_index, wr.item_style, wr.team)
                                        .unwrap_or_else(|| {
                                            if wr.skin >= 0 && (wr.skin as usize) < wmesh.skins.len() {
                                                wr.skin as usize
                                            } else if team_slot < wmesh.skins.len() {
                                                team_slot
                                            } else {
                                                0
                                            }
                                        });
                                    let wr_skin = raw_skin.min(wmesh.skins.len() - 1);
                                    let style_bg_ov = self
                                        .model_pack
                                        .item_schema
                                        .style_bodygroup_override(wr.item_def_index, wr.item_style);

                                    let has_draw_geo = if !wmesh.bodyparts.is_empty() {
                                        wmesh.bodyparts.iter().any(|bp| {
                                            if bp.variants.is_empty() {
                                                return false;
                                            }
                                            let vi = if let Some((ov_name, ov_sub)) = style_bg_ov {
                                                if bp.name.eq_ignore_ascii_case(ov_name) {
                                                    (ov_sub as usize) % bp.variants.len()
                                                } else {
                                                    ((wr.body as usize) / (bp.base as usize).max(1))
                                                        % bp.variants.len()
                                                }
                                            } else {
                                                ((wr.body as usize) / (bp.base as usize).max(1))
                                                    % bp.variants.len()
                                            };
                                            bp.variants[vi]
                                                .get(wr_skin)
                                                .is_some_and(|s| !s.is_empty())
                                        })
                                    } else {
                                        !wmesh.skins[wr_skin].is_empty()
                                    };
                                    if !has_draw_geo {
                                        return;
                                    }

                                    let (has_item_paint, wr_tint) =
                                        if invuln_override_mat != 0 || wr.paint_rgb == 0 {
                                            (false, [1.0, 1.0, 1.0])
                                        } else {
                                            let r = ((wr.paint_rgb >> 16) & 0xFF) as f32 * (1.0 / 255.0);
                                            let g = ((wr.paint_rgb >> 8) & 0xFF) as f32 * (1.0 / 255.0);
                                            let b = (wr.paint_rgb & 0xFF) as f32 * (1.0 / 255.0);
                                            (
                                                true,
                                                [
                                                    srgb_to_linear_ch(r),
                                                    srgb_to_linear_ch(g),
                                                    srgb_to_linear_ch(b),
                                                ],
                                            )
                                        };

                                    let wr_pmap =
                                        wmesh.bonemerge_map_for_class(cid, &anim.bone_name_to_idx);
                                    if let Some((bm, _)) = bonemerge_onto_skeleton_mapped(
                                        &self.player_globals,
                                        wr_pmap,
                                        anim.head_bone_idx,
                                        &wmesh.bones,
                                        &wmesh.local_binds,
                                        None,
                                        MAX_BONE_MATRICES,
                                        0.0,
                                        None,
                                        &mut self.bone_mats,
                                    ) {
                                        let (m4, boff) = match bm {
                                            BoneMergeResult::Rigid(local_m) => (
                                                mat3x4_to_col_major_mat4(mul_mat3x4(
                                                    world_p_3x4,
                                                    local_m,
                                                )),
                                                u32::MAX,
                                            ),
                                            BoneMergeResult::Skinned(bo) => (world_p_mat4, bo),
                                        };
                                        let mut push_wr_slices = |wr_slice: ModelSlices| {
                                            wr_slice.for_each_non_empty(|slice, blend| {
                                                self.model_draws.push(ModelDraw {
                                                    slice,
                                                    blend: if invuln_override_mat != 0 {
                                                        ModelBlendPass::Opaque
                                                    } else {
                                                        blend
                                                    },
                                                    model_mat: m4,
                                                    bound_center: [p.origin[0], p.origin[1], p.origin[2] + 44.0],
                                                    bound_radius: 120.0,
                                                    tint: wr_tint,
                                                    uber_glow,
                                                    // Exact Valve `CProxyBurnLevel::OnBind` (`c_tf_player.cpp:1848-1865`):
                                                    // only `C_TFPlayer` (including stock bodygroup hats) and `C_TFRagdoll`
                                                    // receive the burning skin `$detail` — separate `CTFWearable` entities do not!
                                                    burn_level: 0.0,
                                                    amb_top,
                                                    sun_vis,
                                                    amb_bot,
                                                    bone_offset: boff,
                                                    cubemap_id: p_cubemap_id,
                                                    override_mat_id: invuln_override_mat,
                                                    invuln_state: attach_invuln_state,
                                                    has_item_paint,
                                                });
                                            });
                                        };
                                        if !wmesh.bodyparts.is_empty() {
                                            for bp in &wmesh.bodyparts {
                                                if bp.variants.is_empty() {
                                                    continue;
                                                }
                                                let vi = if let Some((ov_name, ov_sub)) = style_bg_ov {
                                                    if bp.name.eq_ignore_ascii_case(ov_name) {
                                                        (ov_sub as usize) % bp.variants.len()
                                                    } else {
                                                        ((wr.body as usize)
                                                            / (bp.base as usize).max(1))
                                                            % bp.variants.len()
                                                    }
                                                } else {
                                                    ((wr.body as usize) / (bp.base as usize).max(1))
                                                        % bp.variants.len()
                                                };
                                                if let Some(&sl) = bp.variants[vi].get(wr_skin) {
                                                    push_wr_slices(sl);
                                                }
                                            }
                                        } else {
                                            push_wr_slices(wmesh.skins[wr_skin]);
                                        }
                                    }
                                };
                                if wearable_bucketed && (p.entity_id as usize) < 128 {
                                    let mut wi = wearable_head[p.entity_id as usize];
                                    while wi != u16::MAX {
                                        emit_wearable(&self.sampled.wearables[wi as usize]);
                                        wi = wearable_next[wi as usize];
                                    }
                                } else {
                                    for wr in &self.sampled.wearables {
                                        if wr.owner_entity == p.entity_id {
                                            emit_wearable(wr);
                                        }
                                    }
                                }
                            }
                        } else {
                            let world_p_3x4 = transform_3x4(p.origin, [0.0, p.yaw, 0.0], 1.0);
                            push_player_body(
                                &mut self.model_draws,
                                u32::MAX,
                                mat3x4_to_col_major_mat4(world_p_3x4),
                            );
                        }
                    } else {
                        let tilt_deg = if airborne { -8.0 } else { 0.0 };
                        let m = transform_3x4(p.origin, [tilt_deg, p.yaw, 0.0], 1.0);
                        push_player_body(
                            &mut self.model_draws,
                            u32::MAX,
                            mat3x4_to_col_major_mat4(m),
                        );
                    }
                    if self.gui.show_player_shadows && eff_invis < 0.5 {
                        let draw_count =
                            (self.model_draws.len() as u32).saturating_sub(player_first_draw);
                        if draw_count > 0 {
                            let duck_z_off = self
                                .timeline
                                .as_ref()
                                .map(|tl| {
                                    tl.duck_jump_z_offset(
                                        p.entity_id,
                                        p_tick,
                                        airborne,
                                        p.is_ducking(),
                                    )
                                })
                                .unwrap_or(0.0);
                            self.player_shadow_casters.push(PlayerShadowCaster {
                                origin: [p.origin[0], p.origin[1], p.origin[2] + duck_z_off],
                                ducking: p.is_ducking(),
                                first_draw: player_first_draw,
                                draw_count,
                            });
                        }
                    }
                } else {
                    if !airborne && self.gui.show_player_shadows {
                        push_ground_shadow(p.origin, 20.0, 0.46, &mut self.fx_verts);
                    }
                    // Tactical hitbox fallback when class models aren't available or disabled
                    let base_col: [f32; 3] = match p.team {
                        2 => [0.88, 0.24, 0.20],
                        3 => [0.22, 0.50, 0.88],
                        _ => [0.75, 0.75, 0.75],
                    };
                    let body_col = if uber_ready {
                        [1.0, 0.85, 0.22]
                    } else if airborne {
                        [
                            (base_col[0] + 0.25).min(1.0),
                            (base_col[1] + 0.22).min(1.0),
                            (base_col[2] + 0.10).min(1.0),
                        ]
                    } else {
                        base_col
                    };
                    self.instances.push(EntityInstance {
                        pos_yaw: [p.origin[0], p.origin[1], p.origin[2] + 28.0, yaw_rad],
                        scale_pad: [26.0, 26.0, 52.0, 0.0],
                        color: [
                            body_col[0],
                            body_col[1],
                            body_col[2],
                            if airborne || uber_ready { 0.35 } else { 0.0 },
                        ],
                    });
                    self.instances.push(EntityInstance {
                        pos_yaw: [p.origin[0], p.origin[1], p.origin[2] + 64.0, yaw_rad],
                        scale_pad: [16.0, 16.0, 16.0, pitch_rad],
                        color: [
                            (body_col[0] * 1.15).min(1.0),
                            (body_col[1] * 1.15).min(1.0),
                            (body_col[2] * 1.15).min(1.0),
                            0.15,
                        ],
                    });
                }

                // Emit Valve TF2 `CGlowObjectManager` outline silhouettes for post-spawn team glows,
                // spectator X-ray teammates, explicit `m_bGlowEnabled`, & CTF flag carriers!
                let player_end_draw = self.model_draws.len();
                if player_end_draw > player_first_draw as usize {
                    let is_flag_carrier = self.sampled.match_hud.is_some_and(|mh| {
                        mh.flags
                            .iter()
                            .any(|f| f.active && f.status == 1 && f.owner_entity == p.entity_id)
                    });
                    let glow_col = if is_flag_carrier {
                        let max_hp = self
                            .sampled
                            .match_hud
                            .and_then(|mh| mh.pr_max_health.get(p.entity_id as usize).copied())
                            .filter(|&m| m > 0)
                            .unwrap_or(150) as f32;
                        let frac = (p.health as f32 / max_hp).clamp(0.0, 1.0);
                        Some(if frac > 0.6 {
                            [0.33, 0.75, 0.23]
                        } else if frac > 0.3 {
                            [0.75, 0.72, 0.23]
                        } else {
                            [0.75, 0.23, 0.23]
                        })
                    } else if (xray_active && p.team == pov_team_for_glow) || p.has_glow_enabled() {
                        Some(team_glow_rgb(p.team))
                    } else {
                        None
                    };
                    if let Some(gcol) = glow_col {
                        let gmode = if is_flag_carrier || is_cloaked { 2u8 } else { 0u8 };
                        for md in &self.model_draws[player_first_draw as usize..player_end_draw] {
                            self.glow_draws.push(GlowDraw {
                                slice: md.slice,
                                model_mat: md.model_mat,
                                bound_center: md.bound_center,
                                bound_radius: md.bound_radius.min(74.0),
                                bone_offset: md.bone_offset,
                                color: gcol,
                                mode: gmode,
                            });
                        }
                    }
                }
                if self.gui.show_sightlines {
                    let fwd = source_angles_forward(p.pitch, p.yaw);
                    self.instances.push(EntityInstance {
                        pos_yaw: [
                            p.origin[0] + fwd[0] * 28.0,
                            p.origin[1] + fwd[1] * 28.0,
                            p.origin[2] + 62.0 + fwd[2] * 28.0,
                            yaw_rad,
                        ],
                        scale_pad: [38.0, 4.0, 4.0, pitch_rad],
                        color: [1.0, 0.96, 0.85, 0.7],
                    });
                }
                if let Some(t) = t_pa {
                    players_anim_ns += t.elapsed().as_nanos() as u64;
                }
            }

            // Articulated XPBD ragdoll corpses (`CTFRagdoll`, Valve `cl_ragdoll_fade_time = 15s`)
            let t_rg = if prof_frame { Some(Instant::now()) } else { None };
            if self.gui.show_class_models {
                if let Some(tl) = &self.timeline {
                    if !tl.ragdolls.is_empty() {
                        self.ragdoll_cache_gen = self.ragdoll_cache_gen.wrapping_add(1);
                        let rg_clock = self.sampled.entity_tick_f;
                        let rg_tick_i = rg_clock.floor() as i32;
                        let max_age_ticks = (15.0 / tick_interval.max(0.001)).round() as i32;
                        let end_idx = tl.ragdolls.partition_point(|r| r.tick <= rg_tick_i);
                        let min_tick = rg_tick_i - max_age_ticks;
                        let start_idx = tl.ragdolls[..end_idx].partition_point(|r| r.tick < min_tick);

                        // Pass 1: Pre-cull ragdolls BEFORE running XPBD baking so distant off-map
                        // deaths from the last 15s never burn CPU on Frame 1 / highlight jumps!
                        struct RgCandidate {
                            global_idx: usize,
                            cid: usize,
                            age_s: f32,
                            needs_bake: bool,
                        }
                        let mut candidates: Vec<RgCandidate> = Vec::with_capacity(28);
                        let mut uncached_count = 0usize;
                        let mut seen_player_mask: u128 = 0;
                        for (rel_rev_i, rg) in tl.ragdolls[start_idx..end_idx].iter().rev().enumerate() {
                            if candidates.len() >= 28 {
                                break;
                            }
                            if rg.player_id > 0 && rg.player_id < 128 {
                                let bit = 1u128 << rg.player_id;
                                if (seen_player_mask & bit) != 0 {
                                    continue;
                                }
                                seen_player_mask |= bit;
                            }
                            let cid = (rg.class_id as usize).clamp(1, 9);
                            let class_slice = renderer.class_mesh(rg.class_id, rg.team, false);
                            if class_slice.index_count == 0 {
                                continue;
                            }
                            if self.model_pack.class_anims[cid].is_none()
                                || self.model_pack.class_ragdolls[cid].is_none()
                            {
                                continue;
                            }
                            let age_s = ((rg_clock - rg.tick as f64) * tick_interval as f64)
                                .clamp(0.0, 15.0) as f32;
                            // Exact Valve `C_TFRagdoll::ClientThink` (`c_tf_player.cpp:1652-1710`):
                            // `m_bBecomeAsh` hides the corpse after 1.2s (`EF_NODRAW`); plasma dissolve
                            // finishes after `DISSOLVE_FADE_OUT_END_TIME = 2.0s`.
                            if (rg.is_become_ash() && age_s > 1.2)
                                || (rg.is_plasma_dissolve() && age_s > 2.0)
                            {
                                continue;
                            }

                            // Conservative ballistic reach bound around `rg.origin`: if even max
                            // possible travel cannot reach the 2400 HU draw radius, skip baking!
                            let global_rg_idx = end_idx - 1 - rel_rev_i;
                            let needs_bake = !self.ragdoll_cache.contains_key(&global_rg_idx);
                            if needs_bake {
                                let v_sq = rg.vel[0] * rg.vel[0]
                                    + rg.vel[1] * rg.vel[1]
                                    + rg.vel[2] * rg.vel[2];
                                let f_sq = rg.force[0] * rg.force[0]
                                    + rg.force[1] * rg.force[1]
                                    + rg.force[2] * rg.force[2];
                                let est_speed = (v_sq.sqrt() + f_sq.sqrt() * 0.035).min(1600.0);
                                let max_travel = (est_speed * age_s.min(3.0) + 280.0).min(1400.0);
                                let cull_r = 2400.0 + max_travel;
                                let dx = rg.origin[0] - cam_pos[0];
                                let dy = rg.origin[1] - cam_pos[1];
                                let dz = rg.origin[2] - cam_pos[2];
                                if dx * dx + dy * dy + dz * dz > cull_r * cull_r {
                                    continue;
                                }
                                uncached_count += 1;
                            }
                            candidates.push(RgCandidate {
                                global_idx: global_rg_idx,
                                cid,
                                age_s,
                                needs_bake,
                            });
                        }

                        // Pass 2: Bake all uncached ragdolls IN PARALLEL across `frame_pool`!
                        // Eliminates 4-8x of the Frame-1 / highlight-jump XPBD physics stall with
                        // 100.000% bit-exact deterministic trajectories.
                        if uncached_count >= 2 {
                            let jobs: Vec<(usize, usize)> = candidates
                                .iter()
                                .filter(|c| c.needs_bake)
                                .map(|c| (c.global_idx, c.cid))
                                .collect();
                            let mut baked_out: Vec<Option<(usize, CachedBakedRagdoll)>> =
                                (0..jobs.len()).map(|_| None).collect();
                            let next_job = AtomicUsize::new(0);
                            let out_ptr = SyncMutPtr(baked_out.as_mut_ptr());
                            let jobs_ref = &jobs;
                            let model_pack_ref = &self.model_pack;
                            let cache_gen = self.ragdoll_cache_gen;
                            let n_helpers = (jobs.len() - 1).min(7);
                            self.frame_pool.scope_run(n_helpers, || loop {
                                let ji = next_job.fetch_add(1, Ordering::Relaxed);
                                if ji >= jobs_ref.len() {
                                    break;
                                }
                                let (gidx, cid) = jobs_ref[ji];
                                let rg = &tl.ragdolls[gidx];
                                let anim = model_pack_ref.class_anims[cid].as_ref().unwrap();
                                let rig = model_pack_ref.class_ragdolls[cid].as_ref().unwrap();
                                let entry = bake_ragdoll_from_timeline(
                                    tl,
                                    rg,
                                    cid,
                                    tick_interval,
                                    anim,
                                    rig,
                                    model_pack_ref,
                                    bsp_tree,
                                    cache_gen,
                                );
                                // SAFETY: `ji` is strictly unique across threads and `< baked_out.len()`.
                                unsafe {
                                    *out_ptr.get_mut(ji) = Some((gidx, entry));
                                }
                            });
                            for item in baked_out.into_iter().flatten() {
                                if self.ragdoll_cache.len() >= 96 {
                                    if let Some((&evict_k, _)) = self
                                        .ragdoll_cache
                                        .iter()
                                        .min_by_key(|(_, v)| v.last_used_gen)
                                    {
                                        self.ragdoll_cache.remove(&evict_k);
                                    }
                                }
                                self.ragdoll_cache.insert(item.0, item.1);
                            }
                        } else if uncached_count == 1 {
                            if let Some(c) = candidates.iter().find(|c| c.needs_bake) {
                                if self.ragdoll_cache.len() >= 96 {
                                    if let Some((&evict_k, _)) = self
                                        .ragdoll_cache
                                        .iter()
                                        .min_by_key(|(_, v)| v.last_used_gen)
                                    {
                                        self.ragdoll_cache.remove(&evict_k);
                                    }
                                }
                                let rg = &tl.ragdolls[c.global_idx];
                                let anim = self.model_pack.class_anims[c.cid].as_ref().unwrap();
                                let rig = self.model_pack.class_ragdolls[c.cid].as_ref().unwrap();
                                let baked_entry = bake_ragdoll_from_timeline(
                                    tl,
                                    rg,
                                    c.cid,
                                    tick_interval,
                                    anim,
                                    rig,
                                    &self.model_pack,
                                    bsp_tree,
                                    self.ragdoll_cache_gen,
                                );
                                self.ragdoll_cache.insert(c.global_idx, baked_entry);
                            }
                        }

                        // Pass 3: Render visible baked ragdolls & gibs in exact deterministic order
                        let mut drawn_ragdolls = 0usize;
                        for cand in candidates {
                            if drawn_ragdolls >= 20 {
                                break;
                            }
                            let global_rg_idx = cand.global_idx;
                            let cid = cand.cid;
                            let age_s = cand.age_s;
                            let rg = &tl.ragdolls[global_rg_idx];
                            let class_slice = renderer.class_mesh(rg.class_id, rg.team, false);
                            let anim = self.model_pack.class_anims[cid].as_ref().unwrap();
                            let rig = self.model_pack.class_ragdolls[cid].as_ref().unwrap();

                            let cached = self.ragdoll_cache.get_mut(&global_rg_idx).unwrap();
                            cached.last_used_gen = self.ragdoll_cache_gen;

                            let team_slot = if rg.team == 3 { 1usize } else { 0usize };
                            let skin_slot = team_slot;
                            // `TF_DMG_CUSTOM_GOLD_WRENCH == 35` also produces a gold statue in legacy demos
                            let is_gold = (rg.flags & 2) != 0 || rg.damage_custom == 35;
                            let is_ice = (rg.flags & 4) != 0;
                            let (override_mat_id, tint) = if is_gold {
                                if self.model_pack.gold_mat_id != 0 {
                                    (self.model_pack.gold_mat_id, [1.0, 1.0, 1.0])
                                } else {
                                    (0, [1.45, 1.15, 0.35])
                                }
                            } else if is_ice {
                                if self.model_pack.ice_mat_id != 0 {
                                    (self.model_pack.ice_mat_id, [1.0, 1.0, 1.0])
                                } else {
                                    (0, [0.75, 0.95, 1.35])
                                }
                            } else {
                                (0, [1.0, 1.0, 1.0])
                            };
                            let burn_lvl = if (rg.flags & 1) != 0 && age_s < 5.0 {
                                (1.0 - age_s / 5.0).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };

                            let mut rendered_any = false;

                            // A. Articulated XPBD ragdoll corpse (non-gib & decapitation deaths)
                            if let Some(ref baked) = cached.baked {
                                let est_root = baked.sample_root_pos(age_s);
                                let cdx = est_root[0] - cam_pos[0];
                                let cdy = est_root[1] - cam_pos[1];
                                let cdz = est_root[2] - cam_pos[2];
                                if cdx * cdx + cdy * cdy + cdz * cdz <= 2400.0 * 2400.0 {
                                    let head_scale = if rg.is_decapitation() {
                                        0.001
                                    } else {
                                        rg.head_scale
                                    };
                                    let (root_world, bone_offset) = if baked.is_settled(age_s) {
                                        if let Some((sr, ref sg, ref sm)) = cached.settled_pose {
                                            if self.bone_mats.len() + sm.len() <= MAX_BONE_MATRICES {
                                                let boff = self.bone_mats.len() as u32;
                                                self.bone_mats.extend_from_slice(sm);
                                                if self.gui.show_wearables && !cached.wearables.is_empty() {
                                                    self.player_globals.clear();
                                                    self.player_globals.extend_from_slice(sg);
                                                }
                                                (sr, boff)
                                            } else {
                                                (sr, u32::MAX)
                                            }
                                        } else {
                                            let base_len = self.bone_mats.len();
                                            let (rw, boff) = baked.sample_skeleton(
                                                rig,
                                                anim,
                                                age_s,
                                                head_scale,
                                                rg.hand_scale,
                                                MAX_BONE_MATRICES,
                                                &mut self.player_globals,
                                                &mut self.bone_mats,
                                            );
                                            if boff != u32::MAX {
                                                let sm = self.bone_mats[base_len..].to_vec();
                                                let sg = if !cached.wearables.is_empty() {
                                                    self.player_globals.clone()
                                                } else {
                                                    Vec::new()
                                                };
                                                cached.settled_pose = Some((rw, sg, sm));
                                            }
                                            (rw, boff)
                                        }
                                    } else {
                                        baked.sample_skeleton(
                                            rig,
                                            anim,
                                            age_s,
                                            head_scale,
                                            rg.hand_scale,
                                            MAX_BONE_MATRICES,
                                            &mut self.player_globals,
                                            &mut self.bone_mats,
                                        )
                                    };
                                    if bone_offset != u32::MAX {
                                        rendered_any = true;
                                        let world_rg_3x4 = [
                                            [1.0, 0.0, 0.0, root_world[0]],
                                            [0.0, 1.0, 0.0, root_world[1]],
                                            [0.0, 0.0, 1.0, root_world[2]],
                                        ];
                                        let m4 = mat3x4_to_col_major_mat4(world_rg_3x4);
                                        let light_probe =
                                            [root_world[0], root_world[1], root_world[2] + 14.0];
                                        let (amb_top, amb_bot, sun_vis, rg_cubemap) =
                                            sample_cached_lighting(
                                                &mut cached.light_cache,
                                                self.light_cache_gen,
                                                light_probe,
                                                16.0,
                                                bsp_tree,
                                                &bsp_env,
                                            );
                                        let bound_center = root_world;
                                        let bound_radius = baked.bound_radius;

                                        let bodyparts = &self.model_pack.class_bodyparts[cid];
                                        if !bodyparts.is_empty() {
                                            for bp in bodyparts {
                                                if bp.variants.is_empty() {
                                                    continue;
                                                }
                                                let mut var_idx = ((cached.body as usize)
                                                    / (bp.base as usize).max(1))
                                                    % bp.variants.len();
                                                if self.gui.show_wearables
                                                    && bp.hide_bit != 0
                                                    && (cached.hidden_bg_mask & bp.hide_bit) != 0
                                                    && bp.variants.len() > 1
                                                {
                                                    var_idx = 1;
                                                }
                                                let sl = bp.variants[var_idx][skin_slot];
                                                if sl.index_count > 0 {
                                                    self.model_draws.push(ModelDraw {
                                                        slice: sl,
                                                        blend: ModelBlendPass::Opaque,
                                                        model_mat: m4,
                                                        bound_center,
                                                        bound_radius,
                                                        tint,
                                                        uber_glow: 0.0,
                                                        burn_level: burn_lvl,
                                                        amb_top,
                                                        sun_vis,
                                                        amb_bot,
                                                        bone_offset,
                                                        cubemap_id: rg_cubemap,
                                                        override_mat_id,
                                                        invuln_state: 0,
                                                        has_item_paint: false,
                                                    });
                                                }
                                            }
                                        } else {
                                            self.model_draws.push(ModelDraw {
                                                slice: class_slice,
                                                blend: ModelBlendPass::Opaque,
                                                model_mat: m4,
                                                bound_center,
                                                bound_radius,
                                                tint,
                                                uber_glow: 0.0,
                                                burn_level: burn_lvl,
                                                amb_top,
                                                sun_vis,
                                                amb_bot,
                                                bone_offset,
                                                cubemap_id: rg_cubemap,
                                                override_mat_id,
                                                invuln_state: 0,
                                                has_item_paint: false,
                                            });
                                        }

                                        // Bone-merge the dead player's equipped cosmetics/hats onto the ragdoll skeleton!
                                        if self.gui.show_wearables && !cached.wearables.is_empty() {
                                            for wr in &cached.wearables {
                                                if wr.model_index == 0 {
                                                    continue;
                                                }
                                                let Some(wmesh) = self
                                                    .model_pack
                                                    .precache_wearables
                                                    .get(&wr.model_index)
                                                else {
                                                    continue;
                                                };
                                                if wmesh.skins.is_empty() {
                                                    continue;
                                                }
                                                let raw_skin = self
                                                    .model_pack
                                                    .item_schema
                                                    .resolve_skin(
                                                        wr.item_def_index,
                                                        wr.item_style,
                                                        wr.team,
                                                    )
                                                    .unwrap_or_else(|| {
                                                        if wr.skin >= 0
                                                            && (wr.skin as usize)
                                                                < wmesh.skins.len()
                                                        {
                                                            wr.skin as usize
                                                        } else if team_slot < wmesh.skins.len() {
                                                            team_slot
                                                        } else {
                                                            0
                                                        }
                                                    });
                                                let wr_skin = raw_skin.min(wmesh.skins.len() - 1);
                                                let style_bg_ov = self
                                                    .model_pack
                                                    .item_schema
                                                    .style_bodygroup_override(
                                                        wr.item_def_index,
                                                        wr.item_style,
                                                    );
                                                let (has_item_paint, wr_tint) =
                                                    if override_mat_id != 0 || is_gold || is_ice {
                                                        (false, tint)
                                                    } else if wr.paint_rgb == 0 {
                                                        (false, [1.0, 1.0, 1.0])
                                                    } else {
                                                        let r = ((wr.paint_rgb >> 16) & 0xFF) as f32
                                                            * (1.0 / 255.0);
                                                        let g = ((wr.paint_rgb >> 8) & 0xFF) as f32
                                                            * (1.0 / 255.0);
                                                        let b = (wr.paint_rgb & 0xFF) as f32
                                                            * (1.0 / 255.0);
                                                        (
                                                            true,
                                                            [
                                                                srgb_to_linear_ch(r),
                                                                srgb_to_linear_ch(g),
                                                                srgb_to_linear_ch(b),
                                                            ],
                                                        )
                                                    };
                                                let wr_pmap = wmesh
                                                    .bonemerge_map_for_class(cid, &anim.bone_name_to_idx);
                                                if let Some((bm, _)) = bonemerge_onto_skeleton_mapped(
                                                    &self.player_globals,
                                                    wr_pmap,
                                                    anim.head_bone_idx,
                                                    &wmesh.bones,
                                                    &wmesh.local_binds,
                                                    None,
                                                    MAX_BONE_MATRICES,
                                                    0.0,
                                                    None,
                                                    &mut self.bone_mats,
                                                ) {
                                                    let (wm4, wboff) = match bm {
                                                        BoneMergeResult::Rigid(local_m) => (
                                                            mat3x4_to_col_major_mat4(mul_mat3x4(
                                                                world_rg_3x4,
                                                                local_m,
                                                            )),
                                                            u32::MAX,
                                                        ),
                                                        BoneMergeResult::Skinned(bo) => (m4, bo),
                                                    };
                                                    let mut push_wr_slices =
                                                        |wr_slice: ModelSlices| {
                                                            wr_slice.for_each_non_empty(
                                                                |slice, blend| {
                                                                    self.model_draws.push(
                                                                        ModelDraw {
                                                                            slice,
                                                                            blend: if override_mat_id
                                                                                != 0
                                                                            {
                                                                                ModelBlendPass::Opaque
                                                                            } else {
                                                                                blend
                                                                            },
                                                                            model_mat: wm4,
                                                                            bound_center,
                                                                            bound_radius,
                                                                            tint: wr_tint,
                                                                            uber_glow: 0.0,
                                                                            burn_level: 0.0,
                                                                            amb_top,
                                                                            sun_vis,
                                                                            amb_bot,
                                                                            bone_offset: wboff,
                                                                            cubemap_id: rg_cubemap,
                                                                            override_mat_id,
                                                                            invuln_state: 0,
                                                                            has_item_paint,
                                                                        },
                                                                    );
                                                                },
                                                            );
                                                        };
                                                    if !wmesh.bodyparts.is_empty() {
                                                        for bp in &wmesh.bodyparts {
                                                            if bp.variants.is_empty() {
                                                                continue;
                                                            }
                                                            let vi = if let Some((
                                                                ov_name,
                                                                ov_sub,
                                                            )) = style_bg_ov
                                                            {
                                                                if bp
                                                                    .name
                                                                    .eq_ignore_ascii_case(ov_name)
                                                                {
                                                                    (ov_sub as usize)
                                                                        % bp.variants.len()
                                                                } else {
                                                                    ((wr.body as usize)
                                                                        / (bp.base as usize).max(1))
                                                                        % bp.variants.len()
                                                                }
                                                            } else {
                                                                ((wr.body as usize)
                                                                    / (bp.base as usize).max(1))
                                                                    % bp.variants.len()
                                                            };
                                                            if let Some(&sl) =
                                                                bp.variants[vi].get(wr_skin)
                                                            {
                                                                push_wr_slices(sl);
                                                            }
                                                        }
                                                    } else {
                                                        push_wr_slices(wmesh.skins[wr_skin]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // B. Explosive flesh/limb/organ gibs, dropped hats, & decapitation head gibs
                            if let Some(ref cluster) = cached.gibs {
                                if age_s <= cluster.max_fade_time {
                                    let cdx = cluster.center_pos[0] - cam_pos[0];
                                    let cdy = cluster.center_pos[1] - cam_pos[1];
                                    let cdz = cluster.center_pos[2] - cam_pos[2];
                                    if cdx * cdx + cdy * cdy + cdz * cdz <= 2600.0 * 2600.0 {
                                        let class_gibs = &self.model_pack.class_gibs[cid];
                                        for pi in 0..cluster.num_pieces {
                                            if age_s > cluster.fade_times[pi] {
                                                continue;
                                            }
                                            let (pos, quat) = cluster.sample_piece(pi, age_s);
                                            let light_slot = &mut cached.gib_light_caches[pi];
                                            let (amb_top, amb_bot, sun_vis, g_cubemap) =
                                                sample_cached_lighting(
                                                    light_slot,
                                                    self.light_cache_gen,
                                                    [pos[0], pos[1], pos[2] + 6.0],
                                                    16.0,
                                                    bsp_tree,
                                                    &bsp_env,
                                                );
                                            match cluster.visuals[pi] {
                                                GibPieceVisual::ClassGib(gi) => {
                                                    let Some(gm) = class_gibs.get(gi as usize) else {
                                                        continue;
                                                    };
                                                    let sl = gm.skins[skin_slot];
                                                    if sl.index_count == 0 {
                                                        continue;
                                                    }
                                                    let m4 = mat3x4_to_col_major_mat4(
                                                        quat_pos_to_3x4(quat, pos),
                                                    );
                                                    self.model_draws.push(ModelDraw {
                                                        slice: sl,
                                                        blend: ModelBlendPass::Opaque,
                                                        model_mat: m4,
                                                        bound_center: pos,
                                                        bound_radius: 28.0,
                                                        tint,
                                                        uber_glow: 0.0,
                                                        burn_level: burn_lvl,
                                                        amb_top,
                                                        sun_vis,
                                                        amb_bot,
                                                        bone_offset: u32::MAX,
                                                        cubemap_id: g_cubemap,
                                                        override_mat_id,
                                                        invuln_state: 0,
                                                        has_item_paint: false,
                                                    });
                                                    rendered_any = true;
                                                }
                                                GibPieceVisual::DroppedWearable {
                                                    wearable_idx,
                                                    local_com,
                                                } => {
                                                    if !self.gui.show_wearables {
                                                        continue;
                                                    }
                                                    let Some(wr) =
                                                        cached.wearables.get(wearable_idx as usize)
                                                    else {
                                                        continue;
                                                    };
                                                    let Some(wmesh) = self
                                                        .model_pack
                                                        .precache_wearables
                                                        .get(&wr.model_index)
                                                    else {
                                                        continue;
                                                    };
                                                    if wmesh.skins.is_empty() {
                                                        continue;
                                                    }
                                                    let rot_m = quat_pos_to_3x4(quat, [0.0; 3]);
                                                    let com_rot =
                                                        xform_point_3x4(rot_m, local_com);
                                                    let mesh_origin = [
                                                        pos[0] - com_rot[0],
                                                        pos[1] - com_rot[1],
                                                        pos[2] - com_rot[2],
                                                    ];
                                                    let wm4 = mat3x4_to_col_major_mat4(
                                                        quat_pos_to_3x4(quat, mesh_origin),
                                                    );
                                                    let raw_skin = self
                                                        .model_pack
                                                        .item_schema
                                                        .resolve_skin(
                                                            wr.item_def_index,
                                                            wr.item_style,
                                                            wr.team,
                                                        )
                                                        .unwrap_or_else(|| {
                                                            if wr.skin >= 0
                                                                && (wr.skin as usize)
                                                                    < wmesh.skins.len()
                                                            {
                                                                wr.skin as usize
                                                            } else if team_slot < wmesh.skins.len()
                                                            {
                                                                team_slot
                                                            } else {
                                                                0
                                                            }
                                                        });
                                                    let wr_skin =
                                                        raw_skin.min(wmesh.skins.len() - 1);
                                                    let style_bg_ov = self
                                                        .model_pack
                                                        .item_schema
                                                        .style_bodygroup_override(
                                                            wr.item_def_index,
                                                            wr.item_style,
                                                        );
                                                    let (has_item_paint, wr_tint) =
                                                        if override_mat_id != 0 || is_gold || is_ice
                                                        {
                                                            (false, tint)
                                                        } else if wr.paint_rgb == 0 {
                                                            (false, [1.0, 1.0, 1.0])
                                                        } else {
                                                            let r = ((wr.paint_rgb >> 16) & 0xFF)
                                                                as f32
                                                                * (1.0 / 255.0);
                                                            let g = ((wr.paint_rgb >> 8) & 0xFF)
                                                                as f32
                                                                * (1.0 / 255.0);
                                                            let b = (wr.paint_rgb & 0xFF) as f32
                                                                * (1.0 / 255.0);
                                                            (
                                                                true,
                                                                [
                                                                    srgb_to_linear_ch(r),
                                                                    srgb_to_linear_ch(g),
                                                                    srgb_to_linear_ch(b),
                                                                ],
                                                            )
                                                        };
                                                    let mut push_wr_slices =
                                                        |wr_slice: ModelSlices| {
                                                            wr_slice.for_each_non_empty(
                                                                |slice, blend| {
                                                                    self.model_draws.push(
                                                                        ModelDraw {
                                                                            slice,
                                                                            blend: if override_mat_id
                                                                                != 0
                                                                            {
                                                                                ModelBlendPass::Opaque
                                                                            } else {
                                                                                blend
                                                                            },
                                                                            model_mat: wm4,
                                                                            bound_center: pos,
                                                                            bound_radius: 28.0,
                                                                            tint: wr_tint,
                                                                            uber_glow: 0.0,
                                                                            burn_level: 0.0,
                                                                            amb_top,
                                                                            sun_vis,
                                                                            amb_bot,
                                                                            bone_offset: u32::MAX,
                                                                            cubemap_id: g_cubemap,
                                                                            override_mat_id,
                                                                            invuln_state: 0,
                                                                            has_item_paint,
                                                                        },
                                                                    );
                                                                },
                                                            );
                                                        };
                                                    if !wmesh.bodyparts.is_empty() {
                                                        for bp in &wmesh.bodyparts {
                                                            if bp.variants.is_empty() {
                                                                continue;
                                                            }
                                                            let vi = if let Some((
                                                                ov_name,
                                                                ov_sub,
                                                            )) = style_bg_ov
                                                            {
                                                                if bp
                                                                    .name
                                                                    .eq_ignore_ascii_case(ov_name)
                                                                {
                                                                    (ov_sub as usize)
                                                                        % bp.variants.len()
                                                                } else {
                                                                    ((wr.body as usize)
                                                                        / (bp.base as usize).max(1))
                                                                        % bp.variants.len()
                                                                }
                                                            } else {
                                                                ((wr.body as usize)
                                                                    / (bp.base as usize).max(1))
                                                                    % bp.variants.len()
                                                            };
                                                            if let Some(&sl) =
                                                                bp.variants[vi].get(wr_skin)
                                                            {
                                                                push_wr_slices(sl);
                                                            }
                                                        }
                                                    } else {
                                                        push_wr_slices(wmesh.skins[wr_skin]);
                                                    }
                                                    rendered_any = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if rendered_any {
                                drawn_ragdolls += 1;
                            }
                        }
                    }
                }
            }
            if let Some(t) = t_rg {
                ragdolls_ns += t.elapsed().as_nanos() as u64;
            }

            let t_vm = if prof_frame { Some(Instant::now()) } else { None };

            // First-person POV Viewmodel (`c_<class>_arms.mdl` + bone-merged active `c_model` weapon!)
            // Hidden while Sniper is scoped in (`pov_zoomed`), matching live TF2!
            let mut vm_fx_active = false;
            if self.cam_mode == CameraMode::Pov
                && !pov_zoomed
                && self.gui.show_viewmodel
                && self.gui.show_class_models
                && self.sampled.pov_viewmodel.is_visible()
            {
                let vm = self.sampled.pov_viewmodel;
                let pov_player = if self.sampled.pov_obs_mode == 4 && self.sampled.pov_obs_target != 0
                {
                    self.sampled
                        .players
                        .iter()
                        .find(|p| p.entity_id == self.sampled.pov_obs_target)
                        .copied()
                        .or_else(|| self.sampled.players.iter().find(|p| p.is_pov()).copied())
                } else {
                    self.sampled.players.iter().find(|p| p.is_pov()).copied()
                };
                let pov_cid = pov_player
                    .map(|p| (p.class_id as usize).clamp(1, 9))
                    .unwrap_or(3);
                let pov_team_slot = pov_player
                    .map(|p| if p.team == 3 { 1usize } else { 0usize })
                    .unwrap_or(0);
                let pov_is_invuln = pov_player.is_some_and(|p| p.is_invulnerable());
                let pov_invuln_state: u8 = pov_player
                    .map(|p| {
                        if p.is_invulnerable() {
                            if p.is_invuln_wearing_off() { 2 } else { 1 }
                        } else {
                            // Exact Valve `CViewModelInvisProxy::OnBind` (`tf_viewmodel.cpp:444-456`):
                            // remap `0..1` invis to `[TF_VM_MIN_INVIS=0.22 .. TF_VM_MAX_INVIS=0.50]`
                            // (or `0.30` during bumped blink!) for authentic frosted-glass Spy hands/weapon!
                            let raw = p.invis_level();
                            if raw >= 0.01 {
                                let vm_cf = if p.is_stealthed_blink() {
                                    0.30
                                } else {
                                    0.22 + raw * (0.50 - 0.22)
                                };
                                let q = ((vm_cf.clamp(0.0, 1.0) * 64.0).round() as i32 - 1)
                                    .clamp(0, 63) as u8;
                                144u8 + q
                            } else {
                                0
                            }
                        }
                    })
                    .unwrap_or(0);
                let pov_invuln_override: u16 = if pov_is_invuln {
                    self.model_pack.invuln_mat_ids[pov_team_slot]
                } else {
                    0
                };
                let pov_uber_glow = pov_player
                    .map(|p| {
                        if p.is_invulnerable() {
                            0.0
                        } else if p.is_critboosted() {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .unwrap_or(0.0);
                let arm_pack = self
                    .model_pack
                    .precache_vm_arms
                    .get(&vm.arms_model_index)
                    .or_else(|| self.model_pack.viewmodel_arms_by_class[pov_cid].as_ref());

                if let Some(arms) = arm_pack {
                    if self.bone_mats.len() + arms.anim.mesh_bones.len() <= MAX_BONE_MATRICES {
                        let tick_dt = self
                            .timeline
                            .as_ref()
                            .map(|t| t.tick_interval)
                            .unwrap_or(0.015);
                        let elapsed =
                            ((self.cur_tick - vm.seq_start_tick as f64).max(0.0) * tick_dt as f64)
                                as f32;
                        let loop_elapsed = ((self.cur_tick - vm.seq_change_tick as f64).max(0.0)
                            * tick_dt as f64) as f32;
                        let arm_boff = arms.anim.evaluate_sequence(
                            vm.sequence,
                            elapsed,
                            loop_elapsed,
                            vm.playback_rate,
                            &mut self.bone_mats,
                            &mut self.vm_globals,
                        );

                        // Exact Valve `CTFViewModel::CalcViewModelView` -> `AddViewModelBobHelper`
                        // (`tf_viewmodel.cpp:204-224`, `tf_weaponbase.cpp:4720-4829`):
                        // apply optional `tf_use_min_viewmodels` offset first, then 6-DOF walk bob
                        // (continues smoothly in midair without snapping, matching Valve's NOTENOTE).
                        let mut vm_origin = cam_pos;
                        let mut vm_angles = [cam_pitch, cam_yaw, 0.0];
                        if self.gui.min_viewmodels {
                            for k in 0..3 {
                                vm_origin[k] -= cam_up[k] * 4.2;
                            }
                        }
                        add_tf2_viewmodel_bob(&mut vm_origin, &mut vm_angles, self.sampled.pov_bob);

                        let world_vm_3x4 = transform_3x4(vm_origin, vm_angles, 1.0);
                        let world_vm_mat4 = mat3x4_to_col_major_mat4(world_vm_3x4);
                        let (vm_amb_top, vm_amb_bot, vm_sun_vis, vm_cubemap_id) =
                            sample_cached_lighting(
                                &mut self.vm_light_cache,
                                self.light_cache_gen,
                                cam_pos,
                                2.25,
                                bsp_tree,
                                &bsp_env,
                            );
                        // Exact Valve `CTFViewModel::GetSkin()` (`tf_viewmodel.cpp:362-401`):
                        // `CTFViewModel::m_nSkin` stays `0` over the wire on BLU players; client
                        // selects team skin `0 = RED / 1 = BLU` from `pPlayer->GetTeamNumber()`.
                        let vm_skin_slot = pov_team_slot;
                        let arm_slice = arms.skins[vm_skin_slot];
                        if !arm_slice.is_empty() {
                            self.viewmodel_draws.push(ModelDraw {
                                slice: arm_slice,
                                blend: ModelBlendPass::Opaque,
                                model_mat: world_vm_mat4,
                                bound_center: [0.0; 3],
                                bound_radius: 0.0,
                                tint: [1.0, 1.0, 1.0],
                                uber_glow: pov_uber_glow,
                                burn_level: 0.0,
                                amb_top: vm_amb_top,
                                sun_vis: vm_sun_vis,
                                amb_bot: vm_amb_bot,
                                bone_offset: arm_boff,
                                cubemap_id: vm_cubemap_id,
                                override_mat_id: pov_invuln_override,
                                invuln_state: pov_invuln_state,
                                has_item_paint: false,
                            });
                        }

                        // Bone-merge the active weapon (`c_model`) onto the animated `c_arms` skeleton!
                        let pov_wmi = if vm.weapon_model_index != 0 {
                            vm.weapon_model_index
                        } else {
                            pov_player.map(|p| p.weapon_model_index).unwrap_or(0)
                        };
                        let weap_opt = self
                            .model_pack
                            .precache_weapons
                            .get(&pov_wmi)
                            .or_else(|| self.model_pack.class_default_weapons[pov_cid].as_ref());
                        let pov_eid = pov_player.map(|p| p.entity_id).unwrap_or(0);
                        let pov_is_minigun = pov_cid == 6
                            && weap_opt.is_some_and(|wm| {
                                wm.stance_by_class[pov_cid] == WeaponStance::Primary
                            });
                        let pov_spin_active =
                            pov_is_minigun && pov_player.is_some_and(|p| p.is_aiming());
                        let dt_pov =
                            ((self.cur_tick - self.pov_barrel_last_tick_f) * tick_dt as f64) as f32;
                        if self.pov_barrel_eid != pov_eid
                            || !pov_is_minigun
                            || dt_pov.abs() > 0.35
                        {
                            self.pov_barrel_vel = if pov_spin_active { 20.0 } else { 0.0 };
                            self.pov_barrel_angle = if pov_spin_active {
                                (time_secs * 20.0).rem_euclid(std::f32::consts::TAU)
                            } else {
                                0.0
                            };
                        } else if dt_pov.abs() >= 1e-6 {
                            let adt = dt_pov.abs();
                            if pov_spin_active {
                                self.pov_barrel_vel = (self.pov_barrel_vel + adt * 26.7).min(20.0);
                            } else {
                                self.pov_barrel_vel = (self.pov_barrel_vel - adt * 20.0).max(0.0);
                            }
                            self.pov_barrel_angle = (self.pov_barrel_angle
                                + self.pov_barrel_vel * dt_pov)
                                .rem_euclid(std::f32::consts::TAU);
                        }
                        self.pov_barrel_last_tick_f = self.cur_tick;
                        self.pov_barrel_eid = pov_eid;
                        let pov_barrel_angle = if pov_is_minigun {
                            self.pov_barrel_angle
                        } else {
                            0.0
                        };

                        let mut pov_muzzle_cp0: Option<ControlPoint0> = None;
                        if let Some(wm) = weap_opt {
                            let pov_cos_id = if vm.weapon_cosmetic_id != 0 {
                                vm.weapon_cosmetic_id
                            } else {
                                pov_player.map(|p| p.weapon_cosmetic_id).unwrap_or(0)
                            };
                            let pov_weap_cos = self
                                .timeline
                                .as_ref()
                                .and_then(|tl| tl.weapon_cosmetics.get(pov_cos_id as usize).copied());
                            let pov_team_u8 = if pov_team_slot == 1 { 3u8 } else { 2u8 };
                            let weap_slice = if pov_cos_id != 0 && pov_wmi != 0 {
                                self.model_pack
                                    .paintkit_weapons
                                    .get(&(pov_cos_id, pov_wmi, pov_team_u8))
                                    .copied()
                                    .or_else(|| {
                                        let spec = pov_weap_cos?;
                                        let sk = self.model_pack.item_schema.resolve_weapon_skin(
                                            spec.item_def_index,
                                            spec.item_style,
                                            spec.is_australium(),
                                            pov_team_u8,
                                            true,
                                        )?;
                                        if sk >= 2 {
                                            self.model_pack
                                                .weapon_extra_skins
                                                .get(&(pov_wmi, sk))
                                                .copied()
                                        } else {
                                            Some(wm.skins[sk.min(1)])
                                        }
                                    })
                                    .unwrap_or(wm.skins[pov_team_slot])
                            } else {
                                wm.skins[pov_team_slot]
                            };
                            let fb_hand = if wm.use_left_hand {
                                arms.anim.weapon_bone_l_idx.or(arms.anim.weapon_bone_idx)
                            } else {
                                arms.anim.weapon_bone_idx.or(arms.anim.weapon_bone_l_idx)
                            };
                            let mut pov_att_done = false;
                            if !weap_slice.is_empty() {
                                if let Some((bm, att_local)) = bonemerge_onto_skeleton_with_att(
                                    &self.vm_globals,
                                    &arms.anim.bone_name_to_idx,
                                    fb_hand,
                                    &wm.bones,
                                    MAX_BONE_MATRICES,
                                    pov_barrel_angle,
                                    wm.muzzle_attachment.as_ref(),
                                    &mut self.bone_mats,
                                ) {
                                    let (m4, boff) = match bm {
                                        BoneMergeResult::Rigid(local_m) => (
                                            mat3x4_to_col_major_mat4(mul_mat3x4(
                                                world_vm_3x4,
                                                local_m,
                                            )),
                                            u32::MAX,
                                        ),
                                        BoneMergeResult::Skinned(bo) => (world_vm_mat4, bo),
                                    };
                                    weap_slice.for_each_non_empty(|slice, blend| {
                                        self.viewmodel_draws.push(ModelDraw {
                                            slice,
                                            blend: if pov_invuln_override != 0 {
                                                ModelBlendPass::Opaque
                                            } else {
                                                blend
                                            },
                                            model_mat: m4,
                                            bound_center: [0.0; 3],
                                            bound_radius: 0.0,
                                            tint: [1.0, 1.0, 1.0],
                                            uber_glow: pov_uber_glow,
                                            burn_level: 0.0,
                                            amb_top: vm_amb_top,
                                            sun_vis: vm_sun_vis,
                                            amb_bot: vm_amb_bot,
                                            bone_offset: boff,
                                            cubemap_id: vm_cubemap_id,
                                            override_mat_id: pov_invuln_override,
                                            invuln_state: pov_invuln_state,
                                            has_item_paint: false,
                                        });
                                    });
                                    // Bone-merge first-person weapon attachments (Festivizer lights, Flamethrower pilot light)
                                    if let Some(spec) = pov_weap_cos {
                                        for att_path in self.model_pack.item_schema.weapon_attached_models(
                                            spec.item_def_index,
                                            spec.is_festivized(),
                                        ) {
                                            if let Some(att_mesh) =
                                                self.model_pack.weapon_attachments.get(att_path)
                                            {
                                                if !att_mesh.skins.is_empty() {
                                                    let ask =
                                                        pov_team_slot.min(att_mesh.skins.len() - 1);
                                                    let asl = att_mesh.skins[ask];
                                                    if !asl.is_empty() {
                                                        if let Some((abm, _)) =
                                                            bonemerge_onto_skeleton_with_att(
                                                                &self.vm_globals,
                                                                &arms.anim.bone_name_to_idx,
                                                                fb_hand,
                                                                &att_mesh.bones,
                                                                MAX_BONE_MATRICES,
                                                                0.0,
                                                                None,
                                                                &mut self.bone_mats,
                                                            )
                                                        {
                                                            let (am4, aboff) = match abm {
                                                                BoneMergeResult::Rigid(local_m) => (
                                                                    mat3x4_to_col_major_mat4(
                                                                        mul_mat3x4(
                                                                            world_vm_3x4,
                                                                            local_m,
                                                                        ),
                                                                    ),
                                                                    u32::MAX,
                                                                ),
                                                                BoneMergeResult::Skinned(bo) => {
                                                                    (world_vm_mat4, bo)
                                                                }
                                                            };
                                                            asl.for_each_non_empty(
                                                                |slice, blend| {
                                                                    self.viewmodel_draws.push(
                                                                        ModelDraw {
                                                                            slice,
                                                                            blend: if pov_invuln_override != 0 {
                                                                                ModelBlendPass::Opaque
                                                                            } else {
                                                                                blend
                                                                            },
                                                                            model_mat: am4,
                                                                            bound_center: [0.0; 3],
                                                                            bound_radius: 0.0,
                                                                            tint: [1.0, 1.0, 1.0],
                                                                            uber_glow: pov_uber_glow,
                                                                            burn_level: 0.0,
                                                                            amb_top: vm_amb_top,
                                                                            sun_vis: vm_sun_vis,
                                                                            amb_bot: vm_amb_bot,
                                                                            bone_offset: aboff,
                                                                            cubemap_id: vm_cubemap_id,
                                                                            override_mat_id: pov_invuln_override,
                                                                            invuln_state: pov_invuln_state,
                                                                            has_item_paint: false,
                                                                        },
                                                                    );
                                                                },
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if let Some(m_local) = att_local {
                                        pov_muzzle_cp0 = Some(ControlPoint0::from_matrix3x4(
                                            mul_mat3x4(world_vm_3x4, m_local),
                                        ));
                                        pov_att_done = true;
                                    }
                                }
                            }
                            if !pov_att_done {
                                if let Some(att) = wm.muzzle_attachment.as_ref() {
                                    if let Some(m) = eval_bonemerged_attachment(
                                        world_vm_3x4,
                                        &self.vm_globals,
                                        &arms.anim.bone_name_to_idx,
                                        fb_hand,
                                        &wm.bones,
                                        att,
                                    ) {
                                        pov_muzzle_cp0 = Some(ControlPoint0::from_matrix3x4(m));
                                    }
                                }
                            }
                        }

                        if !self.viewmodel_draws.is_empty() {
                            let vm_fov_y = source_fov_43_to_fov_y(self.gui.vm_fov_deg);
                            let vm_proj = Mat4::perspective_reverse_z_vk(vm_fov_y, aspect, 0.5);
                            vm_view_proj = Some(vm_proj.mul(view));

                            // Synced POV Muzzle Flash (rendered in Pass 10b with `vm_view_proj` & VM depth!)
                            if self.gui.show_combat_fx {
                                if let (Some(tl), Some(pp)) =
                                    (self.timeline.as_ref(), pov_player)
                                {
                                    let cp0 = pov_muzzle_cp0.unwrap_or_else(|| {
                                        let fallback_pos = [
                                            vm_origin[0] + cam_fwd[0] * 28.0 + cam_right[0] * 5.0 - cam_up[0] * 4.0,
                                            vm_origin[1] + cam_fwd[1] * 28.0 + cam_right[1] * 5.0 - cam_up[1] * 4.0,
                                            vm_origin[2] + cam_fwd[2] * 28.0 + cam_right[2] * 5.0 - cam_up[2] * 4.0,
                                        ];
                                        ControlPoint0::from_angles(fallback_pos, vm_angles[0], vm_angles[1])
                                    });
                                    let pov_idx = pp.entity_id as usize;
                                    if pov_idx < self.player_muzzle_cp0.len() {
                                        self.player_muzzle_cp0[pov_idx] = Some(cp0);
                                    }
                                    let has_pcf = !self.particle_bank.systems.is_empty();
                                    let tick_dt_f64 = tl.tick_interval.max(0.001) as f64;
                                    let cur_time_f64 = self.cur_tick * tick_dt_f64;
                                    let (vm_dt, _) = if has_pcf {
                                        self.vm_particle_mgr.begin_frame(cur_time_f64)
                                    } else {
                                        (0.0, false)
                                    };
                                    vm_fx_active = true;

                                    if !tl.muzzle_flashes.is_empty() {
                                        let lookback = (1.5 / tick_dt_f64).ceil() as i32;
                                        let min_tick = (self.cur_tick.floor() as i32) - lookback;
                                        let max_tick = self.cur_tick.ceil() as i32;
                                        let start =
                                            tl.muzzle_flashes.partition_point(|e| e.tick < min_tick);
                                        let mut pov_minigun = false;
                                        for (rel_i, ev) in
                                            tl.muzzle_flashes[start..].iter().enumerate()
                                        {
                                            if ev.tick > max_tick {
                                                break;
                                            }
                                            let ev_style = ev.style();
                                            if ev.entity_id != pp.entity_id
                                                || ev_style == MuzzleFlashStyle::None
                                            {
                                                continue;
                                            }
                                            let age_secs =
                                                ((self.cur_tick - ev.tick as f64) * tick_dt_f64)
                                                    as f32;
                                            if age_secs < 0.0 {
                                                continue;
                                            }
                                            if ev_style == MuzzleFlashStyle::Minigun {
                                                if age_secs <= 0.14 {
                                                    pov_minigun = true;
                                                }
                                                continue;
                                            }
                                            if age_secs > ev_style.max_burst_age_secs() {
                                                continue;
                                            }
                                            let abs_idx = start + rel_i;
                                            let seed = 0x4D5A_u64.wrapping_add(
                                                (abs_idx as u64)
                                                    .wrapping_mul(11400714819323198485),
                                            );
                                            if has_pcf {
                                                if let Some(sys_name) = ev_style.pcf_system_name() {
                                                    self.vm_particle_mgr.update_burst(
                                                        &self.particle_bank,
                                                        EffectKey::MuzzleFlash(abs_idx),
                                                        sys_name,
                                                        cp0,
                                                        age_secs,
                                                        vm_dt,
                                                        seed,
                                                        1.0,
                                                        None,
                                                        None,
                                                    );
                                                }
                                            } else if age_secs < 0.06 {
                                                let fl = (1.0 - age_secs / 0.06).clamp(0.0, 1.0);
                                                let ang = ((seed & 0xFFFF) as f32 / 65535.0)
                                                    * std::f32::consts::TAU;
                                                push_rotated_fx_billboard(
                                                    cp0.pos,
                                                    8.0 * (0.55 + 0.45 * fl),
                                                    ang,
                                                    cam_right,
                                                    cam_up,
                                                    [2.1 * fl, 1.3 * fl, 0.42 * fl, 0.0],
                                                    5,
                                                    &mut self.vm_fx_verts,
                                                );
                                            }
                                            if let Some((dur, radius, intensity)) =
                                                ev_style.dlight_params()
                                            {
                                                if age_secs < dur {
                                                    let fl = (1.0 - age_secs / dur).clamp(0.0, 1.0);
                                                    let k = fl * fl * intensity;
                                                    self.dlights.push(DynamicLight {
                                                        pos: cp0.pos,
                                                        radius,
                                                        color: [1.45 * k, 0.96 * k, 0.34 * k],
                                                    });
                                                }
                                            }
                                        }
                                        if pov_minigun {
                                            let seed = 0x4D47_u64.wrapping_add(
                                                (pp.entity_id as u64)
                                                    .wrapping_mul(2862933555777941757),
                                            );
                                            if has_pcf {
                                                self.vm_particle_mgr.update_continuous(
                                                    &self.particle_bank,
                                                    EffectKey::MinigunMuzzle(pp.entity_id),
                                                    "muzzle_minigun_constant",
                                                    cp0,
                                                    vm_dt,
                                                    seed,
                                                    1.0,
                                                    0.12,
                                                    None,
                                                    None,
                                                );
                                            } else {
                                                let ang = time_secs * 37.0;
                                                push_rotated_fx_billboard(
                                                    cp0.pos,
                                                    9.0,
                                                    ang,
                                                    cam_right,
                                                    cam_up,
                                                    [1.9, 1.2, 0.38, 0.0],
                                                    5,
                                                    &mut self.vm_fx_verts,
                                                );
                                            }
                                            let flicker =
                                                0.72 + 0.28 * (time_secs * 53.0).sin().abs();
                                            if let Some((_, radius, intensity)) =
                                                MuzzleFlashStyle::Minigun.dlight_params()
                                            {
                                                let k = intensity * flicker;
                                                self.dlights.push(DynamicLight {
                                                    pos: cp0.pos,
                                                    radius,
                                                    color: [1.45 * k, 0.96 * k, 0.34 * k],
                                                });
                                            }
                                        }
                                    }

                                    if has_pcf {
                                        self.vm_particle_mgr.finish_step(
                                            &self.particle_bank,
                                            vm_dt,
                                            None,
                                        );
                                        let vm_out = &mut self.vm_fx_verts;
                                        self.vm_particle_mgr.emit_sorted_quads_frustum_into(
                                            &self.particle_bank,
                                            cam_pos,
                                            Some(cam_fwd),
                                            cam_right,
                                            cam_up,
                                            None,
                                            vm_out,
                                            |q, dst| write_particle_quad_raw(q, dst),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !vm_fx_active {
                self.vm_particle_mgr.clear();
            }
            if let Some(t) = t_vm {
                viewmodel_ns += t.elapsed().as_nanos() as u64;
            }

            // Live TF2 projectiles (rockets, pipes, stickies, arrows, flares, syringes!)
            let t_proj = if prof_frame { Some(Instant::now()) } else { None };
            let fallback_rocket = if self.gui.show_class_models {
                renderer.rocket_mesh()
            } else {
                Default::default()
            };
            for pr in &self.sampled.projectiles {
                if pr.no_model() {
                    continue;
                }
                let skin = if pr.team == 3 { 1 } else { 0 };
                let dyn_entry = if self.gui.show_class_models {
                    self.model_pack
                        .precache_props
                        .get(&(pr.model_index, skin))
                        .or_else(|| self.model_pack.precache_props.get(&(pr.model_index, 0)))
                } else {
                    None
                };

                let (slices, use_dir_orient) = if let Some(de) = dyn_entry {
                    (de.slices, de.is_y_aligned_proj || pr.angles == [0.0; 3])
                } else {
                    (
                        ModelSlices {
                            opaque: fallback_rocket,
                            ..Default::default()
                        },
                        true,
                    )
                };

                if !slices.is_empty() {
                    let peid = (pr.entity_id as usize).min(self.proj_light_cache.len() - 1);
                    let (amb_top, amb_bot, sun_vis, pr_cubemap_id) = sample_cached_lighting(
                        &mut self.proj_light_cache[peid],
                        self.light_cache_gen,
                        pr.origin,
                        9.0,
                        bsp_tree,
                        &bsp_env,
                    );
                    let tint = if pr.critical {
                        [1.45, 1.25, 0.45]
                    } else if pr.team == 2 {
                        [1.15, 0.95, 0.92]
                    } else if pr.team == 3 {
                        [0.92, 1.05, 1.2]
                    } else {
                        [1.0, 1.0, 1.0]
                    };
                    let angles_deg = if use_dir_orient {
                        let pr_yaw = pr.dir[1].atan2(pr.dir[0]).to_degrees();
                        let pr_horiz = (pr.dir[0] * pr.dir[0] + pr.dir[1] * pr.dir[1]).sqrt();
                        let pr_pitch = (-pr.dir[2]).atan2(pr_horiz).to_degrees();
                        [pr_pitch, pr_yaw, 0.0]
                    } else {
                        pr.angles
                    };
                    let m4 = mat3x4_to_col_major_mat4(transform_3x4(pr.origin, angles_deg, 1.1));
                    let pr_uber = if pr.critical { 1.0 } else { 0.35 };
                    slices.for_each_non_empty(|slice, blend| {
                        self.model_draws.push(ModelDraw {
                            slice,
                            blend,
                            model_mat: m4,
                            bound_center: pr.origin,
                            bound_radius: 48.0,
                            tint,
                            uber_glow: pr_uber,
                            burn_level: 0.0,
                            amb_top,
                            sun_vis,
                            amb_bot,
                            bone_offset: u32::MAX,
                            cubemap_id: pr_cubemap_id,
                            override_mat_id: 0,
                            invuln_state: 0,
                            has_item_paint: false,
                        });
                    });
                } else {
                    let col = if pr.critical {
                        [1.0, 0.92, 0.20, 1.0]
                    } else if pr.team == 2 {
                        [1.0, 0.42, 0.18, 0.9]
                    } else if pr.team == 3 {
                        [0.28, 0.76, 1.0, 0.9]
                    } else {
                        [1.0, 1.0, 1.0, 0.9]
                    };
                    self.instances.push(EntityInstance {
                        pos_yaw: [pr.origin[0], pr.origin[1], pr.origin[2], 0.0],
                        scale_pad: [11.0, 11.0, 11.0, 0.0],
                        color: col,
                    });
                }
            }

            if let Some(t) = t_proj {
                projectiles_ns += t.elapsed().as_nanos() as u64;
            }

            // Live dynamic map & gameplay entities: Payload Cart, Sentries, Dispensers, Teleporters,
            // moving spawn doors (`*N`), health/ammo kits, resupply cabinets, & map `prop_dynamic`s!
            if let Some(tl) = &self.timeline {
                let t_dp_all = if prof_frame { Some(Instant::now()) } else { None };
                let mut active_submodel_mask = [0u64; 8];
                self.dyn_prop_anim_frame_cache.clear();
                for dp in &self.sampled.dynamic_props {
                    let Some(mpath) =
                        resolve_model_path(&tl.model_precache, &tl.dynamic_models, dp.model_index)
                    else {
                        continue;
                    };
                    if let Some(sub_str) = mpath.strip_prefix('*') {
                        if let Ok(model_idx) = sub_str.parse::<usize>() {
                            if model_idx > 0 {
                                if model_idx < 512 {
                                    active_submodel_mask[model_idx >> 6] |= 1u64 << (model_idx & 63);
                                }
                                let m = transform_3x4(dp.origin, dp.angles, dp.scale);
                                self.submodel_draws.push(SubmodelDraw {
                                    model_idx,
                                    model_mat: mat3x4_to_col_major_mat4(m),
                                });
                            }
                        }
                    } else if self.gui.show_class_models {
                        // Keep control point holograms synced to live `CTFObjectiveResource`
                        // even while persisted out of the POV player's PVS!
                        let mut eff_skin = dp.skin as i32;
                        let mut eff_body = dp.body;
                        if ends_with_ascii_icase(mpath, "cappoint_hologram.mdl") {
                            if let (Some(obj), Some(cp_idx)) =
                                (self.sampled.objective, bsp_tree.cp_index_at(dp.origin))
                            {
                                if obj.valid && (cp_idx as usize) < 8 {
                                    let owner = obj.owner[cp_idx as usize];
                                    eff_body = owner as u16;
                                    eff_skin = if owner == 0 {
                                        2
                                    } else {
                                        owner.saturating_sub(2) as i32
                                    };
                                }
                            }
                        }
                        let entry = self
                            .model_pack
                            .precache_props
                            .get(&(dp.model_index, eff_skin))
                            .or_else(|| {
                                self.path_lower_scratch.clear();
                                for b in mpath.trim().bytes() {
                                    self.path_lower_scratch.push(if b == b'\\' {
                                        '/'
                                    } else {
                                        (b.to_ascii_lowercase()) as char
                                    });
                                }
                                self.model_pack
                                    .get_path_prop(self.path_lower_scratch.as_str(), eff_skin)
                            })
                            .or_else(|| self.model_pack.precache_props.get(&(dp.model_index, 0)));
                        if let Some(de) = entry {
                            if de.has_any_geometry() {
                                let dp_bound_r = de.bound_radius * dp.scale.max(1.0);
                                if dp_bound_r > 0.0
                                    && !frame_frustum
                                        .sphere_visible(dp.origin, dp_bound_r.max(32.0))
                                {
                                    continue;
                                }
                                let t_dpl = if prof_frame { Some(Instant::now()) } else { None };
                                let dpeid =
                                    (dp.entity_id as usize).min(self.prop_light_cache.len() - 1);
                                let light_pos = bsp_tree
                                    .resolve_prop_lighting_origin(dp.origin)
                                    .unwrap_or([dp.origin[0], dp.origin[1], dp.origin[2] + 24.0]);
                                let (amb_top, amb_bot, sun_vis, dp_cubemap_id) =
                                    sample_cached_lighting(
                                        &mut self.prop_light_cache[dpeid],
                                        self.light_cache_gen,
                                        light_pos,
                                        0.25,
                                        bsp_tree,
                                        &bsp_env,
                                    );
                                if let Some(t) = t_dpl {
                                    dyn_props_light_ns += t.elapsed().as_nanos() as u64;
                                    props_lit += 1;
                                }
                                let m4 = mat3x4_to_col_major_mat4(transform_3x4(
                                    dp.origin, dp.angles, dp.scale,
                                ));
                                let bone_offset = if let Some(ref prop_anim) = de.prop_anim {
                                    let cache_key = if dp.overlays.is_empty() {
                                        Some((
                                            std::sync::Arc::as_ptr(prop_anim) as usize,
                                            dp.sequence,
                                            dp.seq_start_tick,
                                            dp.playback_rate.to_bits(),
                                            dp.cycle.to_bits(),
                                            dp.client_side_anim,
                                            [
                                                dp.pose_params[0].to_bits(),
                                                dp.pose_params[1].to_bits(),
                                                dp.pose_params[2].to_bits(),
                                                dp.pose_params[3].to_bits(),
                                            ],
                                        ))
                                    } else {
                                        None
                                    };
                                    if let Some(ck) = cache_key {
                                        if let Some(&(_, cached_boff)) = self
                                            .dyn_prop_anim_frame_cache
                                            .iter()
                                            .find(|&&(k, _)| k == ck)
                                        {
                                            cached_boff
                                        } else if self.bone_mats.len() + prop_anim.mesh_bones.len()
                                            <= MAX_BONE_MATRICES
                                        {
                                            let entity_time_secs = (self.sampled.entity_tick_f
                                                * tl.tick_interval as f64)
                                                as f32;
                                            let boff = prop_anim.evaluate(
                                                dp.sequence,
                                                dp.seq_start_tick,
                                                dp.playback_rate,
                                                dp.cycle,
                                                dp.client_side_anim,
                                                &dp.pose_params,
                                                &dp.overlays,
                                                self.sampled.entity_tick_f,
                                                tl.tick_interval as f64,
                                                entity_time_secs,
                                                &mut self.bone_mats,
                                            );
                                            self.dyn_prop_anim_frame_cache.push((ck, boff));
                                            boff
                                        } else {
                                            u32::MAX
                                        }
                                    } else if self.bone_mats.len() + prop_anim.mesh_bones.len()
                                        <= MAX_BONE_MATRICES
                                    {
                                        let entity_time_secs =
                                            (self.sampled.entity_tick_f * tl.tick_interval as f64)
                                                as f32;
                                        prop_anim.evaluate(
                                            dp.sequence,
                                            dp.seq_start_tick,
                                            dp.playback_rate,
                                            dp.cycle,
                                            dp.client_side_anim,
                                            &dp.pose_params,
                                            &dp.overlays,
                                            self.sampled.entity_tick_f,
                                            tl.tick_interval as f64,
                                            entity_time_secs,
                                            &mut self.bone_mats,
                                        )
                                    } else {
                                        u32::MAX
                                    }
                                } else {
                                    u32::MAX
                                };
                                let dp_first_draw = self.model_draws.len();
                                let mut emit_slices = |slices: ModelSlices| {
                                    slices.for_each_non_empty(|slice, blend| {
                                        self.model_draws.push(ModelDraw {
                                            slice,
                                            blend,
                                            model_mat: m4,
                                            bound_center: dp.origin,
                                            bound_radius: dp_bound_r,
                                            tint: [1.0, 1.0, 1.0],
                                            uber_glow: 0.0,
                                            burn_level: 0.0,
                                            amb_top,
                                            sun_vis,
                                            amb_bot,
                                            bone_offset,
                                            cubemap_id: dp_cubemap_id,
                                            override_mat_id: 0,
                                            invuln_state: 0,
                                            has_item_paint: false,
                                        });
                                    });
                                };
                                if !de.bodyparts.is_empty() {
                                    for bp in &de.bodyparts {
                                        if bp.variants.is_empty() {
                                            continue;
                                        }
                                        let vi = ((eff_body as usize)
                                            / (bp.base as usize).max(1))
                                            % bp.variants.len();
                                        emit_slices(bp.variants[vi]);
                                    }
                                } else {
                                    emit_slices(de.slices);
                                }
                                let dp_end_draw = self.model_draws.len();
                                if dp_end_draw > dp_first_draw {
                                    let esc = self.sampled.match_hud.map(|mh| mh.escort);
                                    let is_payload_cart = esc.is_some_and(|e| {
                                        e.active
                                            && ((e.glow_ent != 0 && dp.entity_id == e.glow_ent)
                                                || (de.prop_flags & DYN_PROP_FLAG_CART) != 0)
                                    });
                                    let dp_glow_col = if is_payload_cart {
                                        // Modern TF2 renders the payload cart team outline both occluded
                                        // and unoccluded (`pl_swiftwater_outdoor`, `pl_barnblitz_payload`).
                                        let ct = esc
                                            .map(|e| if e.team == 2 || e.team == 3 { e.team } else { 3 })
                                            .unwrap_or(3);
                                        Some((team_glow_rgb(ct), 2u8))
                                    } else if dp.obj_kind == 5 {
                                        // CTF Intelligence briefcase (`CCaptureFlag`)
                                        Some((
                                            team_glow_rgb(if dp.team == 2 || dp.team == 3 {
                                                dp.team
                                            } else {
                                                3
                                            }),
                                            2u8,
                                        ))
                                    } else if dp.obj_kind == 6
                                        && pov_alive_for_glow
                                        && dp.item_def_index > 0
                                        && self
                                            .model_pack
                                            .item_schema
                                            .can_class_equip(dp.item_def_index, pov_class_for_glow)
                                    {
                                        // Dropped weapon (`CTFDroppedWeapon`, `tf_dropped_weapon.cpp:401-445`):
                                        // bright TF2 yellow when unoccluded, usable by POV class (including
                                        // matching item_def_index, e.g. dropped Original on koth_harvest),
                                        // and within pickup sight (~420 HU).
                                        let dx = dp.origin[0] - cam_pos[0];
                                        let dy = dp.origin[1] - cam_pos[1];
                                        let dz = dp.origin[2] - cam_pos[2];
                                        let d2 = dx * dx + dy * dy + dz * dz;
                                        if d2 < 420.0 * 420.0
                                            && bsp_tree.has_los(
                                                cam_pos,
                                                [dp.origin[0], dp.origin[1], dp.origin[2] + 8.0],
                                            )
                                        {
                                            Some(([0.745, 0.773, 0.157], 1u8))
                                        } else {
                                            None
                                        }
                                    } else if xray_active
                                        && (dp.obj_kind == 1 || dp.obj_kind == 2 || dp.obj_kind == 3)
                                        && dp.team == pov_team_for_glow
                                    {
                                        // Friendly Engineer buildings during post-spawn / spectator X-ray
                                        Some((team_glow_rgb(dp.team), 0u8))
                                    } else {
                                        None
                                    };
                                    if let Some((gcol, gmode)) = dp_glow_col {
                                        for md in &self.model_draws[dp_first_draw..dp_end_draw] {
                                            self.glow_draws.push(GlowDraw {
                                                slice: md.slice,
                                                model_mat: md.model_mat,
                                                bound_center: md.bound_center,
                                                bound_radius: md.bound_radius,
                                                bone_offset: md.bone_offset,
                                                color: gcol,
                                                mode: gmode,
                                            });
                                        }
                                    }
                                }
                                if (de.prop_flags & DYN_PROP_FLAG_GROUND_SHADOW) != 0 {
                                    push_ground_shadow(dp.origin, 26.0, 0.38, &mut self.fx_verts);
                                }
                            }
                        }
                    }
                }

                // BSP `LUMP_ENTITIES` fallback seeds for map-owned doors, `prop_dynamic`s,
                // health/ammo pickups, and control point holograms OUTSIDE the POV player's
                // live network PVS (before their live server edict has ever been observed).
                // Inside the POV player's live PVS, Source Engine transmits every enabled
                // `prop_dynamic` / `func_door` / pickup over the wire — if absent from the demo,
                // it is Disabled (`EF_NODRAW`, e.g. post-cap stage signs like `pl_pier`'s
                // `sign_cp1_prop`) or picked up on the live server!
                let active_stage = bsp_tree.stage_for_pos(cam_pos).or_else(|| {
                    let s = bsp_tree.nearest_stage_for_pos(cam_pos);
                    if s >= 0 { Some(s as usize) } else { None }
                });
                let pov_cl = if self.sampled.pov_origin != [0.0; 3] {
                    bsp_tree.cluster_for_pos(self.sampled.pov_origin)
                } else {
                    -1
                };
                if pov_cl != self.pov_pvs_cluster {
                    self.pov_pvs_cluster = pov_cl;
                    if pov_cl >= 0 {
                        if !bsp_tree.decompress_pvs_into(pov_cl as usize, &mut self.pov_pvs_bits) {
                            self.pov_pvs_bits.clear();
                        }
                    } else {
                        self.pov_pvs_bits.clear();
                    }
                }
                let pov_pvs_valid = self.pov_pvs_cluster >= 0 && !self.pov_pvs_bits.is_empty();
                for (si, seed) in bsp_tree.seed_submodels.iter().enumerate() {
                    if seed.stage >= 0 && active_stage.is_some_and(|st| seed.stage as usize != st) {
                        continue;
                    }
                    if pov_pvs_valid && BspTree::is_cluster_in_pvs(&self.pov_pvs_bits, seed.cluster)
                    {
                        continue;
                    }
                    let sup = self
                        .seed_submodel_suppress_tick
                        .get(si)
                        .copied()
                        .unwrap_or(i32::MAX);
                    if cur_tick_i >= sup {
                        continue;
                    }
                    if seed.model_idx < 512
                        && (active_submodel_mask[seed.model_idx >> 6]
                            & (1u64 << (seed.model_idx & 63)))
                            != 0
                    {
                        continue;
                    }
                    let m = transform_3x4(seed.origin, seed.angles, 1.0);
                    self.submodel_draws.push(SubmodelDraw {
                        model_idx: seed.model_idx,
                        model_mat: mat3x4_to_col_major_mat4(m),
                    });
                }
                if self.gui.show_class_models && !bsp_tree.seed_props.is_empty() {
                    self.seed_prop_anim_frame_cache.clear();
                    if self.seed_prop_light_cache.len() < bsp_tree.seed_props.len() {
                        self.seed_prop_light_cache
                            .resize(bsp_tree.seed_props.len(), EntityLightCache::default());
                    }
                    for (si, seed) in bsp_tree.seed_props.iter().enumerate() {
                        if seed.stage >= 0
                            && active_stage.is_some_and(|st| seed.stage as usize != st)
                        {
                            continue;
                        }
                        if !matches!(seed.kind, BspSeedKind::ControlPoint { .. })
                            && pov_pvs_valid
                            && BspTree::is_cluster_in_pvs(&self.pov_pvs_bits, seed.cluster)
                        {
                            continue;
                        }
                        let sup = self
                            .seed_prop_suppress_tick
                            .get(si)
                            .copied()
                            .unwrap_or(i32::MAX);
                        if cur_tick_i >= sup {
                            continue;
                        }
                        let (mdl_str, eff_skin, eff_body) = match seed.kind {
                            BspSeedKind::ControlPoint {
                                cp_index,
                                default_owner,
                            } => {
                                let owner = self
                                    .sampled
                                    .objective
                                    .filter(|o| o.valid && (cp_index as usize) < 8)
                                    .map(|o| o.owner[cp_index as usize])
                                    .unwrap_or(default_owner);
                                let m = if let Some(ref cms) = seed.cp_models {
                                    match owner {
                                        2 => cms[1].as_str(),
                                        3 => cms[2].as_str(),
                                        _ => cms[0].as_str(),
                                    }
                                } else {
                                    seed.model.as_str()
                                };
                                let sk = if owner == 0 {
                                    2
                                } else {
                                    owner.saturating_sub(2) as i32
                                };
                                (m, sk, owner as u16)
                            }
                            _ => (seed.model.as_str(), seed.skin as i32, seed.body),
                        };
                        let Some(de) = self.model_pack.get_path_prop(mdl_str, eff_skin) else {
                            continue;
                        };
                        if !de.has_any_geometry() {
                            continue;
                        }
                        let sp_bound_r = de.bound_radius * seed.scale.max(1.0);
                        if sp_bound_r > 0.0
                            && !frame_frustum.sphere_visible(seed.origin, sp_bound_r)
                        {
                            continue;
                        }
                        let t_dpl = if prof_frame { Some(Instant::now()) } else { None };
                        let light_pos = bsp_tree
                            .resolve_prop_lighting_origin(seed.origin)
                            .unwrap_or([seed.origin[0], seed.origin[1], seed.origin[2] + 24.0]);
                        let (amb_top, amb_bot, sun_vis, dp_cubemap_id) = sample_cached_lighting(
                            &mut self.seed_prop_light_cache[si],
                            self.light_cache_gen,
                            light_pos,
                            0.25,
                            bsp_tree,
                            &bsp_env,
                        );
                        if let Some(t) = t_dpl {
                            dyn_props_light_ns += t.elapsed().as_nanos() as u64;
                            props_lit += 1;
                        }
                        let m4 = mat3x4_to_col_major_mat4(transform_3x4(
                            seed.origin,
                            seed.angles,
                            seed.scale,
                        ));
                        let bone_offset = if let Some(ref prop_anim) = de.prop_anim {
                            let anim_key = std::sync::Arc::as_ptr(prop_anim) as usize;
                            if let Some(&(_, cached_boff)) = self
                                .seed_prop_anim_frame_cache
                                .iter()
                                .find(|&&(k, _)| k == anim_key)
                            {
                                cached_boff
                            } else if self.bone_mats.len() + prop_anim.mesh_bones.len()
                                <= MAX_BONE_MATRICES
                            {
                                let boff = prop_anim.evaluate(
                                    0,
                                    0,
                                    1.0,
                                    0.0,
                                    true,
                                    &[0.0; 4],
                                    &[],
                                    self.cur_tick,
                                    tl.tick_interval as f64,
                                    time_secs,
                                    &mut self.bone_mats,
                                );
                                self.seed_prop_anim_frame_cache.push((anim_key, boff));
                                boff
                            } else {
                                u32::MAX
                            }
                        } else {
                            u32::MAX
                        };
                        let mut emit_slices = |slices: ModelSlices| {
                            slices.for_each_non_empty(|slice, blend| {
                                self.model_draws.push(ModelDraw {
                                    slice,
                                    blend,
                                    model_mat: m4,
                                    bound_center: seed.origin,
                                    bound_radius: de.bound_radius,
                                    tint: [1.0, 1.0, 1.0],
                                    uber_glow: 0.0,
                                    burn_level: 0.0,
                                    amb_top,
                                    sun_vis,
                                    amb_bot,
                                    bone_offset,
                                    cubemap_id: dp_cubemap_id,
                                    override_mat_id: 0,
                                    invuln_state: 0,
                                    has_item_paint: false,
                                });
                            });
                        };
                        if !de.bodyparts.is_empty() {
                            for bp in &de.bodyparts {
                                if bp.variants.is_empty() {
                                    continue;
                                }
                                let vi =
                                    ((eff_body as usize) / (bp.base as usize).max(1))
                                        % bp.variants.len();
                                emit_slices(bp.variants[vi]);
                            }
                        } else {
                            emit_slices(de.slices);
                        }
                    }
                }

                if let Some(t) = t_dp_all {
                    dyn_props_other_ns = (t.elapsed().as_nanos() as u64).saturating_sub(dyn_props_light_ns);
                }

                // Real-time TF2 Combat FX: projected world blood & scorch decals, Medigun healing
                // beams, authentic `.pcf` SpriteCard fire, flamethrowers, burning players, wall/midair
                // explosions, rocket trails, airblasts, overhead crit/minicrit text, tracers, & dynamic lights!
                if self.gui.show_combat_fx {
                    let t_dec = if prof_frame { Some(Instant::now()) } else { None };
                    emit_world_decals(
                        tl,
                        self.cur_tick,
                        cam_pos,
                        cam_fwd,
                        bsp_tree,
                        &bsp_env,
                        self.particle_bank.decal_tex_ids,
                        &mut self.decal_cache,
                        &mut self.frame_pool,
                        &mut self.fx_verts,
                    );
                    if let Some(t) = t_dec {
                        decals_ns += t.elapsed().as_nanos() as u64;
                    }
                    let t_fx = if prof_frame { Some(Instant::now()) } else { None };
                    emit_combat_fx(
                        tl,
                        &self.sampled,
                        self.cur_tick,
                        time_secs,
                        self.cam_mode,
                        self.follow_entity,
                        cam_pos,
                        cam_fwd,
                        cam_right,
                        cam_up,
                        cam_pitch,
                        cam_yaw,
                        active_fov,
                        source_fov_43_to_fov_y(self.gui.vm_fov_deg),
                        aspect,
                        bsp_tree,
                        &self.player_muzzle_cp0,
                        &self.player_burn_hitboxes,
                        self.player_burn_mask,
                        &self.player_burn_yaws,
                        &self.particle_bank,
                        &mut self.particle_mgr,
                        &mut self.trail_pts,
                        &mut self.fx_verts,
                        &mut self.vm_fx_verts,
                        &mut self.dlights,
                    );
                    if let Some(t) = t_fx {
                        combat_fx_ns += t.elapsed().as_nanos() as u64;
                    }
                }
            }

            // Static BSP `point_spotlight` volumetric light cones & `env_sprite`/`env_lightglow` lamp halos
            let t_mfx = if prof_frame { Some(Instant::now()) } else { None };
            if !bsp_tree.map_spotlights.is_empty() || !bsp_tree.map_light_glows.is_empty() {
                emit_map_light_fx(
                    bsp_tree,
                    cam_pos,
                    cam_fwd,
                    cam_right,
                    cam_up,
                    &mut self.fx_verts,
                );
            }
            if let Some(t) = t_mfx {
                map_fx_ns += t.elapsed().as_nanos() as u64;
            }

            // Keep the 16 closest dynamic point lights to the active camera
            if self.dlights.len() > MAX_DYNAMIC_LIGHTS {
                self.dlights.sort_by(|a, b| {
                    let da = (a.pos[0] - cam_pos[0]).powi(2)
                        + (a.pos[1] - cam_pos[1]).powi(2)
                        + (a.pos[2] - cam_pos[2]).powi(2);
                    let db = (b.pos[0] - cam_pos[0]).powi(2)
                        + (b.pos[1] - cam_pos[1]).powi(2)
                        + (b.pos[2] - cam_pos[2]).powi(2);
                    da.total_cmp(&db)
                });
                self.dlights.truncate(MAX_DYNAMIC_LIGHTS);
            }
        }

        let pov_invuln_overlay: u8 = if self.cam_mode == CameraMode::Pov && self.gui.show_combat_fx
        {
            self.sampled
                .players
                .iter()
                .find(|p| p.is_pov() && p.is_alive())
                .and_then(|p| {
                    if p.is_invulnerable() || p.is_megahealed() {
                        Some(if p.team == 3 { 2u8 } else { 1u8 })
                    } else {
                        None
                    }
                })
                .unwrap_or(0)
        } else {
            0
        };

        // Build optional live 3D HUD Class Portrait (`cl_hud_playerclass_use_playermodel 1`)
        let t_port = if prof_frame { Some(Instant::now()) } else { None };
        self.portrait_draws.clear();
        let mut portrait_vp_opt: Option<Mat4> = None;
        if render_scene
            && self.gui.show_tf2_hud
            && self.gui.show_3d_class_portrait
            && self.gui.show_class_models
            && self.cam_mode == CameraMode::Pov
        {
            if let (Some(tl), Some(vgui)) = (self.timeline.as_ref(), self.vgui_hud.as_ref()) {
                if let Some(pov) = self
                    .sampled
                    .players
                    .iter()
                    .find(|p| p.is_pov() && p.is_alive())
                    .copied()
                {
                    let is_disguised = pov.class_id == 8
                        && self.sampled.pov_hud.disguise_class >= 1
                        && self.sampled.pov_hud.disguise_class <= 9;
                    let disp_class = if is_disguised {
                        self.sampled.pov_hud.disguise_class
                    } else {
                        pov.class_id
                    };
                    let disp_team = if is_disguised && (self.sampled.pov_hud.disguise_team == 2 || self.sampled.pov_hud.disguise_team == 3) {
                        self.sampled.pov_hud.disguise_team
                    } else {
                        pov.team
                    };
                    let cid = (disp_class as usize).min(9);
                    if let Some(cam) = vgui.portrait_camera_for_class(disp_class) {
                        let is_invuln = pov.is_invulnerable();
                        let class_slice = renderer.class_mesh(disp_class, disp_team, is_invuln);
                        if class_slice.index_count > 0 {
                            let team_slot = if disp_team == 3 { 1usize } else { 0usize };
                            let skin_slot = if is_invuln { team_slot + 2 } else { team_slot };
                            let invuln_state: u8 = if is_invuln { 1 } else { 0 };
                            let invuln_override_mat: u16 = if is_invuln {
                                self.model_pack.invuln_mat_ids[team_slot]
                            } else {
                                0
                            };
                            let weap_opt = if !is_disguised {
                                self.model_pack
                                    .precache_weapons
                                    .get(&pov.weapon_model_index)
                                    .or_else(|| self.model_pack.class_default_weapons[cid].as_ref())
                            } else {
                                self.model_pack.class_default_weapons[cid].as_ref()
                            };
                            let stance = if pov.is_carrying_object() && !is_disguised {
                                WeaponStance::BuildingDeployed
                            } else {
                                weap_opt
                                    .map(|wm| wm.stance_by_class[cid])
                                    .unwrap_or(WeaponStance::Primary)
                            };
                            let mut hidden_bg_mask = 0u32;
                            if self.gui.show_wearables && !is_disguised {
                                for wr in &self.sampled.wearables {
                                    if wr.owner_entity == pov.entity_id {
                                        hidden_bg_mask |= self
                                            .model_pack
                                            .item_schema
                                            .hidden_player_bodygroups(wr.item_def_index, wr.item_style);
                                    }
                                }
                            }
                            let p_amb_top = [0.54, 0.54, 0.56];
                            let p_amb_bot = [0.34, 0.34, 0.38];
                            let p_sun_vis = 0.92;
                            let world_p_3x4 = transform_3x4(cam.origin, cam.angles, 1.0);
                            let world_p_mat4 = mat3x4_to_col_major_mat4(world_p_3x4);
                            let mut bone_off = u32::MAX;
                            let mut evaluated_anim = false;
                            if let Some(anim) = &self.model_pack.class_anims[cid] {
                                if self.bone_mats.len() + anim.mesh_bones.len() <= MAX_BONE_MATRICES {
                                    self.portrait_anim_state.update(
                                        self.cur_tick,
                                        tl.tick_interval,
                                        [0.0; 3],
                                        [0.0; 3],
                                        0.0,
                                        disp_class,
                                        stance,
                                        AirMode::Ground,
                                        false,
                                        false,
                                        anim.stance_cps(stance),
                                        PlayerGestureInput::default(),
                                    );
                                    let (bo, _wr, _wl) = anim.evaluate_pose(
                                        &self.portrait_anim_state,
                                        0.0,
                                        0.0,
                                        &mut self.bone_mats,
                                        &mut self.player_globals,
                                    );
                                    bone_off = bo;
                                    evaluated_anim = true;
                                }
                            }
                            let bodyparts = &self.model_pack.class_bodyparts[cid];
                            if !bodyparts.is_empty() {
                                for bp in bodyparts {
                                    if bp.variants.is_empty() {
                                        continue;
                                    }
                                    let mut var_idx = if is_disguised {
                                        0
                                    } else {
                                        ((pov.body as usize) / (bp.base as usize).max(1))
                                            % bp.variants.len()
                                    };
                                    if bp.hide_bit != 0
                                        && (hidden_bg_mask & bp.hide_bit) != 0
                                        && bp.variants.len() > 1
                                    {
                                        var_idx = 1;
                                    }
                                    let sl = bp.variants[var_idx][skin_slot];
                                    if sl.index_count > 0 {
                                        self.portrait_draws.push(ModelDraw {
                                            slice: sl,
                                            blend: ModelBlendPass::Opaque,
                                            model_mat: world_p_mat4,
                                            bound_center: [0.0; 3],
                                            bound_radius: 0.0,
                                            tint: [1.0, 1.0, 1.0],
                                            uber_glow: 0.0,
                                            burn_level: 0.0,
                                            amb_top: p_amb_top,
                                            sun_vis: p_sun_vis,
                                            amb_bot: p_amb_bot,
                                            bone_offset: bone_off,
                                            cubemap_id: 0,
                                            override_mat_id: 0,
                                            invuln_state,
                                            has_item_paint: false,
                                        });
                                    }
                                }
                            } else {
                                self.portrait_draws.push(ModelDraw {
                                    slice: class_slice,
                                    blend: ModelBlendPass::Opaque,
                                    model_mat: world_p_mat4,
                                    bound_center: [0.0; 3],
                                    bound_radius: 0.0,
                                    tint: [1.0, 1.0, 1.0],
                                    uber_glow: 0.0,
                                    burn_level: 0.0,
                                    amb_top: p_amb_top,
                                    sun_vis: p_sun_vis,
                                    amb_bot: p_amb_bot,
                                    bone_offset: bone_off,
                                    cubemap_id: 0,
                                    override_mat_id: 0,
                                    invuln_state,
                                    has_item_paint: false,
                                });
                            }

                            if evaluated_anim {
                                if let Some(anim) = &self.model_pack.class_anims[cid] {
                                    // Bone-merge active world weapon into portrait hand
                                    if let Some(wm) = weap_opt {
                                        let weap_slice = wm.skins[team_slot];
                                        if !weap_slice.is_empty() {
                                            let fb_hand = if wm.use_left_hand {
                                                anim.weapon_bone_l_idx.or(anim.weapon_bone_idx)
                                            } else {
                                                anim.weapon_bone_idx.or(anim.weapon_bone_l_idx)
                                            };
                                            let pmap = wm
                                                .bonemerge_map_for_class(cid, &anim.bone_name_to_idx);
                                            if let Some((bm, _)) = bonemerge_onto_skeleton_mapped(
                                                &self.player_globals,
                                                pmap,
                                                fb_hand,
                                                &wm.bones,
                                                &wm.local_binds,
                                                None,
                                                MAX_BONE_MATRICES,
                                                0.0,
                                                None,
                                                &mut self.bone_mats,
                                            ) {
                                                let (wm_m4, wm_boff) = match bm {
                                                    BoneMergeResult::Rigid(local_m) => (
                                                        mat3x4_to_col_major_mat4(mul_mat3x4(
                                                            world_p_3x4,
                                                            local_m,
                                                        )),
                                                        u32::MAX,
                                                    ),
                                                    BoneMergeResult::Skinned(bo) => (world_p_mat4, bo),
                                                };
                                                weap_slice.for_each_non_empty(|slice, blend| {
                                                    self.portrait_draws.push(ModelDraw {
                                                        slice,
                                                        blend: if invuln_override_mat != 0 {
                                                            ModelBlendPass::Opaque
                                                        } else {
                                                            blend
                                                        },
                                                        model_mat: wm_m4,
                                                        bound_center: [0.0; 3],
                                                        bound_radius: 0.0,
                                                        tint: [1.0, 1.0, 1.0],
                                                        uber_glow: 0.0,
                                                        burn_level: 0.0,
                                                        amb_top: p_amb_top,
                                                        sun_vis: p_sun_vis,
                                                        amb_bot: p_amb_bot,
                                                        bone_offset: wm_boff,
                                                        cubemap_id: 0,
                                                        override_mat_id: invuln_override_mat,
                                                        invuln_state,
                                                        has_item_paint: false,
                                                    });
                                                });
                                            }
                                        }
                                    }

                                    // Bone-merge equipped cosmetics & hats onto portrait merc!
                                    if self.gui.show_wearables && !is_disguised {
                                        for wr in &self.sampled.wearables {
                                            if wr.owner_entity != pov.entity_id || wr.model_index == 0 {
                                                continue;
                                            }
                                            let Some(wmesh) =
                                                self.model_pack.precache_wearables.get(&wr.model_index)
                                            else {
                                                continue;
                                            };
                                            if wmesh.skins.is_empty() {
                                                continue;
                                            }
                                            let raw_skin = self
                                                .model_pack
                                                .item_schema
                                                .resolve_skin(wr.item_def_index, wr.item_style, disp_team)
                                                .unwrap_or_else(|| {
                                                    if wr.skin >= 0 && (wr.skin as usize) < wmesh.skins.len() {
                                                        wr.skin as usize
                                                    } else if team_slot < wmesh.skins.len() {
                                                        team_slot
                                                    } else {
                                                        0
                                                    }
                                                });
                                            let wr_skin = raw_skin.min(wmesh.skins.len() - 1);
                                            let style_bg_ov = self
                                                .model_pack
                                                .item_schema
                                                .style_bodygroup_override(wr.item_def_index, wr.item_style);
                                            let (has_item_paint, wr_tint) =
                                                if invuln_override_mat != 0 || wr.paint_rgb == 0 {
                                                    (false, [1.0, 1.0, 1.0])
                                                } else {
                                                    let r = ((wr.paint_rgb >> 16) & 0xFF) as f32 * (1.0 / 255.0);
                                                    let g = ((wr.paint_rgb >> 8) & 0xFF) as f32 * (1.0 / 255.0);
                                                    let b = (wr.paint_rgb & 0xFF) as f32 * (1.0 / 255.0);
                                                    (
                                                        true,
                                                        [
                                                            srgb_to_linear_ch(r),
                                                            srgb_to_linear_ch(g),
                                                            srgb_to_linear_ch(b),
                                                        ],
                                                    )
                                                };
                                            let wr_pmap = wmesh
                                                .bonemerge_map_for_class(cid, &anim.bone_name_to_idx);
                                            if let Some((bm, _)) = bonemerge_onto_skeleton_mapped(
                                                &self.player_globals,
                                                wr_pmap,
                                                anim.head_bone_idx,
                                                &wmesh.bones,
                                                &wmesh.local_binds,
                                                None,
                                                MAX_BONE_MATRICES,
                                                0.0,
                                                None,
                                                &mut self.bone_mats,
                                            ) {
                                                let (m4, boff) = match bm {
                                                    BoneMergeResult::Rigid(local_m) => (
                                                        mat3x4_to_col_major_mat4(mul_mat3x4(
                                                            world_p_3x4,
                                                            local_m,
                                                        )),
                                                        u32::MAX,
                                                    ),
                                                    BoneMergeResult::Skinned(bo) => (world_p_mat4, bo),
                                                };
                                                let mut push_wr = |wr_slice: ModelSlices| {
                                                    wr_slice.for_each_non_empty(|slice, blend| {
                                                        self.portrait_draws.push(ModelDraw {
                                                            slice,
                                                            blend: if invuln_override_mat != 0 {
                                                                ModelBlendPass::Opaque
                                                            } else {
                                                                blend
                                                            },
                                                            model_mat: m4,
                                                            bound_center: [0.0; 3],
                                                            bound_radius: 0.0,
                                                            tint: wr_tint,
                                                            uber_glow: 0.0,
                                                            burn_level: 0.0,
                                                            amb_top: p_amb_top,
                                                            sun_vis: p_sun_vis,
                                                            amb_bot: p_amb_bot,
                                                            bone_offset: boff,
                                                            cubemap_id: 0,
                                                            override_mat_id: invuln_override_mat,
                                                            invuln_state,
                                                            has_item_paint,
                                                        });
                                                    });
                                                };
                                                if !wmesh.bodyparts.is_empty() {
                                                    for bp in &wmesh.bodyparts {
                                                        if bp.variants.is_empty() {
                                                            continue;
                                                        }
                                                        let vi = if let Some((ov_name, ov_sub)) = style_bg_ov {
                                                            if bp.name.eq_ignore_ascii_case(ov_name) {
                                                                (ov_sub as usize) % bp.variants.len()
                                                            } else {
                                                                ((wr.body as usize)
                                                                    / (bp.base as usize).max(1))
                                                                    % bp.variants.len()
                                                            }
                                                        } else {
                                                            ((wr.body as usize)
                                                                / (bp.base as usize).max(1))
                                                                % bp.variants.len()
                                                        };
                                                        if let Some(&sl) = bp.variants[vi].get(wr_skin) {
                                                            push_wr(sl);
                                                        }
                                                    }
                                                } else {
                                                    push_wr(wmesh.skins[wr_skin]);
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if !self.portrait_draws.is_empty() {
                                let aspect = cam.panel_aspect.clamp(0.2, 4.0);
                                let half_w = (cam.fov.to_radians() * 0.5).tan();
                                let fov_y_deg = (2.0 * (half_w / aspect).atan()).to_degrees();
                                let proj = Mat4::perspective_reverse_z_vk(fov_y_deg, aspect, 4.0);
                                let view = Mat4::look_from_source_angles([0.0, 0.0, 0.0], 0.0, 0.0);
                                portrait_vp_opt = Some(proj.mul(view));
                            }
                        }
                    }
                }
            }
        }
        let portrait_pass = portrait_vp_opt.map(|vp| PortraitPass {
            view_proj: vp,
            draws: self.portrait_draws.as_slice(),
        });
        if let Some(t) = t_port {
            portrait_ns += t.elapsed().as_nanos() as u64;
        }

        // Paint native VGUI2 TF2 HUD directly into Vulkan batch (clipped to 3D viewport!)
        let t_vgui = if prof_frame { Some(Instant::now()) } else { None };
        let vgui_has_batch = if render_scene {
            if let (Some(tl), Some(vgui)) = (self.timeline.as_ref(), self.vgui_hud.as_mut()) {
                let (vx, vy, vw_i, vh_i) = if let Some(vp) = viewport_px {
                    (
                        vp[0].round() as i32,
                        vp[1].round() as i32,
                        vp[2].round().max(1.0) as i32,
                        vp[3].round().max(1.0) as i32,
                    )
                } else {
                    (0, 0, fb_w.max(1) as i32, fb_h.max(1) as i32)
                };
                let rgb_ov = if self.gui.damage_text_rgb != [255, 0, 0] {
                    Some(self.gui.damage_text_rgb)
                } else {
                    None
                };
                let hud_input = HudRenderInput {
                    timeline: tl,
                    sampled: &self.sampled,
                    cur_tick: self.cur_tick,
                    view_proj,
                    cam_pos,
                    cam_pitch,
                    cam_yaw,
                    is_pov_camera: self.cam_mode == CameraMode::Pov,
                    show_hud: self.gui.show_tf2_hud,
                    show_killfeed: self.gui.show_killfeed,
                    show_damage_numbers: self.gui.show_damage_numbers,
                    batch_damage_numbers: self.gui.batch_damage_numbers,
                    damage_batch_window: self.gui.damage_batch_window,
                    damage_text_rgb_override: rgb_ov,
                    show_crosshair: self.gui.hud_show_crosshair,
                    match_hud_mode: self.gui.match_hud_mode,
                    use_3d_class_portrait: portrait_pass.is_some(),
                    bsp_tree: self.gui.map_stats.has_bsp.then_some(renderer.bsp_tree()),
                };
                let (_batch, uploads) =
                    vgui.paint_frame(vx, vy, vw_i, vh_i, fb_w, fb_h, &hud_input);
                if !self.gui.vgui_hud_active {
                    self.gui.has_active_damage_numbers = vgui.has_active_damage_numbers;
                } else {
                    self.gui.has_active_damage_numbers = false;
                }
                if !uploads.is_empty() {
                    if let Err(e) = renderer.update_vgui_textures(&uploads) {
                        eprintln!("vgui texture upload error: {e}");
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        let vgui_draw = if vgui_has_batch {
            self.vgui_hud.as_ref().map(|v| {
                // Re-borrow finished frame batch cleanly
                v.surface.last_batch()
            })
        } else {
            None
        };
        if let Some(t) = t_vgui {
            vgui_ns += t.elapsed().as_nanos() as u64;
        }

        let egui_draw = if !self.cached_egui_prims.is_empty() {
            Some(EguiDrawData {
                primitives: &self.cached_egui_prims,
                screen_size_points: screen_points,
                pixels_per_point: ppp,
                generation: self.egui_gen,
            })
        } else {
            None
        };

        let visuals = VisualFrameState {
            preset: self.gui.visual_preset,
            config: self.gui.active_visual_config(),
            compare_vanilla: self.gui.compare_vanilla_held,
            split_wipe_x: if self.gui.visual_preset == VisualPreset::Vanilla {
                0.0
            } else {
                self.gui.compare_split_x
            },
        };
        // Valve TF2's client (`source-sdk-2013/src/game/client/tf/`) allocates zero dynamic point
        // lights (`CL_AllocDlight`) for explosions, rockets, muzzle flashes, or flamethrowers.
        // Suppress fabricated combat dlights in Vanilla parity mode (and Vanilla compare) so
        // nearby rocket jumps don't wash walls/viewmodels orange, while keeping them in Upgraded/Custom!
        if visuals.preset == VisualPreset::Vanilla || visuals.compare_vanilla {
            self.dlights.clear();
        }
        let draw_t0 = Instant::now();
        if self.bench_frames.is_none() && self.fps_frames >= 2 {
            if let Some(shot_path) = self.screenshot.take() {
                match renderer.draw_and_capture(
                    view_proj,
                    cam_pos,
                    time_secs,
                    sky_basis,
                    sky3d_view,
                    vm_view_proj,
                    portrait_pass,
                    &self.glow_draws,
                    &self.submodel_draws,
                    &self.model_draws,
                    &self.viewmodel_draws,
                    &self.player_shadow_casters,
                    &self.bone_mats,
                    &self.fx_verts,
                    &self.vm_fx_verts,
                    &self.dlights,
                    self.gui.show_bloom,
                    &visuals,
                    pov_invuln_overlay,
                    &self.instances,
                    &self.hud_verts,
                    vgui_draw,
                    egui_draw.as_ref(),
                    viewport_px,
                    render_scene,
                ) {
                    Ok((sw, sh, rgba)) => {
                        if let Err(e) = write_ppm(&shot_path, sw, sh, &rgba) {
                            eprintln!("screenshot write error: {e}");
                        } else {
                            println!("Saved screenshot {sw}x{sh} -> {}", shot_path.display());
                        }
                    }
                    Err(e) => eprintln!("screenshot capture error: {e}"),
                }
                event_loop.exit();
                return;
            }
        }

        if let Err(e) = renderer.draw_frame(
            view_proj,
            cam_pos,
            time_secs,
            sky_basis,
            sky3d_view,
            vm_view_proj,
            portrait_pass,
            &self.glow_draws,
            &self.submodel_draws,
            &self.model_draws,
            &self.viewmodel_draws,
            &self.player_shadow_casters,
            &self.bone_mats,
            &self.fx_verts,
            &self.vm_fx_verts,
            &self.dlights,
            self.gui.show_bloom,
            &visuals,
            pov_invuln_overlay,
            &self.instances,
            &self.hud_verts,
            vgui_draw,
            egui_draw.as_ref(),
            viewport_px,
            render_scene,
        ) {
            eprintln!("render error: {e}");
            event_loop.exit();
            return;
        }
        self.gui.rt_supported = renderer.rt_supported();
        let (rt_tris, rt_inst) = renderer.rt_stats();
        self.gui.rt_dyn_tris = rt_tris;
        self.gui.rt_instances = rt_inst;
        let (pt_spp, pt_tgt) = renderer.pt_stats();
        if pt_spp != self.gui.pt_accum_spp || pt_tgt != self.gui.pt_target_spp {
            self.gui.pt_accum_spp = pt_spp;
            self.gui.pt_target_spp = pt_tgt;
            self.egui_dirty = true;
        }
        let draw_ns = draw_t0.elapsed().as_nanos() as u64;
        let draw_ms = draw_ns as f64 * 1e-6;
        let frame_end = Instant::now();

        // Benchmark exit mode
        if let Some(target_frames) = self.bench_frames {
            if self.bench_start.is_none() {
                self.bench_start = Some(frame_end);
                self.bench_last_end = Some(frame_end);
            } else {
                let total_frame_ms = self
                    .bench_last_end
                    .map_or(0.0, |prev| frame_end.duration_since(prev).as_secs_f64() * 1e3);
                self.bench_last_end = Some(frame_end);
                self.bench_count += 1;
                self.bench_frame_ms.push(draw_ms);
                self.bench_total_ms.push(total_frame_ms);
                if prof_frame {
                    self.bench_prof.sample_ns += sample_ns;
                    self.bench_prof.egui_ns += egui_ns;
                    self.bench_prof.players_light_ns += players_light_ns;
                    self.bench_prof.players_anim_ns += players_anim_ns;
                    self.bench_prof.ragdolls_ns += ragdolls_ns;
                    self.bench_prof.viewmodel_ns += viewmodel_ns;
                    self.bench_prof.projectiles_ns += projectiles_ns;
                    self.bench_prof.dyn_props_light_ns += dyn_props_light_ns;
                    self.bench_prof.dyn_props_other_ns += dyn_props_other_ns;
                    self.bench_prof.decals_ns += decals_ns;
                    self.bench_prof.combat_fx_ns += combat_fx_ns;
                    self.bench_prof.map_fx_ns += map_fx_ns;
                    self.bench_prof.portrait_ns += portrait_ns;
                    self.bench_prof.vgui_ns += vgui_ns;
                    self.bench_prof.draw_ns += draw_ns;
                    self.bench_prof.event_gap_ns += gap_ns;
                    self.bench_prof.players_lit += players_lit;
                    self.bench_prof.props_lit += props_lit;
                    self.bench_prof.model_draws += self.model_draws.len() as u64;
                    self.bench_prof.bone_mats += self.bone_mats.len() as u64;
                    self.bench_prof.fx_verts += self.fx_verts.len() as u64;
                    self.bench_prof.egui_prims += self.cached_egui_prims.len() as u64;
                }
                if self.bench_count >= target_frames {
                    let total_s = self.bench_start.unwrap().elapsed().as_secs_f64();
                    let fps = self.bench_count as f64 / total_s;
                    self.bench_frame_ms.sort_by(|a, b| a.total_cmp(b));
                    self.bench_total_ms.sort_by(|a, b| a.total_cmp(b));
                    let p50 = self.bench_frame_ms[self.bench_frame_ms.len() / 2];
                    let p99 = self.bench_frame_ms[(self.bench_frame_ms.len() * 99) / 100];
                    let tot_p50 = self.bench_total_ms[self.bench_total_ms.len() / 2];
                    let tot_p99 = self.bench_total_ms[(self.bench_total_ms.len() * 99) / 100];
                    self.gui.fps = fps;
                    self.gui.frame_ms = tot_p50;
                    println!(
                        "VULKAN BENCH [{} | {fb_w}x{fb_h} | gui={} | vsync={}]: {} frames in {:.2} ms -> {:.1} FPS (frame p50={tot_p50:.3} ms, p99={tot_p99:.3} ms | draw p50={p50:.3} ms, p99={p99:.3} ms)",
                        renderer.gpu_name(),
                        self.gui.visible,
                        renderer.vsync(),
                        self.bench_count,
                        total_s * 1e3,
                        fps
                    );
                    if demforge::prof::enabled() {
                        let n = self.bench_count.max(1) as f64;
                        let bp = &self.bench_prof;
                        eprintln!(
                            "[FRAME PROF avg us/frame] sample={:.1} egui={:.1} p_light={:.1}({:.1}/f) p_anim={:.1} rg={:.1} vm={:.1} proj={:.1} dp_light={:.1}({:.1}/f) dp_other={:.1} dec={:.1} fx={:.1} mfx={:.1} port={:.1} vgui={:.1} draw={:.1} gap={:.1} | draws={:.0} bones={:.0} fx_v={:.0} egui_p={:.0}",
                            bp.sample_ns as f64 / n / 1e3,
                            bp.egui_ns as f64 / n / 1e3,
                            bp.players_light_ns as f64 / n / 1e3,
                            bp.players_lit as f64 / n,
                            bp.players_anim_ns as f64 / n / 1e3,
                            bp.ragdolls_ns as f64 / n / 1e3,
                            bp.viewmodel_ns as f64 / n / 1e3,
                            bp.projectiles_ns as f64 / n / 1e3,
                            bp.dyn_props_light_ns as f64 / n / 1e3,
                            bp.props_lit as f64 / n,
                            bp.dyn_props_other_ns as f64 / n / 1e3,
                            bp.decals_ns as f64 / n / 1e3,
                            bp.combat_fx_ns as f64 / n / 1e3,
                            bp.map_fx_ns as f64 / n / 1e3,
                            bp.portrait_ns as f64 / n / 1e3,
                            bp.vgui_ns as f64 / n / 1e3,
                            bp.draw_ns as f64 / n / 1e3,
                            bp.event_gap_ns as f64 / n / 1e3,
                            bp.model_draws as f64 / n,
                            bp.bone_mats as f64 / n,
                            bp.fx_verts as f64 / n,
                            bp.egui_prims as f64 / n,
                        );
                    }
                    if let Some(shot_path) = self.screenshot.take() {
                        let visuals_shot = VisualFrameState {
                            preset: self.gui.visual_preset,
                            config: self.gui.active_visual_config(),
                            compare_vanilla: self.gui.compare_vanilla_held,
                            split_wipe_x: if self.gui.visual_preset == VisualPreset::Vanilla {
                                0.0
                            } else {
                                self.gui.compare_split_x
                            },
                        };
                        if let Ok((sw, sh, rgba)) = renderer.draw_and_capture(
                            view_proj,
                            cam_pos,
                            time_secs,
                            sky_basis,
                            sky3d_view,
                            vm_view_proj,
                            portrait_pass,
                            &self.glow_draws,
                            &self.submodel_draws,
                            &self.model_draws,
                            &self.viewmodel_draws,
                            &self.player_shadow_casters,
                            &self.bone_mats,
                            &self.fx_verts,
                            &self.vm_fx_verts,
                            &self.dlights,
                            self.gui.show_bloom,
                            &visuals_shot,
                            pov_invuln_overlay,
                            &self.instances,
                            &self.hud_verts,
                            vgui_draw,
                            egui_draw.as_ref(),
                            viewport_px,
                            render_scene,
                        ) {
                            let _ = write_ppm(&shot_path, sw, sh, &rgba);
                            println!("Saved screenshot {sw}x{sh} -> {}", shot_path.display());
                        }
                    }
                    event_loop.exit();
                    return;
                }
            }
        }

        // Update FPS telemetry smoothly
        self.fps_frames += 1;
        let fps_dt = now.duration_since(self.fps_window_start).as_secs_f64();
        let refresh_window = if self.gui.fps == 0.0 { 0.05 } else { 0.25 };
        if fps_dt >= refresh_window {
            self.gui.fps = self.fps_frames as f64 / fps_dt;
            self.gui.frame_ms = (fps_dt / self.fps_frames as f64) * 1e3;
            self.egui_dirty = true;
            if let Some(win) = &self.window {
                let title = if let Some(tl) = &self.timeline {
                    format!(
                        "DemForge Studio — {} | {:.0} FPS ({:.2} ms)",
                        tl.header.map_name, self.gui.fps, self.gui.frame_ms
                    )
                } else {
                    format!(
                        "DemForge Studio | {:.0} FPS ({:.2} ms)",
                        self.gui.fps, self.gui.frame_ms
                    )
                };
                win.set_title(&title);
            }
            self.fps_window_start = now;
            self.fps_frames = 0;
        }
    }
}

impl ApplicationHandler for ViewerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let title = if let Some(tl) = &self.timeline {
            format!("DemForge Studio — {}", tl.header.map_name)
        } else {
            String::from("DemForge Studio")
        };
        let win_w = self.win_width.unwrap_or(1600).max(320) as f64;
        let win_h = self
            .win_height
            .map(|h| h.max(240) as f64)
            .unwrap_or(if self.gui.visible { 920.0 } else { 900.0 });
        let attrs = WindowAttributes::default()
            .with_title(title)
            .with_decorations(self.screenshot.is_none())
            .with_inner_size(LogicalSize::new(win_w, win_h));
        let t_win = Instant::now();
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("create Wayland/X11 window"),
        );
        demforge::prof::mark("resumed.create_window", t_win);
        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let t_vk = Instant::now();
        let mut renderer = VkRenderer::new(&window, &BspWorld::empty(), None, self.vsync)
            .expect("init Vulkan 1.3 renderer");
        self.gui.rt_supported = renderer.rt_supported();
        demforge::prof::mark("resumed.VkRenderer::new", t_vk);

        // Full CPU <-> GPU streaming startup preload:
        // - If `sync_preload` (--bench-frames / --screenshot): drain synchronously before Frame 1
        // - If interactive `demforge-view demo.dem`: hand `startup_stream_rx` straight into
        //   `self.active_stream` with `stream_to_gpu: true` so the window opens immediately while
        //   world & model textures stream onto Vulkan at full speed from t=0!
        if !self.sync_preload {
            if let (Some(rx), Some(demo_path)) =
                (self.startup_stream_rx.take(), self.startup_demo_path.clone())
            {
                let demo_fp = demforge::cache::file_fingerprint(&demo_path);
                let peeked_map = peek_header_file(&demo_path).ok().map(|h| h.map_name);
                let resolved_bsp = peeked_map.as_deref().and_then(|m| {
                    self.map_override
                        .clone()
                        .or_else(|| {
                            self.gui
                                .tf_dir
                                .as_deref()
                                .and_then(|tf| locate_map_bsp(tf, m))
                        })
                        .filter(|p| p.exists())
                });
                let demo_cache_fp = compute_demo_model_cache_fp(
                    &demo_path,
                    resolved_bsp.as_deref(),
                    self.gui.tf_dir.as_deref(),
                );
                let fname = demo_path
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| demo_path.to_string_lossy().into_owned());
                self.gui.loading_message = Some(format!("Loading {fname}..."));
                self.active_stream = Some(ActiveStreamLoad {
                    path: demo_path,
                    demo_fp,
                    demo_cache_fp,
                    pov_only: self.gui.pov_highlights_only,
                    jump_to_tick: self.start_tick_override.take(),
                    stream_to_gpu: true,
                    rx,
                    pending_world: None,
                    pending_lm: None,
                    pending_models: None,
                    pending_timeline: None,
                    world_uploaded: false,
                    models_uploaded: false,
                    world_stats: WorldPrintStats::empty(),
                    has_bsp: false,
                    loaded_map_name: String::new(),
                    loaded_pak: None,
                    started_at: self.startup_t0,
                });
            }
        }

        if let Some(rx) = self.startup_stream_rx.take() {
            let _upload_guard = demforge::sched::restrict_worker_live();

            // Finalize HUD assets + browser scan right now (~t=15 ms) instead of blocking at the end!
            if let Some(srx) = self.browser_scan_rx.take() {
                if let Ok(scan) = srx.recv() {
                    self.gui.browser_dir = scan.dir;
                    self.gui.browser_dir_input = self.gui.browser_dir.to_string_lossy().into_owned();
                    self.gui.subdirs = scan.subdirs;
                    self.gui.demo_entries = scan.demos;
                }
            }
            if let Some(hrx) = self.hud_rx.take() {
                if let Ok(pre) = hrx.recv() {
                    let t_h = Instant::now();
                    self.gui.hud_assets = Tf2HudAssets::from_preloaded(&self.egui_ctx, pre);
                    demforge::prof::mark("app.hud_assets_finalize", t_h);
                }
            }
            if let Some(vrx) = self.vgui_rx.take() {
                if let Ok(loaded) = vrx.recv() {
                    let mut vgui = loaded.hud;
                    let pre_uploads = vgui.take_pending_uploads();
                    if !pre_uploads.is_empty() {
                        if let Err(e) = renderer.update_vgui_textures(&pre_uploads) {
                            eprintln!("vgui preload texture upload error: {e}");
                        }
                    }
                    self.vgui_hud = Some(vgui);
                    self.gui.vgui_hud_active = true;
                }
            }
            // Pre-allocate & join async pre-fault of the persistent 2x64 MiB StagingRing BEFORE
            // `upload_fx_textures` / world/model texture chunks so every async DMA copy hits warm PTEs!
            let _ = renderer.warm_staging_ring();
            if let Some(prx) = self.particle_rx.take() {
                if let Ok(bank) = prx.recv() {
                    if let Err(e) = renderer.upload_fx_textures(&bank.textures, bank.legacy_fx_tex_ids) {
                        eprintln!("FX particle texture upload error: {e}");
                    }
                    self.particle_bank = bank;
                    self.particle_mgr.clear();
                    self.vm_particle_mgr.clear();
                }
            }

            let mut world_stats = WorldPrintStats::empty();
            let mut has_bsp = false;
            let mut loaded_map_name = String::new();
            let mut loaded_pak: Option<Arc<ZipPak>> = None;
            let mut timeline_opt: Option<Result<Arc<DemoTimeline>, String>> = None;
            let mut done = false;

            while !done {
                let first = match rx.recv() {
                    Ok(m) => m,
                    Err(_) => break,
                };
                let mut pending_world_tex: Vec<Arc<DecodedVtf>> = Vec::new();
                let mut pending_world: Option<(
                    String,
                    Result<Arc<BspWorld>, String>,
                    Option<Arc<ZipPak>>,
                )> = None;
                let mut pending_lm: Option<ReadyLightmap> = None;
                let mut pending_base_model_tex: Vec<Arc<DecodedVtf>> = Vec::new();
                let mut pending_dyn_model_tex: Vec<Arc<DecodedVtf>> = Vec::new();
                let mut pending_models: Option<(Arc<ClassModelPack>, usize)> = None;

                let mut ingest = |m: StreamLoadMsg| match m {
                    StreamLoadMsg::WorldTextures(chunk) => {
                        pending_world_tex.extend(chunk);
                    }
                    StreamLoadMsg::WorldBase {
                        map_name,
                        world,
                        pak,
                    } => {
                        pending_world = Some((map_name, world, pak));
                    }
                    StreamLoadMsg::Lightmap(lm) => {
                        pending_lm = Some(lm);
                    }
                    StreamLoadMsg::ModelTextures { chunk, is_base } => {
                        if is_base {
                            pending_base_model_tex.extend(chunk);
                        } else {
                            pending_dyn_model_tex.extend(chunk);
                        }
                    }
                    StreamLoadMsg::Models {
                        pack,
                        streamed_tex_count,
                    } => {
                        pending_models = Some((pack, streamed_tex_count));
                    }
                    StreamLoadMsg::Timeline(tl) => {
                        timeline_opt = Some(tl);
                    }
                    StreamLoadMsg::Done { .. } => {
                        done = true;
                    }
                };
                ingest(first);
                while let Ok(more) = rx.try_recv() {
                    ingest(more);
                }

                // Refresh live worker affinity before each upload batch so freed critical cores help
                demforge::sched::refresh_worker_live();

                // 1a. Append any newly decoded world texture chunks immediately (strict prefix order!)
                if !pending_world_tex.is_empty() {
                    renderer
                        .append_world_textures(&pending_world_tex)
                        .expect("append startup world textures");
                }

                // 1b. Append base & dynamic model texture chunks (pinning base prefix in VRAM!)
                if !pending_base_model_tex.is_empty() {
                    renderer
                        .append_char_base_textures(&pending_base_model_tex)
                        .expect("append startup base model textures");
                }
                if !pending_dyn_model_tex.is_empty() {
                    renderer
                        .append_char_textures(&pending_dyn_model_tex)
                        .expect("append startup model textures");
                }

                // 2. Upload WorldBase (combining with unstreamed Models if both arrived together!)
                if let Some((map_name, world_res, pak)) = pending_world.take() {
                    match world_res {
                        Ok(w) => {
                            world_stats = WorldPrintStats::from_world(&w);
                            has_bsp = true;
                            loaded_map_name = map_name;
                            loaded_pak = pak;
                            if matches!(pending_models, Some((_, 0))) {
                                let (pack, _) = pending_models.take().unwrap();
                                if pack.has_models() {
                                    renderer
                                        .replace_world_and_models(&w, &pack)
                                        .expect("upload startup world + models");
                                    self.model_pack = pack;
                                } else {
                                    renderer
                                        .replace_world(&w)
                                        .expect("upload startup world");
                                }
                            } else {
                                renderer
                                    .replace_world(&w)
                                    .expect("upload startup world");
                            }
                        }
                        Err(e) => {
                            eprintln!(
                                "Warning: BSP load failed ({e}), continuing without map geometry"
                            );
                            has_bsp = false;
                        }
                    }
                }

                // 3. Finalize Models (uploads ONLY unstreamed tail textures + Direct ReBAR buffers!)
                if let Some((pack, streamed_tex_count)) = pending_models.take() {
                    if pack.has_models() {
                        renderer
                            .finalize_class_models(&pack, streamed_tex_count)
                            .expect("finalize startup models");
                        self.model_pack = pack;
                    }
                }

                // 4. Swap dedicated HDR lightmap if it arrived after WorldBase (~1-2.5 ms!)
                if let Some(lm) = pending_lm.take() {
                    renderer
                        .update_lightmap(lm.width, lm.height, &lm.pixels)
                        .expect("update startup lightmap");
                }
            }
            drop(_upload_guard);

            let tl = timeline_opt
                .unwrap_or_else(|| Err("Demo loader exited unexpectedly".into()))
                .expect("failed to load demo");
            let total_ms = self.startup_t0.elapsed().as_secs_f64() * 1e3;

            println!(
                "Loaded demo '{}' ({} ticks, {} highlights) in {:.1} ms",
                tl.header.map_name,
                tl.ticks.len(),
                tl.highlights.len(),
                total_ms
            );
            println!(
                "Loaded BSP ({} brushes + {} disps + {} static props + {} overlays, {} PVS stage(s), sky3d={} -> {} tris, {} tex, {} cubemaps, lut={}, {} dyn models, {} hats/wearables, {} vm_arms, {} explosions, {} tracers, {} blood, {} ragdolls, skybox={})",
                world_stats.brush_faces,
                world_stats.disp_faces,
                world_stats.static_props,
                world_stats.overlay_count,
                world_stats.stages_len,
                world_stats.has_sky_camera,
                world_stats.triangles,
                world_stats.textures,
                world_stats.cubemaps,
                world_stats.has_lut,
                self.model_pack.loaded_dynamic_models,
                self.model_pack.loaded_wearables,
                self.model_pack.precache_vm_arms.len(),
                tl.explosions.len(),
                tl.tracers.len(),
                tl.blood_events.len(),
                tl.ragdolls.len(),
                world_stats.has_skybox
            );

            let st = self
                .start_tick_override
                .take()
                .or_else(|| {
                    tl.highlights
                        .first()
                        .map(|h| (h.start_tick - 132).max(tl.min_tick()) as f64)
                })
                .unwrap_or_else(|| tl.min_tick() as f64)
                .clamp(tl.min_tick() as f64, tl.max_tick() as f64);
            let mut samp = SampledFrame::default();
            tl.sample_into_with_interp(st, self.cl_interp_secs, &mut samp);
            let pos = if samp.pov_origin != [0.0; 3] {
                samp.pov_origin
            } else {
                [
                    (world_stats.bounds_min[0] + world_stats.bounds_max[0]) * 0.5,
                    (world_stats.bounds_min[1] + world_stats.bounds_max[1]) * 0.5,
                    (world_stats.bounds_min[2] + world_stats.bounds_max[2]) * 0.5 + 256.0,
                ]
            };
            self.cam_mode = if tl.is_stv {
                CameraMode::Free
            } else {
                CameraMode::Pov
            };
            self.cur_tick = st;
            self.sampled = samp;
            self.free_pos = pos;
            self.loaded_map_name = if has_bsp { loaded_map_name } else { String::new() };
            self.loaded_map_pak = loaded_pak;
            self.audio.set_map_pak(self.loaded_map_pak.clone());
            if let Some(vgui) = self.vgui_hud.as_mut() {
                vgui.set_bsp_pak(self.loaded_map_pak.clone());
            }
            self.gui.map_stats = LoadedMapStats {
                map_name: tl.header.map_name.clone(),
                has_bsp,
                triangles: world_stats.triangles,
                textures: world_stats.textures,
                static_props: world_stats.static_props,
                missing_textures: world_stats.missing_textures,
            };
            if has_bsp && !self.loaded_map_name.is_empty() {
                renderer.set_active_map_name(self.loaded_map_name.clone());
                self.map_meta_cache.insert(
                    self.loaded_map_name.clone(),
                    (self.loaded_map_pak.clone(), self.gui.map_stats.clone()),
                );
            }
            if let Some(p) = self.startup_demo_path.clone() {
                let sfp = demforge::cache::file_fingerprint(&p);
                self.current_demo_fp = sfp;
                if let Some(fp) = sfp {
                    self.push_timeline_lru(
                        p.clone(),
                        fp,
                        self.gui.pov_highlights_only,
                        Arc::clone(&tl),
                    );
                }
                if self.model_pack.has_models() {
                    let resolved_bsp = self
                        .map_override
                        .clone()
                        .or_else(|| {
                            self.gui
                                .tf_dir
                                .as_deref()
                                .and_then(|tf| locate_map_bsp(tf, &tl.header.map_name))
                        })
                        .filter(|bp| bp.exists());
                    if let Some(mfp) = compute_demo_model_cache_fp(
                        &p,
                        resolved_bsp.as_deref(),
                        self.gui.tf_dir.as_deref(),
                    ) {
                        renderer.set_active_demo_cache_fp(mfp, &self.model_pack);
                        self.push_models_lru(p, mfp, Arc::clone(&self.model_pack));
                    }
                }
            }
            self.gui.left_tab = LeftTab::Highlights;
            self.gui.current_demo_path = self.startup_demo_path.clone();
            if let Some(ref p) = self.startup_demo_path {
                if let Some(entry) = self.gui.demo_entries.iter_mut().find(|e| &e.path == p) {
                    entry.scanned_highlights = Some(tl.highlights.len());
                    entry.scanned_kills = Some(tl.kills.len() as u32);
                }
            }
            window.set_title(&format!("DemForge Studio — {}", tl.header.map_name));
            self.timeline = Some(tl);
            if self.screenshot.is_some() && self.bench_frames.is_none() {
                self.playing = false;
            }
        }

        self.egui_state = Some(egui_state);
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.sync_visual_assets(false);
        self.rebuild_bsp_seed_tables();
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if !matches!(event, WindowEvent::RedrawRequested) {
            self.egui_dirty = true;
        }
        // Track cursor position in egui points for viewport-scoped mouse look
        if let WindowEvent::CursorMoved { position, .. } = &event {
            let scale = self
                .window
                .as_ref()
                .map(|w| w.scale_factor() as f32)
                .unwrap_or(1.0);
            self.cursor_pos_points = Some(egui::Pos2::new(
                position.x as f32 / scale,
                position.y as f32 / scale,
            ));
        }

        // Native Drag & Drop support for `.dem` files or folders!
        if let WindowEvent::DroppedFile(path) = &event {
            if path.is_dir() {
                self.navigate_browser(path.clone());
                self.gui.left_tab = LeftTab::MediaPool;
            } else if path.extension().and_then(|s| s.to_str()) == Some("dem") {
                if let Some(parent) = path.parent() {
                    self.navigate_browser(parent.to_path_buf());
                }
                self.request_load_demo(path.clone(), None);
            } else {
                self.gui.set_toast("Drop a TF2 .dem file or folder");
            }
            return;
        }

        if !self.mouse_look_locked && self.gui.visible {
            if let (Some(win), Some(es)) = (self.window.as_ref(), self.egui_state.as_mut()) {
                let resp = es.on_window_event(win, &event);
                if resp.consumed {
                    if let WindowEvent::CloseRequested = event {
                        event_loop.exit();
                    }
                    return;
                }
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(r) = self.renderer.as_mut() {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right,
                ..
            } => {
                let pressed = state == ElementState::Pressed;
                let in_monitor = !self.gui.visible
                    || self
                        .cursor_pos_points
                        .zip(self.last_viewport_rect)
                        .map(|(p, r)| r.contains(p))
                        .unwrap_or(false);
                if pressed && self.timeline.is_some() && in_monitor {
                    self.mouse_look_rmb = true;
                    if self.cam_mode != CameraMode::Free {
                        if self.sampled.pov_origin != [0.0; 3] {
                            self.free_pos = self.sampled.pov_origin;
                            self.free_pitch = self.sampled.pov_angles[0];
                            self.free_yaw = self.sampled.pov_angles[1];
                        }
                        self.cam_mode = CameraMode::Free;
                    }
                } else if !pressed {
                    self.mouse_look_rmb = false;
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                if event.state == ElementState::Pressed {
                    self.keys.insert(code);
                    if self.egui_ctx.egui_wants_keyboard_input() {
                        return;
                    }
                    let ctrl = self.keys.contains(&KeyCode::ControlLeft)
                        || self.keys.contains(&KeyCode::ControlRight);
                    if !event.repeat {
                        if ctrl && code == KeyCode::KeyQ {
                            event_loop.exit();
                            return;
                        }
                        match code {
                            KeyCode::Escape => {
                                if self.mouse_look_locked {
                                    self.set_cursor_grab(false);
                                } else if !self.gui.visible {
                                    self.gui.visible = true;
                                }
                            }
                            KeyCode::KeyH | KeyCode::F1 => {
                                self.gui.visible = !self.gui.visible;
                            }
                            KeyCode::F2 => {
                                self.gui.show_left = !self.gui.show_left;
                            }
                            KeyCode::F3 => {
                                self.gui.show_right = !self.gui.show_right;
                            }
                            KeyCode::F4 => {
                                self.gui.show_timeline = !self.gui.show_timeline;
                            }
                            KeyCode::F5 => {
                                self.gui.visual_preset = match self.gui.visual_preset {
                                    VisualPreset::Vanilla => VisualPreset::Upgraded,
                                    VisualPreset::Upgraded => VisualPreset::Custom,
                                    VisualPreset::Custom => VisualPreset::Vanilla,
                                };
                                self.sync_visual_assets(false);
                                self.gui.set_toast(format!(
                                    "Visual preset: {}",
                                    self.gui.visual_preset.label()
                                ));
                            }
                            KeyCode::F6 => {
                                self.reload_custom_post_shader(true);
                            }
                            KeyCode::Backslash => {
                                self.gui.compare_vanilla_held = true;
                            }
                            KeyCode::Digit1 => {
                                self.set_cursor_grab(false);
                                self.cam_mode = CameraMode::Pov;
                            }
                            KeyCode::Digit2 => {
                                if self.cam_mode != CameraMode::Free
                                    && self.sampled.pov_origin != [0.0; 3]
                                {
                                    self.free_pos = self.sampled.pov_origin;
                                    self.free_pitch = self.sampled.pov_angles[0];
                                    self.free_yaw = self.sampled.pov_angles[1];
                                }
                                self.cam_mode = CameraMode::Free;
                            }
                            KeyCode::Digit3 => {
                                self.set_cursor_grab(false);
                                self.cam_mode = CameraMode::Follow;
                            }
                            KeyCode::Tab if self.timeline.is_some() => {
                                if self.cam_mode != CameraMode::Free {
                                    if self.sampled.pov_origin != [0.0; 3] {
                                        self.free_pos = self.sampled.pov_origin;
                                        self.free_pitch = self.sampled.pov_angles[0];
                                        self.free_yaw = self.sampled.pov_angles[1];
                                    }
                                    self.cam_mode = CameraMode::Free;
                                }
                                self.set_cursor_grab(!self.mouse_look_locked);
                            }
                            KeyCode::Space if self.cam_mode != CameraMode::Free => {
                                self.toggle_play_or_sequence();
                            }
                            KeyCode::KeyK => self.toggle_play_or_sequence(),
                            KeyCode::KeyJ | KeyCode::Minus => {
                                self.speed_idx = self.speed_idx.saturating_sub(1);
                            }
                            KeyCode::KeyL | KeyCode::Equal => {
                                self.speed_idx = (self.speed_idx + 1).min(SPEEDS.len() - 1);
                            }
                            KeyCode::KeyI if self.timeline.is_some() => {
                                self.gui.mark_in = Some(self.cur_tick as i32);
                                self.gui.set_toast(format!(
                                    "Mark In set at tick {}",
                                    self.cur_tick as i32
                                ));
                            }
                            KeyCode::KeyO if self.timeline.is_some() => {
                                self.gui.mark_out = Some(self.cur_tick as i32);
                                self.gui.set_toast(format!(
                                    "Mark Out set at tick {}",
                                    self.cur_tick as i32
                                ));
                            }
                            KeyCode::KeyN => self.jump_highlight(1),
                            KeyCode::KeyP => self.jump_highlight(-1),
                            KeyCode::BracketRight | KeyCode::BracketLeft => {
                                let alive: Vec<u8> = self
                                    .sampled
                                    .players
                                    .iter()
                                    .filter(|p| p.is_alive())
                                    .map(|p| p.entity_id)
                                    .collect();
                                if !alive.is_empty() {
                                    let pos = alive
                                        .iter()
                                        .position(|&e| e == self.follow_entity)
                                        .unwrap_or(0);
                                    let next = if code == KeyCode::BracketRight {
                                        (pos + 1) % alive.len()
                                    } else {
                                        (pos + alive.len() - 1) % alive.len()
                                    };
                                    self.follow_entity = alive[next];
                                    self.cam_mode = CameraMode::Follow;
                                }
                            }
                            KeyCode::KeyV => {
                                self.vsync = !self.vsync;
                                if let Some(r) = self.renderer.as_mut() {
                                    r.set_vsync(self.vsync);
                                }
                            }
                            KeyCode::KeyM => {
                                self.gui.audio.muted = !self.gui.audio.muted;
                                self.gui.set_toast(if self.gui.audio.muted {
                                    "Audio muted"
                                } else {
                                    "Audio unmuted"
                                });
                            }
                            _ => {}
                        }
                    }

                    if let Some(tl) = &self.timeline {
                        let shift = self.keys.contains(&KeyCode::ShiftLeft)
                            || self.keys.contains(&KeyCode::ShiftRight);
                        let step = if shift {
                            1.0
                        } else {
                            1.0 / tl.tick_interval.max(0.001) as f64
                        };
                        match code {
                            KeyCode::ArrowRight => {
                                self.cur_tick = (self.cur_tick + step)
                                    .clamp(tl.min_tick() as f64, tl.max_tick() as f64);
                            }
                            KeyCode::ArrowLeft => {
                                self.cur_tick = (self.cur_tick - step)
                                    .clamp(tl.min_tick() as f64, tl.max_tick() as f64);
                            }
                            _ => {}
                        }
                    }
                } else {
                    self.keys.remove(&code);
                    if code == KeyCode::Backslash {
                        self.gui.compare_vanilla_held = false;
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.update_and_render(event_loop);
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.cam_mode == CameraMode::Free && (self.mouse_look_rmb || self.mouse_look_locked)
            {
                let sens = 0.14f32;
                self.free_yaw = (self.free_yaw - dx as f32 * sens).rem_euclid(360.0);
                self.free_pitch = (self.free_pitch + dy as f32 * sens).clamp(-89.0, 89.0);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(win) = &self.window {
            win.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.renderer = None;
        self.egui_state = None;
        self.window = None;
        demforge::cache::flush_bg_saves();
    }
}

#[inline]
fn transform_3x4(origin: [f32; 3], angles_deg: [f32; 3], scale: f32) -> [[f32; 4]; 3] {
    let r = angle_matrix(angles_deg);
    [
        [r[0][0] * scale, r[0][1] * scale, r[0][2] * scale, origin[0]],
        [r[1][0] * scale, r[1][1] * scale, r[1][2] * scale, origin[1]],
        [r[2][0] * scale, r[2][1] * scale, r[2][2] * scale, origin[2]],
    ]
}

fn write_ppm(path: &Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "P6\n{w} {h}\n255")?;
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[0..3]);
    }
    f.write_all(&rgb)
}

fn main() {
    let _ = demforge::prof::origin();
    let t_startup = Instant::now();
    let opts = parse_cli();

    // Only block synchronously before presenting Frame 1 if running automated
    // --screenshot or --bench-frames on an explicit demo file.
    // Normal launches (both interactive `demforge-view demo.dem` AND empty Media Pool)
    // open the GUI immediately — AND interactive `demforge-view demo.dem` ALSO launches
    // `spawn_streaming_demo_load` at t = 0.0 ms so it overlaps with EventLoop + Vulkan init!
    let sync_preload =
        opts.demo_path.is_some() && (opts.screenshot.is_some() || opts.bench_frames.is_some());

    // Launch ALL background work at t = 0.0 ms BEFORE EventLoop + Window + Vulkan initialization!
    let startup_stream_rx = opts.demo_path.clone().map(|demo_path| {
        spawn_streaming_demo_load(
            demo_path,
            opts.pov_highlights_only,
            opts.tf_dir.clone(),
            opts.map_override.clone(),
            String::new(),
            None,
            Vec::new(),
            0,
            true,
        )
    });

    let vgui_rx = match (opts.tf_dir.clone(), opts.hud_profile.clone()) {
        (Some(tf), Some(prof)) => Some(spawn_vgui_preload(tf, prof, opts.hud_minmode, None)),
        _ => None,
    };
    // Skip redundant legacy egui HUD asset preload (7 VTFs + 3 TTFs) when VGUI2 HUD is active!
    let hud_rx = if vgui_rx.is_some() {
        None
    } else {
        opts.tf_dir.clone().map(spawn_hud_preload)
    };
    let particle_rx = opts.tf_dir.clone().map(spawn_particle_preload);
    let browser_dir = opts
        .browse_dir
        .clone()
        .or_else(|| {
            opts.demo_path
                .as_ref()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        })
        .unwrap_or_else(|| default_demo_dir(opts.tf_dir.as_deref()));
    let browser_scan_rx = Some(spawn_browser_scan(browser_dir.clone(), opts.tf_dir.clone()));

    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = ViewerApp::new(
        t_startup,
        sync_preload,
        startup_stream_rx,
        hud_rx,
        vgui_rx,
        particle_rx,
        browser_dir,
        browser_scan_rx,
        &opts,
    );
    event_loop.run_app(&mut app).expect("run event loop");
    demforge::cache::flush_bg_saves();
}

/// Exact Valve `FormatViewModelAttachment(..., bInverse=false)` (`c_baseviewmodel.cpp:49-93`):
/// maps a viewmodel-FOV attachment point into world-FOV 3D coordinates projecting to the exact
/// same screen pixel so world-space weapon effects (`medicgun_beam_*`, `medicgun_invulnstatus_*`)
/// emerge pixel-locked from the first-person POV barrel tip!
#[inline]
fn format_viewmodel_attachment_to_world(
    pos: [f32; 3],
    cam_pos: [f32; 3],
    cam_fwd: [f32; 3],
    cam_right: [f32; 3],
    cam_up: [f32; 3],
    world_fov_deg: f32,
    vm_fov_deg: f32,
) -> [f32; 3] {
    let world_x = (world_fov_deg * std::f32::consts::PI / 360.0).tan();
    let view_x = (vm_fov_deg * std::f32::consts::PI / 360.0).tan();
    let factor = if view_x.abs() > 1e-5 {
        world_x / view_x
    } else {
        0.0
    };
    let tmp = [
        pos[0] - cam_pos[0],
        pos[1] - cam_pos[1],
        pos[2] - cam_pos[2],
    ];
    let vx = (cam_right[0] * tmp[0] + cam_right[1] * tmp[1] + cam_right[2] * tmp[2]) * factor;
    let vy = (cam_up[0] * tmp[0] + cam_up[1] * tmp[1] + cam_up[2] * tmp[2]) * factor;
    let vz = cam_fwd[0] * tmp[0] + cam_fwd[1] * tmp[1] + cam_fwd[2] * tmp[2];
    [
        cam_pos[0] + cam_right[0] * vx + cam_up[0] * vy + cam_fwd[0] * vz,
        cam_pos[1] + cam_right[1] * vx + cam_up[1] * vy + cam_fwd[1] * vz,
        cam_pos[2] + cam_right[2] * vx + cam_up[2] * vy + cam_fwd[2] * vz,
    ]
}

#[allow(clippy::too_many_arguments)]
fn emit_combat_fx(
    tl: &DemoTimeline,
    sampled: &SampledFrame,
    cur_tick: f64,
    time_secs: f32,
    cam_mode: CameraMode,
    follow_entity: u8,
    cam_pos: [f32; 3],
    cam_fwd: [f32; 3],
    cam_right: [f32; 3],
    cam_up: [f32; 3],
    cam_pitch: f32,
    cam_yaw: f32,
    world_fov_deg: f32,
    vm_fov_deg: f32,
    aspect: f32,
    bsp_tree: &BspTree,
    player_muzzle_cp0: &[Option<ControlPoint0>; 128],
    player_burn_hitboxes: &[ModelHitboxSet],
    player_burn_mask: u128,
    player_burn_yaws: &[f32; 128],
    pbank: &ParticleBank,
    pmgr: &mut ParticleWorldManager,
    trail_pts: &mut Vec<[f32; 3]>,
    out: &mut Vec<FxVertex>,
    vm_out: &mut Vec<FxVertex>,
    dlights: &mut Vec<DynamicLight>,
) {
    let tick_dt = tl.tick_interval.max(0.001) as f64;
    let cur_time_f64 = cur_tick * tick_dt;
    let has_pcf = !pbank.systems.is_empty();
    let (sim_dt, _is_seek) = if has_pcf {
        pmgr.begin_frame(cur_time_f64)
    } else {
        (0.0, false)
    };
    let bsp_opt = Some(bsp_tree);

    // 1. Authentic Valve TF2 Medigun Healing Beams (`particles/medicgun_beam.pcf` +
    //    `particles/medicgun_attrib.pcf`, exact `CWeaponMedigun::UpdateEffects` & `ManageChargeEffect`)!
    //    - CP0 attached to exact StudioMDL `"muzzle"` on `c_medigun` / `c_proto_medigun` / `c_medigun_defense`
    //      (projected via `FormatViewModelAttachment` for first-person POV Medic!)
    //    - CP1 attached to patient `origin + (0, 0, 50)` (`PATTACH_ABSORIGIN_FOLLOW`)
    //    - Active `m_bChargeRelease` switches to `medicgun_beam_*_invun` (pulsing `invunglow` + ground `invulnbright`)
    //    - Kritzkrieg / Quick-Fix / Vaccinator add `medicgun_beam_attrib_overheal_*` (`glowdrip` trails)
    //    - Ready/popping unholstered Medigun adds `medicgun_invulnstatus_fullcharge_*` muzzle sparks
    for beam in &sampled.medibeams {
        let Some(healer) = sampled.players.iter().find(|p| p.entity_id == beam.healer_entity) else {
            continue;
        };
        if !healer.is_alive() || (healer.is_stealthed() && !healer.is_pov()) {
            continue;
        }
        let is_pov_vm = cam_mode == CameraMode::Pov && healer.is_pov();
        let heid = beam.healer_entity as usize;
        let cp0 = if let Some(mut m) = player_muzzle_cp0.get(heid).and_then(|c| *c) {
            if is_pov_vm {
                let wpos = format_viewmodel_attachment_to_world(
                    m.pos,
                    cam_pos,
                    cam_fwd,
                    cam_right,
                    cam_up,
                    world_fov_deg,
                    vm_fov_deg,
                );
                m.pos = wpos;
                m.prev_pos = wpos;
            }
            m
        } else if is_pov_vm {
            let p0 = [
                cam_pos[0] + cam_fwd[0] * 28.0 + cam_right[0] * 8.0 - cam_up[0] * 8.0,
                cam_pos[1] + cam_fwd[1] * 28.0 + cam_right[1] * 8.0 - cam_up[1] * 8.0,
                cam_pos[2] + cam_fwd[2] * 28.0 + cam_right[2] * 8.0 - cam_up[2] * 8.0,
            ];
            ControlPoint0::from_angles(p0, cam_pitch, cam_yaw)
        } else {
            let fwd = source_angles_forward(healer.pitch, healer.yaw);
            let right = source_angles_right(healer.yaw);
            let p0 = [
                healer.origin[0] + fwd[0] * 24.0 + right[0] * 7.0,
                healer.origin[1] + fwd[1] * 24.0 + right[1] * 7.0,
                healer.origin[2] + 44.0 + fwd[2] * 18.0,
            ];
            ControlPoint0::from_angles(p0, healer.pitch, healer.yaw)
        };

        let is_blu = beam.team == 3;
        let is_charge_release = beam.is_charge_release();

        if has_pcf {
            // 1a. Active healing beam (`medicgun_beam_red/blue[_invun]` + optional custom overheal overlay)
            if beam.target_entity != 0 {
                if let Some(target) = sampled
                    .players
                    .iter()
                    .find(|p| p.entity_id == beam.target_entity && p.is_alive())
                {
                    let is_pov_target = cam_mode == CameraMode::Pov && target.is_pov();
                    // When the local POV player is the heal target, avoid spawning CP1 curls &
                    // healing crosses right underneath the first-person eye plane: if the Medic
                    // is behind/beside the camera, skip the beam entirely (matching live TF2's
                    // unobstructed first-person view); if the Medic is in front of us, retract
                    // CP1 cleanly behind the chest plane so particles never clip into the lens!
                    let cp1_pos = if is_pov_target {
                        let hx = cp0.pos[0] - cam_pos[0];
                        let hy = cp0.pos[1] - cam_pos[1];
                        let hz = cp0.pos[2] - cam_pos[2];
                        let h_fwd = hx * cam_fwd[0] + hy * cam_fwd[1] + hz * cam_fwd[2];
                        if h_fwd < 24.0 {
                            continue;
                        }
                        [
                            cam_pos[0] - cam_fwd[0] * 18.0,
                            cam_pos[1] - cam_fwd[1] * 18.0,
                            (target.origin[2] + 38.0).min(cam_pos[2] - 24.0),
                        ]
                    } else {
                        [target.origin[0], target.origin[1], target.origin[2] + 50.0]
                    };
                    let dx = cp1_pos[0] - cp0.pos[0];
                    let dy = cp1_pos[1] - cp0.pos[1];
                    let dz = cp1_pos[2] - cp0.pos[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    if (4.0..=1400.0).contains(&dist) {
                        let cp1 = ControlPoint0::from_angles(cp1_pos, 0.0, target.yaw);
                        let sys_name = match (is_blu, is_charge_release) {
                            (true, true) => "medicgun_beam_blue_invun",
                            (true, false) => "medicgun_beam_blue",
                            (false, true) => "medicgun_beam_red_invun",
                            (false, false) => "medicgun_beam_red",
                        };
                        let variant_bits =
                            (is_charge_release as u8) | ((is_pov_vm as u8) << 1);
                        let key = EffectKey::MediBeam(
                            beam.healer_entity,
                            beam.target_entity,
                            variant_bits,
                        );
                        let warm_secs = if pmgr.has_effect(key) {
                            0.0
                        } else {
                            let age = tl.medibeam_age_secs(
                                beam.healer_entity,
                                beam.target_entity,
                                is_charge_release,
                                cur_tick,
                                1.6,
                            );
                            // Preserve exact demo-clock 1 Hz oscillation phase (`invunglow`) on seeks/screenshots
                            // once past the 1.0s `stage1`/`stage2` lock-on transition!
                            if age >= 1.1 {
                                1.1 + cur_time_f64.rem_euclid(1.0) as f32
                            } else {
                                age
                            }
                        };
                        let seed = 0x4D45_4449_u64
                            .wrapping_add((beam.healer_entity as u64) * 257)
                            .wrapping_add((beam.target_entity as u64) * 17)
                            .wrapping_add((variant_bits as u64) * 997);
                        pmgr.update_continuous_cp1(
                            pbank,
                            key,
                            sys_name,
                            cp0,
                            cp1,
                            sim_dt,
                            seed,
                            1.0,
                            warm_secs,
                        );

                        if beam.has_custom_overheal() {
                            let csys = if is_blu {
                                "medicgun_beam_attrib_overheal_blue"
                            } else {
                                "medicgun_beam_attrib_overheal_red"
                            };
                            let ckey = EffectKey::MediBeamCustom(
                                beam.healer_entity,
                                beam.target_entity,
                                is_pov_vm as u8,
                            );
                            let cwarm = if pmgr.has_effect(ckey) {
                                0.0
                            } else {
                                warm_secs.max(0.4)
                            };
                            pmgr.update_continuous_cp1(
                                pbank,
                                ckey,
                                csys,
                                cp0,
                                cp1,
                                sim_dt,
                                seed ^ 0x51A7,
                                1.0,
                                cwarm,
                            );
                        }
                    }
                }
            }

            // 1b. Full-charge / Uber-release muzzle electricity (`CWeaponMedigun::ManageChargeEffect`)
            if beam.is_full_charge_spark() {
                let fc_sys = if is_blu {
                    "medicgun_invulnstatus_fullcharge_blue"
                } else {
                    "medicgun_invulnstatus_fullcharge_red"
                };
                let fc_key = EffectKey::MediFullCharge(beam.healer_entity, is_pov_vm as u8);
                let fc_seed = 0x0B32_F001_u64
                    .wrapping_add((beam.healer_entity as u64) * 131)
                    .wrapping_add(is_pov_vm as u64);
                pmgr.update_continuous(
                    pbank,
                    fc_key,
                    fc_sys,
                    cp0,
                    sim_dt,
                    fc_seed,
                    1.0,
                    0.85,
                    None,
                    None,
                );
            }
        } else if beam.target_entity != 0 {
            // Legacy ribbon fallback when TF2 `.pcf` assets aren't present
            let Some(target) = sampled.players.iter().find(|p| p.entity_id == beam.target_entity) else {
                continue;
            };
            let p0 = cp0.pos;
            let p3 = [target.origin[0], target.origin[1], target.origin[2] + 50.0];
            let dx = p3[0] - p0[0];
            let dy = p3[1] - p0[1];
            let dz = p3[2] - p0[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if !(8.0..=1200.0).contains(&dist) {
                continue;
            }
            let bend = (dist * 0.34).min(180.0);
            let p1 = [
                p0[0] + cp0.fwd[0] * bend,
                p0[1] + cp0.fwd[1] * bend,
                p0[2] + cp0.fwd[2] * bend,
            ];
            let p2 = [
                p0[0] + dx * 0.72,
                p0[1] + dy * 0.72,
                p0[2] + dz * 0.72 + 10.0,
            ];
            let col = if is_charge_release {
                if is_blu {
                    [0.55, 1.15, 2.35, 0.0]
                } else {
                    [2.35, 0.75, 0.38, 0.0]
                }
            } else if is_blu {
                [0.24, 0.68, 1.85, 0.0]
            } else {
                [1.82, 0.28, 0.18, 0.0]
            };
            const SEGS: usize = 14;
            let mut pts = [[0.0f32; 3]; SEGS + 1];
            for (i, pt) in pts.iter_mut().enumerate() {
                let t = i as f32 / SEGS as f32;
                let u = 1.0 - t;
                let b0 = u * u * u;
                let b1 = 3.0 * u * u * t;
                let b2 = 3.0 * u * t * t;
                let b3 = t * t * t;
                *pt = [
                    b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                    b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
                    b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
                ];
            }
            let width = if is_charge_release { 7.2 } else { 5.4 };
            push_fx_ribbon(&pts, width, width * 1.15, cam_pos, col, 2, out);
            push_fx_billboard(p0, 10.5, cam_right, cam_up, col, 0, out);
            push_fx_billboard(p3, 14.5, cam_right, cam_up, col, 0, out);
        }
    }

    // 1c. Active Teleporter Charged & Entrance/Exit Rising Rings (`particles/teleport_status.pcf`,
    //     exact `C_ObjectTeleporter::StartActiveEffects` & `StartChargedEffects`)!
    if has_pcf {
        for dp in &sampled.dynamic_props {
            if dp.obj_kind != 3 || (dp.team != 2 && dp.team != 3) || dp.health <= 0 {
                continue;
            }
            let Some(mpath) =
                resolve_model_path(&tl.model_precache, &tl.dynamic_models, dp.model_index)
            else {
                continue;
            };
            // Only emit active rings on constructed spinning teleporters (`teleporter_light.mdl`
            // with active spin/running animation, matching `C_ObjectTeleporter::StartActiveEffects`).
            if !mpath.contains("teleporter_light") || (dp.playback_rate <= 0.01 && dp.sequence == 0)
            {
                continue;
            }
            let is_blu = dp.team == 3;
            let lvl = dp.upgrade_level.clamp(1, 3);
            let is_exit = dp.obj_mode == 1;
            let cp0 = ControlPoint0::from_angles(dp.origin, 0.0, dp.angles[1]);
            let dir_sys = match (is_blu, is_exit, lvl) {
                (false, false, 1) => "teleporter_red_entrance_level1",
                (false, false, 2) => "teleporter_red_entrance_level2",
                (false, false, _) => "teleporter_red_entrance_level3",
                (false, true, 1) => "teleporter_red_exit_level1",
                (false, true, 2) => "teleporter_red_exit_level2",
                (false, true, _) => "teleporter_red_exit_level3",
                (true, false, 1) => "teleporter_blue_entrance_level1",
                (true, false, 2) => "teleporter_blue_entrance_level2",
                (true, false, _) => "teleporter_blue_entrance_level3",
                (true, true, 1) => "teleporter_blue_exit_level1",
                (true, true, 2) => "teleporter_blue_exit_level2",
                (true, true, _) => "teleporter_blue_exit_level3",
            };
            let chg_sys = match (is_blu, lvl) {
                (false, 1) => "teleporter_red_charged_level1",
                (false, 2) => "teleporter_red_charged_level2",
                (false, _) => "teleporter_red_charged_level3",
                (true, 1) => "teleporter_blue_charged_level1",
                (true, 2) => "teleporter_blue_charged_level2",
                (true, _) => "teleporter_blue_charged_level3",
            };
            let dkey = EffectKey::TeleporterDir(dp.entity_id, dp.team, dp.obj_mode, lvl);
            let ckey = EffectKey::TeleporterCharged(dp.entity_id, dp.team, lvl);
            let base_seed = 0x7E1E_0000_u64.wrapping_add((dp.entity_id as u64) * 313);
            // Live TF2 active level-3 Teleporter Exits display the compact orange `charged_level*`
            // ring stack without the tall crimson `exit_level*` rising hoops (those belong to
            // entrances / active teleport bursts).
            if !is_exit {
                pmgr.update_continuous(
                    pbank,
                    dkey,
                    dir_sys,
                    cp0,
                    sim_dt,
                    base_seed,
                    1.0,
                    0.55,
                    None,
                    None,
                );
            }
            pmgr.update_continuous(
                pbank,
                ckey,
                chg_sys,
                cp0,
                sim_dt,
                base_seed ^ 0xC4A6,
                1.0,
                0.76,
                None,
                None,
            );
        }
    }

    // 2. Authentic TF2 Fire: Burning Players (`burningplayer_red/blue`) & Active Flamethrowers
    //    (`flamethrower` / `flamethrower_blue` / `flamethrower_crit_*` + `pyro_blast` airblasts!)
    if has_pcf {
        for p in &sampled.players {
            if !p.is_alive() || (p.team != 2 && p.team != 3) {
                continue;
            }
            let is_local_pov_eye = cam_mode == CameraMode::Pov && p.is_pov();

            // 2a. Burning player flames (`burningplayer_red` / `burningplayer_blue`)
            // Live TF2 `OnAddInvulnerable()` immediately clears burning; also suppress flames
            // on Dead Ringer feign-cloaked Spies (`TF_COND_FEIGN_DEATH` + `TF_COND_STEALTHED`)!
            let hide_cloak_fire = p.is_feign_death() && p.is_stealthed();
            if p.is_burning() && !p.is_invulnerable() && !hide_cloak_fire && !is_local_pov_eye {
                let sys = if p.team == 3 {
                    "burningplayer_blue"
                } else {
                    "burningplayer_red"
                };
                let eid = (p.entity_id as usize).min(127);
                let has_hb = (player_burn_mask & (1u128 << eid)) != 0;
                let yaw = if has_hb {
                    player_burn_yaws[eid]
                } else {
                    p.yaw
                };
                let cp0 = ControlPoint0::from_angles(p.origin, 0.0, yaw);
                let (boxes, grounded_floor_z): (&[HitboxWorldPose], Option<f32>) = if has_hb {
                    let s = &player_burn_hitboxes[eid];
                    (&s.boxes, s.grounded_floor_z)
                } else {
                    (&[], if !p.is_airborne() { Some(p.origin[2]) } else { None })
                };
                pmgr.update_continuous_on_model(
                    pbank,
                    EffectKey::BurningPlayer(p.entity_id),
                    sys,
                    cp0,
                    p.vel,
                    boxes,
                    grounded_floor_z,
                    sim_dt,
                    0xB001_u64.wrapping_add(p.entity_id as u64 * 131),
                    1.0,
                    0.30,
                    bsp_opt,
                );
            } else if p.is_burning() && !p.is_invulnerable() && is_local_pov_eye {
                // Exact Valve first-person burning screen overlay (`effects/imcookin.vmt` via `ViewDrawFade`)!
                if pbank.burn_tiled_tex_id != 0
                    && pbank.burn_tiled_meta != 0
                    && pbank.burn_screen_mask_tex_id != 0
                {
                    let cols = (pbank.burn_tiled_meta >> 16) as f32;
                    let n_frames = (pbank.burn_tiled_meta & 0xFFFF) as f32;
                    let kind = (7u32 << 24) | (pbank.burn_tiled_tex_id & 0x00FF_FFFF);
                    let params = [pbank.burn_screen_mask_tex_id as f32, 0.5, 40.0, 0.0];
                    let col = [1.0, 1.0, 1.0, 1.0];
                    let v0 = FxVertex {
                        pos: [-1.0, -1.0, 0.0],
                        uv: [0.0, 0.0],
                        uv1: [cols, n_frames],
                        color: col,
                        params,
                        kind,
                    };
                    let v1 = FxVertex {
                        pos: [1.0, -1.0, 0.0],
                        uv: [1.0, 0.0],
                        uv1: [cols, n_frames],
                        color: col,
                        params,
                        kind,
                    };
                    let v2 = FxVertex {
                        pos: [1.0, 1.0, 0.0],
                        uv: [1.0, 1.0],
                        uv1: [cols, n_frames],
                        color: col,
                        params,
                        kind,
                    };
                    let v3 = FxVertex {
                        pos: [-1.0, 1.0, 0.0],
                        uv: [0.0, 1.0],
                        uv1: [cols, n_frames],
                        color: col,
                        params,
                        kind,
                    };
                    vm_out.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
                }
            }

            // 2b. Post-Jungle Inferno Flamethrower (`CTFFlameManager` 30-point wall-curling stream
            //     driving `new_flame` / `new_flame_crit_*` or Phlogistinator `drg_phlo_stream*_new_flame`!)
            if p.is_flamethrowing() {
                let compute_muzzle = |pos: [f32; 3], pitch: f32, yaw: f32, is_pov_eye: bool| -> [f32; 3] {
                    let fwd = source_angles_forward(pitch, yaw);
                    let right = source_angles_right(yaw);
                    let up = cross3(right, fwd);
                    if is_pov_eye {
                        [
                            pos[0] + fwd[0] * 34.0 + right[0] * 7.5 - up[0] * 8.5,
                            pos[1] + fwd[1] * 34.0 + right[1] * 7.5 - up[1] * 8.5,
                            pos[2] + fwd[2] * 34.0 + right[2] * 7.5 - up[2] * 8.5,
                        ]
                    } else {
                        [
                            pos[0] + fwd[0] * 32.0 + right[0] * 8.0,
                            pos[1] + fwd[1] * 32.0 + right[1] * 8.0,
                            pos[2] + 44.0 + fwd[2] * 24.0,
                        ]
                    }
                };
                let (muzzle_pos, pitch, yaw) = if is_local_pov_eye {
                    let mp = [
                        cam_pos[0] + cam_fwd[0] * 34.0 + cam_right[0] * 7.5 - cam_up[0] * 8.5,
                        cam_pos[1] + cam_fwd[1] * 34.0 + cam_right[1] * 7.5 - cam_up[1] * 8.5,
                        cam_pos[2] + cam_fwd[2] * 34.0 + cam_right[2] * 7.5 - cam_up[2] * 8.5,
                    ];
                    (mp, cam_pitch, cam_yaw)
                } else {
                    (compute_muzzle(p.origin, p.pitch, p.yaw, false), p.pitch, p.yaw)
                };
                let is_phlog = p.is_phlogistinator()
                    || resolve_model_path(
                        &tl.model_precache,
                        &tl.dynamic_models,
                        p.weapon_model_index,
                    )
                    .is_some_and(is_phlogistinator_model_path)
                    || (p.is_pov()
                        && sampled.pov_viewmodel.weapon_model_index != 0
                        && resolve_model_path(
                            &tl.model_precache,
                            &tl.dynamic_models,
                            sampled.pov_viewmodel.weapon_model_index,
                        )
                        .is_some_and(is_phlogistinator_model_path));
                let is_flame_crit = p.is_flamethrower_crit() || p.is_critboosted();
                let (sys, flame_variant) = if is_phlog {
                    if is_flame_crit {
                        ("drg_phlo_stream_crit_new_flame", 4u8)
                    } else {
                        ("drg_phlo_stream_new_flame", 3u8)
                    }
                } else if is_flame_crit {
                    if p.team == 3 {
                        ("new_flame_crit_blue", 2u8)
                    } else {
                        ("new_flame_crit_red", 1u8)
                    }
                } else {
                    ("new_flame", 0u8)
                };
                let key = EffectKey::Flamethrower(p.entity_id, flame_variant);
                // Only build historical motion buffer on the first frame / post-seek warm-sim!
                let mut hist_samples: Vec<FlameHistorySample> = Vec::new();
                if !pmgr.has_effect(key) {
                    let mut raw_hist = Vec::with_capacity(48);
                    tl.sample_player_flame_history(
                        p.entity_id,
                        cur_tick,
                        0.68,
                        is_local_pov_eye,
                        &mut raw_hist,
                    );
                    hist_samples.reserve(raw_hist.len());
                    for (t_off, hpos, hvel, hpitch, hyaw, hfiring) in raw_hist {
                        hist_samples.push(FlameHistorySample {
                            time_offset: t_off,
                            muzzle_pos: compute_muzzle(hpos, hpitch, hyaw, is_local_pov_eye),
                            pitch: hpitch,
                            yaw: hyaw,
                            attacker_vel: hvel,
                            is_firing: hfiring,
                        });
                    }
                }
                let cp0 = ControlPoint0::from_angles(muzzle_pos, pitch, yaw);
                let centroid = pmgr.update_jungle_inferno_flamethrower(
                    pbank,
                    key,
                    sys,
                    cp0,
                    p.vel,
                    &hist_samples,
                    sim_dt,
                    0xF1A3_u64.wrapping_add(p.entity_id as u64 * 977),
                    bsp_opt,
                );
                let lf = source_angles_forward(pitch, yaw);
                let light_pos = centroid.unwrap_or([
                    muzzle_pos[0] + lf[0] * 95.0,
                    muzzle_pos[1] + lf[1] * 95.0,
                    muzzle_pos[2] + lf[2] * 95.0,
                ]);
                let (light_col, light_rad) = if is_phlog {
                    if is_flame_crit {
                        ([0.78, 0.36, 0.09], 175.0)
                    } else {
                        // Match stock TF2 subtle warm Phlog glow without flooding night streets red
                        ([0.45, 0.18, 0.04], 150.0)
                    }
                } else if is_flame_crit {
                    if p.team == 3 {
                        ([0.38, 0.68, 1.25], 190.0)
                    } else {
                        ([1.25, 0.34, 0.22], 190.0)
                    }
                } else {
                    // Subtle warm flicker matching stock TF2 (avoids flooding night streets & viewmodels orange)
                    ([0.38, 0.17, 0.04], 150.0)
                };
                dlights.push(DynamicLight {
                    pos: light_pos,
                    radius: light_rad,
                    color: light_col,
                });
            }
        }

        // 2c. Pyro Airblasts (`pyro_blast`)
        if !tl.airblasts.is_empty() {
            let min_ab = (cur_tick - 0.5 / tick_dt).floor() as i32;
            let max_ab = cur_tick.ceil() as i32;
            let start = tl.airblasts.partition_point(|e| e.tick < min_ab);
            for (idx, ab) in tl.airblasts[start..].iter().enumerate() {
                if ab.tick > max_ab {
                    break;
                }
                let age_secs = ((cur_tick - ab.tick as f64) * tick_dt) as f32;
                if !(0.0..=0.45).contains(&age_secs) {
                    continue;
                }
                let fwd = source_angles_forward(ab.angles[0], ab.angles[1]);
                let pos = [
                    ab.origin[0] + fwd[0] * 28.0,
                    ab.origin[1] + fwd[1] * 28.0,
                    ab.origin[2] + fwd[2] * 28.0,
                ];
                let cp0 = ControlPoint0::from_angles(pos, ab.angles[0], ab.angles[1]);
                pmgr.update_burst(
                    pbank,
                    EffectKey::Airblast(start + idx),
                    "pyro_blast",
                    cp0,
                    age_secs,
                    sim_dt,
                    0xA1B2_u64.wrapping_add(((start + idx) as u64).wrapping_mul(2654435761)),
                    1.0,
                    None,
                    bsp_opt,
                );
            }
        }
    }

    // 3. Live Projectiles: authentic `rockettrail` + `critical_rocket_*` + Dragon's Fury `projectile_fireball`!
    for pr in &sampled.projectiles {
        let mpath = resolve_model_path(&tl.model_precache, &tl.dynamic_models, pr.model_index)
            .unwrap_or("");
        let is_fireball =
            pr.is_fireball() || mpath.contains("balloffire") || mpath.contains("fireball");
        let is_rocket = !pr.no_model()
            && (pr.model_index == 0
                || mpath.contains("rocket")
                || mpath.contains("flare")
                || mpath.contains("cannon"));
        let is_sticky_or_pipe = mpath.contains("sticky")
            || mpath.contains("grenade")
            || mpath.contains("pipe");

        if is_fireball && has_pcf {
            let cp0 = ControlPoint0::from_normal(pr.origin, pr.dir);
            pmgr.update_continuous(
                pbank,
                EffectKey::Fireball(pr.entity_id, pr.serial),
                "projectile_fireball",
                cp0,
                sim_dt,
                0xFB01_u64.wrapping_add(pr.entity_id as u64 * 4099),
                1.0,
                0.22,
                None,
                bsp_opt,
            );
            dlights.push(DynamicLight {
                pos: pr.origin,
                radius: 210.0,
                color: [1.85, 0.72, 0.18],
            });
        } else if is_rocket {
            let tail = [
                pr.origin[0] - pr.dir[0] * 10.0,
                pr.origin[1] - pr.dir[1] * 10.0,
                pr.origin[2] - pr.dir[2] * 10.0,
            ];
            let flicker = 0.88 + 0.16 * (time_secs * 55.0 + pr.entity_id as f32).sin();
            dlights.push(DynamicLight {
                pos: tail,
                radius: 170.0,
                color: [1.15 * flicker, 0.56 * flicker, 0.16 * flicker],
            });
            if has_pcf {
                let trail_key = EffectKey::RocketTrail(pr.entity_id, pr.serial);
                if !pmgr.has_effect(trail_key) {
                    tl.sample_projectile_trail(pr.entity_id, pr.serial, tail, cur_tick, 22, trail_pts);
                    trail_pts.reverse(); // oldest -> newest for trajectory warm-sim
                } else {
                    trail_pts.clear();
                }
                let cp0 = ControlPoint0::from_normal(tail, [-pr.dir[0], -pr.dir[1], -pr.dir[2]]);
                pmgr.update_continuous_along_trail(
                    pbank,
                    trail_key,
                    "rockettrail",
                    cp0,
                    trail_pts,
                    sim_dt,
                    0x7A11_u64.wrapping_add(pr.entity_id as u64 * 7919),
                    if mpath.contains("flare") { 0.6 } else { 1.0 },
                    0.35,
                    None,
                    bsp_opt,
                );
                if pr.critical {
                    let csys = if pr.team == 3 {
                        "critical_rocket_blue"
                    } else {
                        "critical_rocket_red"
                    };
                    pmgr.update_continuous(
                        pbank,
                        EffectKey::CritRocket(pr.entity_id, pr.serial),
                        csys,
                        ControlPoint0::from_normal(pr.origin, pr.dir),
                        sim_dt,
                        0xC217_u64.wrapping_add(pr.entity_id as u64 * 104729),
                        1.0,
                        0.20,
                        None,
                        bsp_opt,
                    );
                }
            } else {
                // Fallback when TF2 PCF bank is unavailable
                push_fx_billboard(
                    tail,
                    13.0 * flicker,
                    cam_right,
                    cam_up,
                    [2.25, 0.96, 0.22, 0.0],
                    0,
                    out,
                );
                tl.sample_projectile_trail(pr.entity_id, pr.serial, tail, cur_tick, 14, trail_pts);
                if trail_pts.len() >= 2 {
                    let smoke_col = if mpath.contains("flare") {
                        [1.05, 0.62, 0.30, 0.36]
                    } else {
                        [0.82, 0.79, 0.75, 0.42]
                    };
                    push_fx_ribbon(trail_pts, 3.2, 12.5, cam_pos, smoke_col, 3, out);
                }
            }
        } else if is_sticky_or_pipe {
            let pulse = 0.70 + 0.30 * (time_secs * 7.5 + pr.entity_id as f32 * 1.7).sin();
            let led_col = if pr.team == 3 {
                [0.20 * pulse, 0.52 * pulse, 1.15 * pulse, 0.0]
            } else {
                [1.15 * pulse, 0.22 * pulse, 0.12 * pulse, 0.0]
            };
            push_fx_billboard(pr.origin, 6.5, cam_right, cam_up, led_col, 0, out);
        }

        if pr.critical {
            let crit_col = if pr.team == 3 {
                [0.42, 1.05, 2.55, 0.0]
            } else {
                [2.55, 0.42, 0.22, 0.0]
            };
            if !has_pcf || !is_rocket {
                push_fx_billboard(pr.origin, 18.5, cam_right, cam_up, crit_col, 0, out);
            }
            dlights.push(DynamicLight {
                pos: pr.origin,
                radius: 200.0,
                color: [crit_col[0] * 0.55, crit_col[1] * 0.55, crit_col[2] * 0.55],
            });
        }
    }

    // 4. Authentic TF2 `.pcf` Explosions (`ExplosionCore_MidAir`, `ExplosionCore_Wall` oriented
    //    to exact surface normal, `ExplosionCore_MidAir_Flare`, `ExplosionCore_buildings`, etc.!)
    if !tl.explosions.is_empty() {
        let max_age_secs = if has_pcf { 2.6 } else { 0.52 };
        let min_ev_tick = (cur_tick - max_age_secs / tick_dt).floor() as i32;
        let max_ev_tick = cur_tick.ceil() as i32;
        let start = tl.explosions.partition_point(|e| e.tick < min_ev_tick);
        for (rel_i, ev) in tl.explosions[start..].iter().enumerate() {
            if ev.tick > max_ev_tick {
                break;
            }
            let age_secs = ((cur_tick - ev.tick as f64) * tick_dt) as f32;
            if age_secs < 0.0 || age_secs > max_age_secs as f32 {
                continue;
            }
            let s = ev.radius_scale;
            let abs_idx = start + rel_i;

            // Dynamic point light illuminating nearby walls, stairs, rocks, & players!
            if age_secs < 0.30 {
                let lf = (1.0 - age_secs / 0.30).powf(1.4);
                let lcol = if ev.is_crit() {
                    if ev.team == 3 {
                        [0.85 * lf, 1.75 * lf, 3.2 * lf]
                    } else {
                        [3.2 * lf, 0.95 * lf, 0.45 * lf]
                    }
                } else {
                    [2.85 * lf, 1.45 * lf, 0.42 * lf]
                };
                dlights.push(DynamicLight {
                    pos: [
                        ev.pos[0] + ev.normal[0] * 14.0,
                        ev.pos[1] + ev.normal[1] * 14.0,
                        ev.pos[2] + ev.normal[2] * 14.0,
                    ],
                    radius: 340.0 * s,
                    color: lcol,
                });
            }

            if has_pcf {
                let key = EffectKey::Explosion(abs_idx);
                if !pmgr.has_effect(key) {
                    let dx = ev.pos[0] - cam_pos[0];
                    let dy = ev.pos[1] - cam_pos[1];
                    let dz = ev.pos[2] - cam_pos[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    let fwd_dot = dx * cam_fwd[0] + dy * cam_fwd[1] + dz * cam_fwd[2];
                    // Skip spawning & 150-step warm-simulating distant or far-behind-camera
                    // explosions across the map on highlight jumps / Frame 1!
                    if d2 > 3200.0 * 3200.0 || (d2 > 700.0 * 700.0 && fwd_dot < -450.0) {
                        continue;
                    }
                }
                let sys_name = match ev.kind() {
                    ExplosionKind::Wall => "explosioncore_wall",
                    ExplosionKind::MidAir => "explosioncore_midair",
                    ExplosionKind::Flare => "explosioncore_midair_flare",
                    ExplosionKind::Building => "explosioncore_buildings",
                    ExplosionKind::Sapper => "explosioncore_sapperdestroyed",
                    ExplosionKind::Jumper => "explosioncore_wall_jumper",
                };
                let cp0 = ControlPoint0::from_normal(ev.pos, ev.normal);
                pmgr.update_burst(
                    pbank,
                    key,
                    sys_name,
                    cp0,
                    age_secs,
                    sim_dt,
                    0xE490_u64.wrapping_add((abs_idx as u64).wrapping_mul(2654435761)),
                    s,
                    None,
                    bsp_opt,
                );
            } else {
                // Fallback stylized blast when TF2 assets are absent
                let t = (age_secs / 0.48).clamp(0.0, 1.0);
                if t < 0.3 {
                    let fl = 1.0 - t / 0.3;
                    push_fx_billboard(
                        ev.pos,
                        72.0 * s * (0.5 + 0.5 * (1.0 - fl)),
                        cam_right,
                        cam_up,
                        [3.0 * fl, 2.0 * fl, 0.8 * fl, 0.0],
                        0,
                        out,
                    );
                }
            }
        }
    }

    // 5. Authentic TF2 Overhead `"CRITICAL HIT!"` / `"MINI-CRIT!"` Particles (`particles/crit.pcf`)
    if has_pcf && !tl.damage_numbers.is_empty() {
        let pov_eid = sampled.players.iter().find(|p| p.is_pov()).map(|p| p.entity_id);
        let watched_eid = match cam_mode {
            CameraMode::Pov => pov_eid,
            CameraMode::Follow => Some(follow_entity),
            CameraMode::Free => pov_eid,
        };
        let min_t = (cur_tick - 2.05 / tick_dt).floor() as i32;
        let max_t = cur_tick.floor() as i32;
        let start = tl.damage_numbers.partition_point(|e| e.tick < min_t);
        for (rel_i, ev) in tl.damage_numbers[start..].iter().enumerate() {
            if ev.tick > max_t {
                break;
            }
            if ev.kind() != CombatTextKind::Damage || (!ev.is_crit() && !ev.is_minicrit()) {
                continue;
            }
            if let Some(weid) = watched_eid {
                if ev.attacker_entity != weid {
                    continue;
                }
            }
            let age_secs = ((cur_tick - ev.tick as f64) * tick_dt) as f32;
            if !(0.0..=2.0).contains(&age_secs) {
                continue;
            }
            let sys_name = if ev.is_crit() {
                "crit_text"
            } else {
                "minicrit_text"
            };
            // Attached to victim's head position (`c_tf_player.cpp:10929`, `PATTACH_POINT_FOLLOW` "head")
            let head_pos = if let Some(vp) = sampled
                .players
                .iter()
                .find(|p| p.entity_id as u16 == ev.victim_entity && p.is_alive())
            {
                [vp.origin[0], vp.origin[1], vp.origin[2] + 72.0 * ev.victim_scale]
            } else {
                [
                    ev.victim_origin[0],
                    ev.victim_origin[1],
                    ev.victim_origin[2] + 72.0 * ev.victim_scale,
                ]
            };
            let cp0 = ControlPoint0::from_normal(head_pos, [1.0, 0.0, 0.0]);
            let abs_idx = start + rel_i;
            pmgr.update_burst(
                pbank,
                EffectKey::CritText(abs_idx),
                sys_name,
                cp0,
                age_secs,
                sim_dt,
                0xC717_u64.wrapping_add((abs_idx as u64).wrapping_mul(11400714819323198485)),
                1.0,
                None,
                None,
            );
        }
    }

    let pov_eid = if cam_mode == CameraMode::Pov {
        sampled.players.iter().find(|p| p.is_pov()).map(|p| p.entity_id)
    } else {
        None
    };

    // 6. Authentic Valve TF2 Bullet Tracers (`particles/bullet_tracers.pcf`: high-speed flying
    //    `tracer1.vmt` streaks from weapon muzzle CP0 to BSP/player impact CP1 + crit/scattergun
    //    impact sparks, driven by exact `CTEFireBullets` + POV hitscan shot ticks & `m_iTracerFreq`!)
    if !tl.tracers.is_empty() {
        let lookback = (1.2 / tick_dt).ceil() as i32;
        let min_tr_tick = (cur_tick.floor() as i32) - lookback;
        let max_tr_tick = cur_tick.ceil() as i32;
        let start = tl.tracers.partition_point(|e| e.tick < min_tr_tick);
        for (rel_i, ev) in tl.tracers[start..].iter().enumerate() {
            if ev.tick > max_tr_tick {
                break;
            }
            let ev_style = ev.style();
            if ev_style == BulletTracerStyle::None {
                continue;
            }
            let age_secs = ((cur_tick - ev.tick as f64) * tick_dt) as f32;
            if !(0.0..=1.15).contains(&age_secs) {
                continue;
            }
            let (n_bullets, default_spread, tracer_freq) = ev_style.firing_params();
            if n_bullets == 0 || tracer_freq == 0 {
                continue;
            }
            let Some(sys_name) = ev_style.pcf_system_name(ev.team, ev.is_crit()) else {
                continue;
            };
            let spread = if ev.spread > 0.0 {
                ev.spread
            } else {
                default_spread
            };
            let abs_idx = start + rel_i;
            let is_pov_shot = Some(ev.entity_id) == pov_eid;
            // Pre-cull distant/behind-camera uncached bullet shots before spawning & raycasting!
            if !is_pov_shot {
                let dx = ev.origin[0] - cam_pos[0];
                let dy = ev.origin[1] - cam_pos[1];
                let dz = ev.origin[2] - cam_pos[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 > 800.0 * 800.0 {
                    let fwd = source_angles_forward(ev.pitch, ev.yaw);
                    let to_cam_dot = (-dx) * fwd[0] + (-dy) * fwd[1] + (-dz) * fwd[2];
                    let cam_fwd_dot = dx * cam_fwd[0] + dy * cam_fwd[1] + dz * cam_fwd[2];
                    let away_far = d2 > 3600.0 * 3600.0 && to_cam_dot < 0.0;
                    let behind_away = cam_fwd_dot < -600.0 && (fwd[0] * cam_fwd[0] + fwd[1] * cam_fwd[1] + fwd[2] * cam_fwd[2]) < 0.15;
                    if (away_far || behind_away)
                        && !pmgr.has_effect(EffectKey::BulletTracer(abs_idx, 0))
                    {
                        continue;
                    }
                }
            }

            for i_bullet in 0..n_bullets {
                if (ev.shot_seq.wrapping_add(i_bullet as u32)) % (tracer_freq as u32) != 0 {
                    continue;
                }
                let seed = 0x5452_u64
                    .wrapping_add((abs_idx as u64).wrapping_mul(11400714819323198485))
                    .wrapping_add((i_bullet as u64).wrapping_mul(2862933555777941757));

                let build_endpoints = || -> Option<(ControlPoint0, [f32; 3])> {
                    let fwd = source_angles_forward(ev.pitch, ev.yaw);
                    let right = source_angles_right(ev.yaw);
                    let up = cross3(right, fwd);
                    let (sx, sy) = if i_bullet == 0 && n_bullets > 1 {
                        (0.0, 0.0)
                    } else {
                        let mut rng = SourceUniformRng::new(
                            (ev.seed as i32).wrapping_add(i_bullet as i32),
                        );
                        (
                            rng.range(-0.5, 0.5) + rng.range(-0.5, 0.5),
                            rng.range(-0.5, 0.5) + rng.range(-0.5, 0.5),
                        )
                    };
                    let raw_dir = [
                        fwd[0] + (sx * spread) * right[0] + (sy * spread) * up[0],
                        fwd[1] + (sx * spread) * right[1] + (sy * spread) * up[1],
                        fwd[2] + (sx * spread) * right[2] + (sy * spread) * up[2],
                    ];
                    let dl = len3(raw_dir).max(1e-5);
                    let dir = [raw_dir[0] / dl, raw_dir[1] / dl, raw_dir[2] / dl];

                    let cp1 = trace_bullet_endpoint(
                        ev.origin,
                        dir,
                        ev.entity_id,
                        ev.team,
                        sampled,
                        bsp_tree,
                    );
                    let muzzle_pos = if age_secs <= 0.045 {
                        player_muzzle_cp0
                            .get(ev.entity_id as usize)
                            .and_then(|c| *c)
                            .map(|m| {
                                if is_pov_shot {
                                    // Exact Valve `fx_tracer.cpp:162-163` (`ParticleTracerCallback`):
                                    // shift viewmodel muzzle +4 right, -0.5 Z so world-FOV tracer exits barrel cleanly
                                    [
                                        m.pos[0] + right[0] * 4.0,
                                        m.pos[1] + right[1] * 4.0,
                                        m.pos[2] + right[2] * 4.0 - 0.5,
                                    ]
                                } else {
                                    m.pos
                                }
                            })
                    } else {
                        None
                    }
                    .unwrap_or_else(|| {
                        [
                            ev.origin[0] + fwd[0] * 22.0 + right[0] * 6.0 - up[0] * 5.0,
                            ev.origin[1] + fwd[1] * 22.0 + right[1] * 6.0 - up[1] * 5.0,
                            ev.origin[2] + fwd[2] * 22.0 + right[2] * 6.0 - up[2] * 5.0,
                        ]
                    });
                    let dx = cp1[0] - muzzle_pos[0];
                    let dy = cp1[1] - muzzle_pos[1];
                    let dz = cp1[2] - muzzle_pos[2];
                    if dx * dx + dy * dy + dz * dz < 16.0 * 16.0 {
                        return None;
                    }
                    Some((ControlPoint0::from_normal(muzzle_pos, dir), cp1))
                };

                if has_pcf {
                    pmgr.update_burst_cp1(
                        pbank,
                        EffectKey::BulletTracer(abs_idx, i_bullet),
                        sys_name,
                        age_secs,
                        sim_dt,
                        seed,
                        1.0,
                        build_endpoints,
                    );
                } else if age_secs < 0.25 {
                    if let Some((cp0, cp1)) = build_endpoints() {
                        let d = [
                            cp1[0] - cp0.pos[0],
                            cp1[1] - cp0.pos[1],
                            cp1[2] - cp0.pos[2],
                        ];
                        let total = len3(d);
                        let speed = 6000.0f32;
                        let head_dist = age_secs * speed;
                        if total > 16.0 && head_dist < total {
                            let inv = 1.0 / total;
                            let dir = [d[0] * inv, d[1] * inv, d[2] * inv];
                            let tail_dist = (head_dist - (head_dist.min(360.0))).max(0.0);
                            let p0 = [
                                cp0.pos[0] + dir[0] * tail_dist,
                                cp0.pos[1] + dir[1] * tail_dist,
                                cp0.pos[2] + dir[2] * tail_dist,
                            ];
                            let p1 = [
                                cp0.pos[0] + dir[0] * head_dist,
                                cp0.pos[1] + dir[1] * head_dist,
                                cp0.pos[2] + dir[2] * head_dist,
                            ];
                            let col = if ev.is_crit() {
                                if ev.team == 3 {
                                    [0.35, 0.95, 2.5, 0.0]
                                } else {
                                    [2.5, 0.35, 0.20, 0.0]
                                }
                            } else {
                                [1.8, 1.45, 0.72, 0.0]
                            };
                            let w = if ev.is_crit() { 3.0 } else { 1.2 };
                            push_fx_ribbon(&[p0, p1], w * 0.4, w, cam_pos, col, 3, out);
                        }
                    }
                }
            }
        }
    }

    // 6c. Machina / Shooting Star / Heatmaker Focus (`dxhr_sniper_rail_red/blue`) & Classic
    //     (`tfc_sniper_distortion_trail`) lingering sniper railgun trails (`CTETFParticleEffect`)!
    if !tl.sniper_rails.is_empty() {
        let lookback = (1.35 / tick_dt).ceil() as i32;
        let min_r_tick = (cur_tick.floor() as i32) - lookback;
        let max_r_tick = cur_tick.ceil() as i32;
        let start = tl.sniper_rails.partition_point(|e| e.tick < min_r_tick);
        for rail in &tl.sniper_rails[start..] {
            if rail.tick > max_r_tick {
                break;
            }
            let age_secs = ((cur_tick - rail.tick as f64) * tick_dt) as f32;
            if !(0.0..=1.25).contains(&age_secs) {
                continue;
            }
            // Exact Valve `sniper_dxhr_rail_red/blue`: 1.25s life, fade out over final 0.5s,
            // radius shrinks 6.0 -> 1.0 in first 0.3s (scale_bias 0.9).
            let fade = if age_secs <= 0.75 {
                1.0
            } else {
                (1.0 - (age_secs - 0.75) / 0.5).clamp(0.0, 1.0)
            };
            let w_u = (age_secs / 0.30).clamp(0.0, 1.0);
            let width = if rail.is_classic() {
                2.2 * (0.6 + 0.4 * fade)
            } else {
                (6.0 - 5.0 * w_u.powf(0.15)) * 0.55
            };
            let dx = rail.end_pos[0] - rail.start_pos[0];
            let dy = rail.end_pos[1] - rail.start_pos[1];
            let dz = rail.end_pos[2] - rail.start_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist < 24.0 {
                continue;
            }
            // Valve fades alpha from 0..1 over first 100 HU from start; also keep clear of camera near plane
            let mut s_frac = (32.0 / dist).min(0.35);
            let mut p0 = [
                rail.start_pos[0] + dx * s_frac,
                rail.start_pos[1] + dy * s_frac,
                rail.start_pos[2] + dz * s_frac,
            ];
            let cam_d2 = (p0[0] - cam_pos[0]).powi(2)
                + (p0[1] - cam_pos[1]).powi(2)
                + (p0[2] - cam_pos[2]).powi(2);
            if cam_d2 < 56.0 * 56.0 {
                s_frac = (s_frac + 56.0 / dist).min(0.75);
                p0 = [
                    rail.start_pos[0] + dx * s_frac,
                    rail.start_pos[1] + dy * s_frac,
                    rail.start_pos[2] + dz * s_frac,
                ];
            }
            let col = if rail.is_classic() {
                [0.75 * fade, 0.80 * fade, 0.88 * fade, 0.25 * fade]
            } else if rail.team == 3 {
                [0.52 * fade, 0.65 * fade, 1.75 * fade, 0.0]
            } else {
                [1.75 * fade, 0.52 * fade, 0.48 * fade, 0.0]
            };
            push_fx_ribbon(&[p0, rail.end_pos], width, width, cam_pos, col, 3, out);
        }
    }

    // 6b. Synced Third-Person Muzzle Flashes (`m_nMuzzleFlashParity` / `CTEFireBullets` / Minigun)
    //     Attached directly to each shooter's bone-merged weapon `"muzzle"` attachment!
    if !tl.muzzle_flashes.is_empty() {
        let lookback = (1.5 / tick_dt).ceil() as i32;
        let min_mf_tick = (cur_tick.floor() as i32) - lookback;
        let max_mf_tick = cur_tick.ceil() as i32;
        let start = tl.muzzle_flashes.partition_point(|e| e.tick < min_mf_tick);
        let mut minigun_mask = 0u128;

        let resolve_cp0 = |eid: u8| -> Option<ControlPoint0> {
            let idx = eid as usize;
            if idx < player_muzzle_cp0.len() {
                if let Some(cp) = player_muzzle_cp0[idx] {
                    return Some(cp);
                }
            }
            let p = sampled
                .players
                .iter()
                .find(|p| p.entity_id == eid && p.is_alive())?;
            if p.is_stealthed() && !p.is_pov() {
                return None;
            }
            let eye_h = if p.is_ducking() { 45.0 } else { 64.0 };
            let fwd = source_angles_forward(p.pitch, p.yaw);
            let right = source_angles_right(p.yaw);
            let up = cross3(right, fwd);
            let pos = [
                p.origin[0] + fwd[0] * 28.0 + right[0] * 7.0 - up[0] * 6.0,
                p.origin[1] + fwd[1] * 28.0 + right[1] * 7.0 - up[1] * 6.0,
                p.origin[2] + eye_h + fwd[2] * 28.0 + right[2] * 7.0 - up[2] * 6.0,
            ];
            Some(ControlPoint0::from_angles(pos, p.pitch, p.yaw))
        };

        for (rel_i, ev) in tl.muzzle_flashes[start..].iter().enumerate() {
            if ev.tick > max_mf_tick {
                break;
            }
            let ev_style = ev.style();
            if ev_style == MuzzleFlashStyle::None || Some(ev.entity_id) == pov_eid {
                continue;
            }
            let age_secs = ((cur_tick - ev.tick as f64) * tick_dt) as f32;
            if age_secs < 0.0 {
                continue;
            }
            if ev_style == MuzzleFlashStyle::Minigun {
                if age_secs <= 0.14 {
                    let idx = ev.entity_id as usize;
                    if idx < 128 {
                        minigun_mask |= 1u128 << idx;
                    }
                }
                continue;
            }
            if age_secs > ev_style.max_burst_age_secs() {
                continue;
            }
            let Some(cp0) = resolve_cp0(ev.entity_id) else {
                continue;
            };
            let abs_idx = start + rel_i;
            let seed =
                0x4D5A_u64.wrapping_add((abs_idx as u64).wrapping_mul(11400714819323198485));
            if has_pcf {
                if let Some(sys_name) = ev_style.pcf_system_name() {
                    pmgr.update_burst(
                        pbank,
                        EffectKey::MuzzleFlash(abs_idx),
                        sys_name,
                        cp0,
                        age_secs,
                        sim_dt,
                        seed,
                        1.0,
                        None,
                        None,
                    );
                }
            } else if age_secs < 0.06 {
                let fl = (1.0 - age_secs / 0.06).clamp(0.0, 1.0);
                let ang = ((seed & 0xFFFF) as f32 / 65535.0) * std::f32::consts::TAU;
                push_rotated_fx_billboard(
                    cp0.pos,
                    8.5 * (0.55 + 0.45 * fl),
                    ang,
                    cam_right,
                    cam_up,
                    [2.1 * fl, 1.3 * fl, 0.42 * fl, 0.0],
                    5,
                    out,
                );
            }
            if let Some((dur, radius, intensity)) = ev_style.dlight_params() {
                if age_secs < dur {
                    let fl = (1.0 - age_secs / dur).clamp(0.0, 1.0);
                    let k = fl * fl * intensity;
                    dlights.push(DynamicLight {
                        pos: cp0.pos,
                        radius,
                        color: [1.45 * k, 0.96 * k, 0.34 * k],
                    });
                }
            }
        }

        let mut m = minigun_mask;
        while m != 0 {
            let eid = m.trailing_zeros() as usize;
            m &= m - 1;
            let Some(cp0) = resolve_cp0(eid as u8) else {
                continue;
            };
            let seed =
                0x4D47_u64.wrapping_add((eid as u64).wrapping_mul(2862933555777941757));
            if has_pcf {
                pmgr.update_continuous(
                    pbank,
                    EffectKey::MinigunMuzzle(eid as u8),
                    "muzzle_minigun_constant",
                    cp0,
                    sim_dt,
                    seed,
                    1.0,
                    0.12,
                    None,
                    None,
                );
            } else {
                let ang = time_secs * 37.0 + eid as f32;
                push_rotated_fx_billboard(
                    cp0.pos,
                    9.5,
                    ang,
                    cam_right,
                    cam_up,
                    [1.9, 1.2, 0.38, 0.0],
                    5,
                    out,
                );
            }
            let flicker = 0.72 + 0.28 * (time_secs * 53.0 + eid as f32).sin().abs();
            if let Some((_, radius, intensity)) = MuzzleFlashStyle::Minigun.dlight_params() {
                let k = intensity * flicker;
                dlights.push(DynamicLight {
                    pos: cp0.pos,
                    radius,
                    color: [1.45 * k, 0.96 * k, 0.34 * k],
                });
            }
        }
    }

    // 7. Finalize PCF particle stepping & emit frustum-culled, back-to-front sorted `SpriteCard` quads!
    if has_pcf {
        pmgr.finish_step(pbank, sim_dt, bsp_opt);
        let tan_y = (world_fov_deg.clamp(10.0, 150.0) * 0.5).to_radians().tan();
        let frustum_tan = Some((tan_y * aspect.max(0.5), tan_y));
        pmgr.emit_sorted_quads_frustum_into(
            pbank,
            cam_pos,
            Some(cam_fwd),
            cam_right,
            cam_up,
            frustum_tan,
            out,
            |q, dst| {
                write_particle_quad_raw(q, dst);
            },
        );
    }

    // 8. Exact Valve `CSniperDot::DrawModel` (`tf_weapon_sniperrifle.cpp:1468-1623`):
    // dual additive laser dot sprites (`effects/sniperdot_red/blue.vmt`) for zoomed Snipers!
    if pbank.sniperdot_tex_ids[0] != 0 || pbank.sniperdot_tex_ids[1] != 0 {
        let pov_eid = tl.pov_entity_id.map(|e| e as u8).unwrap_or(0);
        let active_fp_eid = if cam_mode == CameraMode::Pov {
            if sampled.pov_obs_mode == 4 && sampled.pov_obs_target != 0 {
                sampled.pov_obs_target
            } else if sampled.pov_obs_mode == 0 {
                pov_eid
            } else {
                0
            }
        } else {
            0
        };
        let push_sniper_dot = |center: [f32; 3],
                               full_size: f32,
                               strength: f32,
                               team: u8,
                               out_v: &mut Vec<FxVertex>| {
            let tex_id = if team == 3 {
                pbank.sniperdot_tex_ids[1]
            } else {
                pbank.sniperdot_tex_ids[0]
            };
            if tex_id == 0 {
                return;
            }
            let emit_layer = |diam: f32, alpha: f32, out_v: &mut Vec<FxVertex>| {
                let r = diam * 0.5;
                let rx = [cam_right[0] * r, cam_right[1] * r, cam_right[2] * r];
                let uy = [cam_up[0] * r, cam_up[1] * r, cam_up[2] * r];
                let c0 = [center[0] - rx[0] - uy[0], center[1] - rx[1] - uy[1], center[2] - rx[2] - uy[2]];
                let c1 = [center[0] + rx[0] - uy[0], center[1] + rx[1] - uy[1], center[2] + rx[2] - uy[2]];
                let c2 = [center[0] + rx[0] + uy[0], center[1] + rx[1] + uy[1], center[2] + rx[2] + uy[2]];
                let c3 = [center[0] - rx[0] + uy[0], center[1] - rx[1] + uy[1], center[2] - rx[2] + uy[2]];
                let col = [1.0, 1.0, 1.0, alpha];
                // Match Valve `CSniperDot::DrawModel` (`tf_weapon_sniperrifle.cpp:1614-1618`):
                // subtle soft crimson laser dot without HDR white-hot bloom blowout.
                let params = [0.0, 0.72, 0.0, 1.0];
                let v0 = FxVertex::sprite_card(c0, [0.0, 1.0], [0.0, 1.0], col, params, tex_id);
                let v1 = FxVertex::sprite_card(c1, [1.0, 1.0], [1.0, 1.0], col, params, tex_id);
                let v2 = FxVertex::sprite_card(c2, [1.0, 0.0], [1.0, 0.0], col, params, tex_id);
                let v3 = FxVertex::sprite_card(c3, [0.0, 0.0], [0.0, 0.0], col, params, tex_id);
                out_v.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
            };
            // Exact Valve `outercolor = {255,255,255,128}` (`128/255 = 0.502`) + charge-scaled inner core
            emit_layer(full_size, 128.0 / 255.0, out_v);
            emit_layer(full_size * strength.clamp(0.1, 1.0), 0.72, out_v);
        };

        for p in &sampled.players {
            if !p.is_alive() || p.class_id != 2 || !p.is_zoomed() {
                continue;
            }
            if p.entity_id == active_fp_eid {
                // First-person zoomed Sniper: clamped to `c_fMaxSizeDistVR = 384.0`, `flSize = 2.4`
                let end_raw = trace_bullet_endpoint(cam_pos, cam_fwd, p.entity_id, p.team, sampled, bsp_tree);
                let dx = end_raw[0] - cam_pos[0];
                let dy = end_raw[1] - cam_pos[1];
                let dz = end_raw[2] - cam_pos[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().min(384.0);
                let back = (dist - 4.0).max(8.0);
                let pos = [
                    cam_pos[0] + cam_fwd[0] * back,
                    cam_pos[1] + cam_fwd[1] * back,
                    cam_pos[2] + cam_fwd[2] * back,
                ];
                let strength = (sampled.pov_hud.charge_pct as f32 / 100.0).clamp(0.1, 1.0);
                push_sniper_dot(pos, 2.4, strength, p.team, out);
            } else {
                // Remote zoomed Sniper: full world trace, `flSize = 6.0`
                let eye = [
                    p.origin[0],
                    p.origin[1],
                    p.origin[2] + if p.is_ducking() { 45.0 } else { 75.0 },
                ];
                let (sp, cp) = p.pitch.to_radians().sin_cos();
                let (sy, cy) = p.yaw.to_radians().sin_cos();
                let dir = [cp * cy, cp * sy, -sp];
                let end_raw = trace_bullet_endpoint(eye, dir, p.entity_id, p.team, sampled, bsp_tree);
                let pos = [
                    end_raw[0] - dir[0] * 4.0,
                    end_raw[1] - dir[1] * 4.0,
                    end_raw[2] - dir[2] * 4.0,
                ];
                push_sniper_dot(pos, 6.0, 0.5, p.team, out);
            }
        }
    }
}

/// Exact Valve `CUniformRandomStream` (Park-Miller Lehmer + Bays-Durham shuffle,
/// `vstdlib/random.cpp:85-150`) so `CTEFireBullets` pellet spread matches live TF2 bit-for-bit!
struct SourceUniformRng {
    idum: i32,
    iy: i32,
    iv: [i32; 32],
}

impl SourceUniformRng {
    #[inline]
    fn new(seed: i32) -> Self {
        Self {
            idum: if seed < 0 { seed } else { -seed },
            iy: 0,
            iv: [0; 32],
        }
    }

    #[inline]
    fn next_i32(&mut self) -> i32 {
        const IA: i32 = 16807;
        const IM: i32 = 2_147_483_647;
        const IQ: i32 = 127_773;
        const IR: i32 = 2836;
        const NTAB: usize = 32;
        const NDIV: i32 = 1 + (IM - 1) / (NTAB as i32);

        if self.idum <= 0 || self.iy == 0 {
            if -self.idum < 1 {
                self.idum = 1;
            } else {
                self.idum = -self.idum;
            }
            for j in (0..NTAB + 8).rev() {
                let k = self.idum / IQ;
                self.idum = IA.wrapping_mul(self.idum - k * IQ) - IR * k;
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
        self.idum = IA.wrapping_mul(self.idum - k * IQ) - IR * k;
        if self.idum < 0 {
            self.idum += IM;
        }
        let j = ((self.iy / NDIV) as usize) & (NTAB - 1);
        self.iy = self.iv[j];
        self.iv[j] = self.idum;
        self.iy
    }

    #[inline]
    fn range(&mut self, low: f32, high: f32) -> f32 {
        const AM: f32 = 1.0 / 2_147_483_647.0;
        const RNMX: f32 = 1.0 - 1.2e-7;
        let fl = (AM * self.next_i32() as f32).min(RNMX);
        fl * (high - low) + low
    }
}

/// Trace a hitscan bullet ray against BSP world brushes and opposing-team TF2 player hulls
/// (exact `VEC_HULL_MIN/MAX`: `[-24..24, -24..24, 0..82/62]`; passes through teammates as in TF2).
fn trace_bullet_endpoint(
    origin: [f32; 3],
    dir: [f32; 3],
    shooter_eid: u8,
    shooter_team: u8,
    sampled: &SampledFrame,
    bsp_tree: &BspTree,
) -> [f32; 3] {
    const MAX_DIST: f32 = 4096.0;
    let far = [
        origin[0] + dir[0] * MAX_DIST,
        origin[1] + dir[1] * MAX_DIST,
        origin[2] + dir[2] * MAX_DIST,
    ];
    let mut best_dist = bsp_tree
        .trace_brush_ray(origin, far)
        .map(|(frac, _)| frac * MAX_DIST)
        .unwrap_or(MAX_DIST);

    // Slab ray-AABB intersection against living enemy player hulls
    let inv_dir = [
        if dir[0].abs() > 1e-6 { 1.0 / dir[0] } else { f32::INFINITY },
        if dir[1].abs() > 1e-6 { 1.0 / dir[1] } else { f32::INFINITY },
        if dir[2].abs() > 1e-6 { 1.0 / dir[2] } else { f32::INFINITY },
    ];
    for p in &sampled.players {
        if p.entity_id == shooter_eid
            || !p.is_alive()
            || (shooter_team != 0 && p.team == shooter_team)
        {
            continue;
        }
        let h = if p.is_ducking() { 62.0 } else { 82.0 };
        let bmin = [p.origin[0] - 24.0, p.origin[1] - 24.0, p.origin[2]];
        let bmax = [p.origin[0] + 24.0, p.origin[1] + 24.0, p.origin[2] + h];
        let mut tmin = 0.0f32;
        let mut tmax = best_dist;
        let mut hit = true;
        for k in 0..3 {
            if inv_dir[k].is_infinite() {
                if origin[k] < bmin[k] || origin[k] > bmax[k] {
                    hit = false;
                    break;
                }
            } else {
                let mut t1 = (bmin[k] - origin[k]) * inv_dir[k];
                let mut t2 = (bmax[k] - origin[k]) * inv_dir[k];
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    hit = false;
                    break;
                }
            }
        }
        if hit && tmin > 8.0 && tmin < best_dist {
            best_dist = tmin;
        }
    }

    [
        origin[0] + dir[0] * best_dist,
        origin[1] + dir[1] * best_dist,
        origin[2] + dir[2] * best_dist,
    ]
}

#[inline(always)]
fn write_particle_quad_raw(q: &EmittedSpriteQuad, dst: *mut FxVertex) {
    let r0 = q.uv0_rect;
    let r1 = q.uv1_rect;
    let v0 = FxVertex::sprite_card(q.corners[0], [r0[0], r0[3]], [r1[0], r1[3]], q.color, q.params, q.tex_id);
    let v1 = FxVertex::sprite_card(q.corners[1], [r0[2], r0[3]], [r1[2], r1[3]], q.color, q.params, q.tex_id);
    let v2 = FxVertex::sprite_card(q.corners[2], [r0[2], r0[1]], [r1[2], r1[1]], q.color, q.params, q.tex_id);
    let v3 = FxVertex::sprite_card(q.corners[3], [r0[0], r0[1]], [r1[0], r1[1]], q.color, q.params, q.tex_id);
    unsafe {
        dst.write(v0);
        dst.add(1).write(v1);
        dst.add(2).write(v2);
        dst.add(3).write(v0);
        dst.add(4).write(v2);
        dst.add(5).write(v3);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_rotated_fx_billboard(
    center: [f32; 3],
    radius: f32,
    angle_rad: f32,
    cam_right: [f32; 3],
    cam_up: [f32; 3],
    color: [f32; 4],
    kind: u32,
    out: &mut Vec<FxVertex>,
) {
    let (s, c) = angle_rad.sin_cos();
    let rr = [
        cam_right[0] * c + cam_up[0] * s,
        cam_right[1] * c + cam_up[1] * s,
        cam_right[2] * c + cam_up[2] * s,
    ];
    let ru = [
        -cam_right[0] * s + cam_up[0] * c,
        -cam_right[1] * s + cam_up[1] * c,
        -cam_right[2] * s + cam_up[2] * c,
    ];
    push_fx_billboard(center, radius, rr, ru, color, kind, out);
}

/// Emit a horizontal soft contact shadow disc just above ground level (`z + 0.85 HU`).
#[inline]
fn push_ground_shadow(origin: [f32; 3], radius: f32, alpha: f32, out: &mut Vec<FxVertex>) {
    let z = origin[2] + 0.85;
    let col = [0.0, 0.0, 0.0, alpha];
    let v0 = FxVertex::legacy([origin[0] - radius, origin[1] - radius, z], [-1.0, -1.0], col, 4);
    let v1 = FxVertex::legacy([origin[0] + radius, origin[1] - radius, z], [ 1.0, -1.0], col, 4);
    let v2 = FxVertex::legacy([origin[0] + radius, origin[1] + radius, z], [ 1.0,  1.0], col, 4);
    let v3 = FxVertex::legacy([origin[0] - radius, origin[1] + radius, z], [-1.0,  1.0], col, 4);
    out.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
}

/// Emit projected world blood splatters (`decals/blood1..4`) from `CTETFBlood` and blast scorch
/// marks (`decals/scorch1`) from `CTETFExplosion`, ray-cast onto BSP surfaces and lit by VRAD.
/// Resolved surfaces, VRAD lighting, edge-clipping checks, and quad vertices are cached per event
/// index so static decals incur zero BSP raycasts or lighting lookups after their first visible frame.
#[allow(clippy::too_many_arguments)]
fn emit_world_decals(
    tl: &DemoTimeline,
    cur_tick: f64,
    cam_pos: [f32; 3],
    cam_fwd: [f32; 3],
    bsp_tree: &BspTree,
    bsp_env: &BspEnvironment,
    decal_tex_ids: [u32; 5],
    cache: &mut WorldDecalCache,
    frame_pool: &mut FrameWorkerPool,
    out: &mut Vec<FxVertex>,
) {
    let scorch_tex = decal_tex_ids[4];
    let has_blood = decal_tex_ids[0..4].iter().any(|&t| t != 0);
    if scorch_tex == 0 && !has_blood {
        return;
    }

    let cur_tick_i = cur_tick.floor() as i32;
    let tick_dt = tl.tick_interval.max(0.001) as f64;
    let window_ticks = (45.0 / tick_dt).round() as i32;
    let min_tick = cur_tick_i - window_ticks;

    let build_surface = |hit_pos: [f32; 3], hit_n: [f32; 3], is_brush: bool| -> ResolvedDecalSurface {
        let ref_v = if hit_n[2].abs() > 0.9 {
            [1.0f32, 0.0, 0.0]
        } else {
            [0.0f32, 0.0, 1.0]
        };
        let u0 = cross3(ref_v, hit_n);
        let ul = (u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]).sqrt().max(1e-5);
        let u0 = [u0[0] / ul, u0[1] / ul, u0[2] / ul];
        let v0 = cross3(hit_n, u0);

        let sample_p = [
            hit_pos[0] + hit_n[0] * 6.0,
            hit_pos[1] + hit_n[1] * 6.0,
            hit_pos[2] + hit_n[2] * 6.0,
        ];
        let (amb_top, amb_bot, sun_vis, _, _) =
            bsp_tree.sample_entity_lighting_with_key(sample_p, bsp_env);
        let ndotl = (hit_n[0] * bsp_env.sun_dir[0]
            + hit_n[1] * bsp_env.sun_dir[1]
            + hit_n[2] * bsp_env.sun_dir[2])
            .max(0.0);
        let hemi = hit_n[2] * 0.5 + 0.5;
        let lit = [
            (amb_bot[0] * (1.0 - hemi) + amb_top[0] * hemi + bsp_env.sun_color[0] * ndotl * sun_vis)
                .clamp(0.08, 2.2),
            (amb_bot[1] * (1.0 - hemi) + amb_top[1] * hemi + bsp_env.sun_color[1] * ndotl * sun_vis)
                .clamp(0.08, 2.2),
            (amb_bot[2] * (1.0 - hemi) + amb_top[2] * hemi + bsp_env.sun_color[2] * ndotl * sun_vis)
                .clamp(0.08, 2.2),
        ];
        let zero_v = FxVertex {
            pos: [0.0; 3],
            uv: [0.0; 2],
            uv1: [0.0; 2],
            color: [0.0; 4],
            params: [0.0; 4],
            kind: 0,
        };
        ResolvedDecalSurface {
            hit_pos,
            hit_n,
            is_brush,
            lit,
            u0,
            v0,
            last_idx: u32::MAX,
            supported_ok: false,
            radius: 0.0,
            verts: [zero_v; 6],
        }
    };

    let finalize_surface_quad = |surf: &mut ResolvedDecalSurface,
                                 idx: u32,
                                 base_radius: f32,
                                 rot_rad: f32,
                                 alpha: f32,
                                 is_blood: bool,
                                 check_edges: bool,
                                 tex_id: u32| {
        if surf.last_idx == idx {
            return;
        }
        let hit_pos = surf.hit_pos;
        let hit_n = surf.hit_n;
        let (sr, cr) = rot_rad.sin_cos();
        let u0 = surf.u0;
        let v0 = surf.v0;
        let u = [
            u0[0] * cr - v0[0] * sr,
            u0[1] * cr - v0[1] * sr,
            u0[2] * cr - v0[2] * sr,
        ];
        let v = [
            u0[0] * sr + v0[0] * cr,
            u0[1] * sr + v0[1] * cr,
            u0[2] * sr + v0[2] * cr,
        ];

        let mut radius = base_radius;
        let mut supported_ok = true;
        if check_edges {
            let check_r = radius * 0.72;
            let dirs = [
                [u[0] * check_r, u[1] * check_r, u[2] * check_r],
                [-u[0] * check_r, -u[1] * check_r, -u[2] * check_r],
                [v[0] * check_r, v[1] * check_r, v[2] * check_r],
                [-v[0] * check_r, -v[1] * check_r, -v[2] * check_r],
            ];
            let mut supported = 0u32;
            for d in dirs {
                let pa = [
                    hit_pos[0] + d[0] + hit_n[0] * 3.0,
                    hit_pos[1] + d[1] + hit_n[1] * 3.0,
                    hit_pos[2] + d[2] + hit_n[2] * 3.0,
                ];
                let pb = [
                    hit_pos[0] + d[0] - hit_n[0] * 4.5,
                    hit_pos[1] + d[1] - hit_n[1] * 4.5,
                    hit_pos[2] + d[2] - hit_n[2] * 4.5,
                ];
                if let Some((frac, pn)) = bsp_tree.trace_brush_ray(pa, pb) {
                    if frac > 0.05 && frac < 0.98 {
                        let nd = pn[0] * hit_n[0] + pn[1] * hit_n[1] + pn[2] * hit_n[2];
                        if nd > 0.85 {
                            supported += 1;
                        }
                    }
                }
            }
            if supported < 3 {
                radius *= 0.55;
                if supported < 2 {
                    supported_ok = false;
                }
            }
        }
        surf.last_idx = idx;
        surf.supported_ok = supported_ok;
        surf.radius = radius;
        if supported_ok {
            let cx = hit_pos[0] + hit_n[0] * 0.65;
            let cy = hit_pos[1] + hit_n[1] * 0.65;
            let cz = hit_pos[2] + hit_n[2] * 0.65;
            let rx = [u[0] * radius, u[1] * radius, u[2] * radius];
            let ry = [v[0] * radius, v[1] * radius, v[2] * radius];
            let c0 = [cx - rx[0] - ry[0], cy - rx[1] - ry[1], cz - rx[2] - ry[2]];
            let c1 = [cx + rx[0] - ry[0], cy + rx[1] - ry[1], cz + rx[2] - ry[2]];
            let c2 = [cx + rx[0] + ry[0], cy + rx[1] + ry[1], cz + rx[2] + ry[2]];
            let c3 = [cx - rx[0] + ry[0], cy - rx[1] + ry[1], cz - rx[2] + ry[2]];
            let col = [surf.lit[0], surf.lit[1], surf.lit[2], alpha];
            let kind = (8u32 << 24) | (tex_id & 0x00FF_FFFF);
            let mk = |pos: [f32; 3], uv: [f32; 2]| FxVertex {
                pos,
                uv,
                uv1: uv,
                color: col,
                params: [if is_blood { 1.0 } else { 0.0 }, 1.0, 0.0, 0.0],
                kind,
            };
            let v0 = mk(c0, [0.0, 1.0]);
            let v1 = mk(c1, [1.0, 1.0]);
            let v2 = mk(c2, [1.0, 0.0]);
            let v3 = mk(c3, [0.0, 0.0]);
            surf.verts = [v0, v1, v2, v0, v2, v3];
        }
    };

    let emit_cached_surface = |surf: &mut ResolvedDecalSurface,
                               idx: u32,
                               base_radius: f32,
                               rot_rad: f32,
                               alpha: f32,
                               is_blood: bool,
                               check_edges: bool,
                               tex_id: u32,
                               out: &mut Vec<FxVertex>| {
        if tex_id == 0 || alpha <= 0.01 {
            return;
        }
        let hit_pos = surf.hit_pos;
        let hit_n = surf.hit_n;
        // Frustum & distance cull (back-facing or >1800 HU away)
        let to_cam = [
            cam_pos[0] - hit_pos[0],
            cam_pos[1] - hit_pos[1],
            cam_pos[2] - hit_pos[2],
        ];
        let d2 = to_cam[0] * to_cam[0] + to_cam[1] * to_cam[1] + to_cam[2] * to_cam[2];
        if d2 > 1800.0 * 1800.0 || d2 < 4.0 {
            return;
        }
        if to_cam[0] * hit_n[0] + to_cam[1] * hit_n[1] + to_cam[2] * hit_n[2] < -4.0 {
            return;
        }
        let fwd_dot =
            (-to_cam[0]) * cam_fwd[0] + (-to_cam[1]) * cam_fwd[1] + (-to_cam[2]) * cam_fwd[2];
        if fwd_dot < -base_radius * 1.5 {
            return;
        }

        finalize_surface_quad(surf, idx, base_radius, rot_rad, alpha, is_blood, check_edges, tex_id);
        if surf.supported_ok {
            out.extend_from_slice(&surf.verts);
        }
    };

    let resolve_scorch = |ex: &demforge::timeline::ExplosionEvent, idx: u32| -> Option<ResolvedDecalSurface> {
        let nlen = (ex.normal[0] * ex.normal[0]
            + ex.normal[1] * ex.normal[1]
            + ex.normal[2] * ex.normal[2])
            .sqrt();
        let dir = if ex.kind() == ExplosionKind::Wall && nlen > 0.5 {
            [-ex.normal[0] / nlen, -ex.normal[1] / nlen, -ex.normal[2] / nlen]
        } else {
            [0.0, 0.0, -1.0]
        };
        let p_a = [
            ex.pos[0] - dir[0] * 6.0,
            ex.pos[1] - dir[1] * 6.0,
            ex.pos[2] - dir[2] * 6.0,
        ];
        let p_b = [
            ex.pos[0] + dir[0] * 42.0,
            ex.pos[1] + dir[1] * 42.0,
            ex.pos[2] + dir[2] * 42.0,
        ];
        let hit_opt = if let Some((frac, hn)) = bsp_tree.trace_brush_ray(p_a, p_b) {
            if frac > 0.01 && frac < 0.99 {
                let hlen = (hn[0] * hn[0] + hn[1] * hn[1] + hn[2] * hn[2]).sqrt();
                if hlen > 0.5 {
                    Some((
                        [
                            p_a[0] + (p_b[0] - p_a[0]) * frac,
                            p_a[1] + (p_b[1] - p_a[1]) * frac,
                            p_a[2] + (p_b[2] - p_a[2]) * frac,
                        ],
                        [hn[0] / hlen, hn[1] / hlen, hn[2] / hlen],
                        true,
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        } else if ex.kind() == ExplosionKind::Wall && nlen > 0.5 {
            let hn = [ex.normal[0] / nlen, ex.normal[1] / nlen, ex.normal[2] / nlen];
            Some((
                [
                    ex.pos[0] + hn[0] * 2.2,
                    ex.pos[1] + hn[1] * 2.2,
                    ex.pos[2] + hn[2] * 2.2,
                ],
                hn,
                false,
            ))
        } else {
            None
        };
        hit_opt.map(|(hit_p, hit_n, is_brush)| {
            let mut surf = build_surface(hit_p, hit_n, is_brush);
            let h = ((ex.tick as u32).wrapping_mul(2654435761) ^ idx) as f32;
            let rot = (h * 0.001).rem_euclid(std::f32::consts::TAU);
            let base_r = if surf.is_brush { 42.0 } else { 32.0 };
            finalize_surface_quad(
                &mut surf,
                idx,
                base_r * ex.radius_scale.clamp(0.5, 1.3),
                rot,
                0.56,
                false,
                is_brush,
                scorch_tex,
            );
            surf
        })
    };

    let resolve_blood = |be: &demforge::timeline::BloodEvent, idx: u32| -> Option<ResolvedDecalSurface> {
        let nlen = (be.normal[0] * be.normal[0]
            + be.normal[1] * be.normal[1]
            + be.normal[2] * be.normal[2])
            .sqrt();
        let mut best: Option<([f32; 3], [f32; 3], f32)> = None;
        if nlen > 0.25 {
            // Valve `tf_player.cpp:10861`: `TE_TFBlood(..., -vecDir, ...)` encodes
            // `m_vecNormal = -vecDir`, so exit-spray blood decals trace along `-d`.
            // Start at `be.pos` with `frac > 0.02` so floor-level blast self-damage blood
            // (which never calls `TraceBleed` in TF2) doesn't paint phantom puddles.
            let d = [-be.normal[0] / nlen, -be.normal[1] / nlen, -be.normal[2] / nlen];
            let pa = be.pos;
            let pb = [
                be.pos[0] + d[0] * 128.0,
                be.pos[1] + d[1] * 128.0,
                be.pos[2] + d[2] * 128.0,
            ];
            if let Some((frac, hn)) = bsp_tree.trace_brush_ray(pa, pb) {
                if frac > 0.02 && frac < 0.99 {
                    let hlen = (hn[0] * hn[0] + hn[1] * hn[1] + hn[2] * hn[2]).sqrt();
                    if hlen > 0.5 {
                        best = Some((
                            [
                                pa[0] + (pb[0] - pa[0]) * frac,
                                pa[1] + (pb[1] - pa[1]) * frac,
                                pa[2] + (pb[2] - pa[2]) * frac,
                            ],
                            [hn[0] / hlen, hn[1] / hlen, hn[2] / hlen],
                            frac,
                        ));
                    }
                }
            }
        }
        if best.is_none() && nlen <= 0.25 {
            let pa = [be.pos[0], be.pos[1], be.pos[2] + 6.0];
            let pb = [be.pos[0], be.pos[1], be.pos[2] - 122.0];
            if let Some((frac, hn)) = bsp_tree.trace_brush_ray(pa, pb) {
                if frac > 0.001 && frac < 0.99 {
                    let hlen = (hn[0] * hn[0] + hn[1] * hn[1] + hn[2] * hn[2]).sqrt();
                    if hlen > 0.5 {
                        best = Some((
                            [
                                pa[0] + (pb[0] - pa[0]) * frac,
                                pa[1] + (pb[1] - pa[1]) * frac,
                                pa[2] + (pb[2] - pa[2]) * frac,
                            ],
                            [hn[0] / hlen, hn[1] / hlen, hn[2] / hlen],
                            frac,
                        ));
                    }
                }
            }
        }
        best.map(|(hit_p, hit_n, _)| {
            let mut surf = build_surface(hit_p, hit_n, true);
            let h = (be.tick as u32)
                .wrapping_mul(2654435761)
                .wrapping_add((be.entity_id as u32) * 97 + idx);
            let mut tex_id = decal_tex_ids[(h & 3) as usize];
            if tex_id == 0 {
                tex_id = decal_tex_ids[0..4]
                    .iter()
                    .copied()
                    .find(|&t| t != 0)
                    .unwrap_or(0);
            }
            let rot = ((h >> 4) as f32 * 0.017).rem_euclid(std::f32::consts::TAU);
            let rad = 16.0 + ((h >> 8) & 15) as f32 * 0.55;
            if tex_id != 0 {
                finalize_surface_quad(&mut surf, idx, rad, rot, 0.88, true, true, tex_id);
            }
            surf
        })
    };

    // Pre-gather uncached in-range front-hemisphere decals and batch-resolve them in parallel
    // on `frame_pool` so jumping into a heavy firefight (highlights!) incurs minimal Frame-1 cost!
    let scorch_span = if scorch_tex != 0 && !tl.explosions.is_empty() {
        let end_i = tl.explosions.partition_point(|e| e.tick <= cur_tick_i);
        let start_i = tl.explosions[..end_i].partition_point(|e| e.tick < min_tick);
        let slice = &tl.explosions[start_i..end_i];
        let skip = slice.len().saturating_sub(64);
        Some((start_i + skip, end_i))
    } else {
        None
    };
    let blood_span = if has_blood && !tl.blood_events.is_empty() {
        let end_i = tl.blood_events.partition_point(|e| e.tick <= cur_tick_i);
        let start_i = tl.blood_events[..end_i].partition_point(|e| e.tick < min_tick);
        let slice = &tl.blood_events[start_i..end_i];
        let skip = slice.len().saturating_sub(96);
        Some((start_i + skip, end_i))
    } else {
        None
    };

    // `(is_blood, global_idx, rel_idx)`
    let mut cold_jobs: Vec<(bool, usize, u32)> = Vec::new();
    if let Some((base_global, end_i)) = scorch_span {
        for (idx, ex) in tl.explosions[base_global..end_i].iter().enumerate() {
            if matches!(ex.kind(), ExplosionKind::Jumper | ExplosionKind::Sapper) {
                continue;
            }
            let global_i = base_global + idx;
            if cache.scorch.contains_key(&global_i) {
                continue;
            }
            let dx = ex.pos[0] - cam_pos[0];
            let dy = ex.pos[1] - cam_pos[1];
            let dz = ex.pos[2] - cam_pos[2];
            if dx * dx + dy * dy + dz * dz > 1860.0 * 1860.0 {
                continue;
            }
            // Conservative behind-camera cull (scorch ray <= 42 HU, radius <= 55 HU)
            if dx * cam_fwd[0] + dy * cam_fwd[1] + dz * cam_fwd[2] < -160.0 {
                continue;
            }
            cold_jobs.push((false, global_i, idx as u32));
        }
    }
    if let Some((base_global, end_i)) = blood_span {
        for (idx, be) in tl.blood_events[base_global..end_i].iter().enumerate() {
            let global_i = base_global + idx;
            if cache.blood.contains_key(&global_i) {
                continue;
            }
            let dx = be.pos[0] - cam_pos[0];
            let dy = be.pos[1] - cam_pos[1];
            let dz = be.pos[2] - cam_pos[2];
            if dx * dx + dy * dy + dz * dz > 1910.0 * 1910.0 {
                continue;
            }
            // Conservative behind-camera cull (blood ray <= 128 HU, radius <= 25 HU)
            if dx * cam_fwd[0] + dy * cam_fwd[1] + dz * cam_fwd[2] < -200.0 {
                continue;
            }
            cold_jobs.push((true, global_i, idx as u32));
        }
    }
    if cold_jobs.len() >= 6 {
        let mut results: Vec<Option<ResolvedDecalSurface>> = vec![None; cold_jobs.len()];
        let next = AtomicUsize::new(0);
        let jobs_ref = &cold_jobs;
        let out_ptr = SyncMutPtr(results.as_mut_ptr());
        let n_helpers = ((cold_jobs.len() + 3) / 4).min(7);
        frame_pool.scope_run(n_helpers, || loop {
            let ji = next.fetch_add(1, Ordering::Relaxed);
            if ji >= jobs_ref.len() {
                break;
            }
            let (is_blood, global_i, rel_idx) = jobs_ref[ji];
            let res = if is_blood {
                resolve_blood(&tl.blood_events[global_i], rel_idx)
            } else {
                resolve_scorch(&tl.explosions[global_i], rel_idx)
            };
            // SAFETY: `ji` is unique across threads and `< results.len()`.
            unsafe {
                *out_ptr.get_mut(ji) = res;
            }
        });
        for ((is_blood, global_i, _), surf_opt) in cold_jobs.into_iter().zip(results.into_iter()) {
            if is_blood {
                cache.blood.insert(global_i, surf_opt);
            } else {
                cache.scorch.insert(global_i, surf_opt);
            }
        }
    } else {
        for (is_blood, global_i, rel_idx) in cold_jobs {
            if is_blood {
                let res = resolve_blood(&tl.blood_events[global_i], rel_idx);
                cache.blood.insert(global_i, res);
            } else {
                let res = resolve_scorch(&tl.explosions[global_i], rel_idx);
                cache.scorch.insert(global_i, res);
            }
        }
    }

    // 1. Blast scorch decals (`decals/scorch1`) from recent explosions
    if let Some((base_global, end_i)) = scorch_span {
        for (idx, ex) in tl.explosions[base_global..end_i].iter().enumerate() {
            if matches!(ex.kind(), ExplosionKind::Jumper | ExplosionKind::Sapper) {
                continue;
            }
            let global_i = base_global + idx;
            let Some(Some(surf)) = cache.scorch.get_mut(&global_i) else {
                continue;
            };
            let h = ((ex.tick as u32).wrapping_mul(2654435761) ^ (idx as u32)) as f32;
            let rot = (h * 0.001).rem_euclid(std::f32::consts::TAU);
            let base_r = if surf.is_brush { 42.0 } else { 32.0 };
            let is_brush = surf.is_brush;
            emit_cached_surface(
                surf,
                idx as u32,
                base_r * ex.radius_scale.clamp(0.5, 1.3),
                rot,
                0.56,
                false,
                is_brush,
                scorch_tex,
                out,
            );
        }
    }

    // 2. Projected world blood splatters (`decals/blood1..4`) from `CTETFBlood`
    if let Some((base_global, end_i)) = blood_span {
        for (idx, be) in tl.blood_events[base_global..end_i].iter().enumerate() {
            let global_i = base_global + idx;
            let Some(Some(surf)) = cache.blood.get_mut(&global_i) else {
                continue;
            };
            let h = (be.tick as u32)
                .wrapping_mul(2654435761)
                .wrapping_add((be.entity_id as u32) * 97 + idx as u32);
            let mut tex_id = decal_tex_ids[(h & 3) as usize];
            if tex_id == 0 {
                tex_id = decal_tex_ids[0..4]
                    .iter()
                    .copied()
                    .find(|&t| t != 0)
                    .unwrap_or(0);
            }
            let rot = ((h >> 4) as f32 * 0.017).rem_euclid(std::f32::consts::TAU);
            let rad = 16.0 + ((h >> 8) & 15) as f32 * 0.55;
            emit_cached_surface(surf, idx as u32, rad, rot, 0.88, true, true, tex_id, out);
        }
    }
}

#[inline]
fn emit_map_light_fx(
    bsp_tree: &BspTree,
    cam_pos: [f32; 3],
    cam_fwd: [f32; 3],
    cam_right: [f32; 3],
    cam_up: [f32; 3],
    out: &mut Vec<FxVertex>,
) {
    // 1. Static `point_spotlight` volumetric light cones (clipped to BSP geometry at load time)
    for sp in &bsp_tree.map_spotlights {
        let mid = [
            0.5 * (sp.origin[0] + sp.end[0]),
            0.5 * (sp.origin[1] + sp.end[1]),
            0.5 * (sp.origin[2] + sp.end[2]),
        ];
        let to_mid = [mid[0] - cam_pos[0], mid[1] - cam_pos[1], mid[2] - cam_pos[2]];
        let d2 = to_mid[0] * to_mid[0] + to_mid[1] * to_mid[1] + to_mid[2] * to_mid[2];
        if d2 > 2200.0 * 2200.0 || d2 < 16.0 {
            continue;
        }
        let dist = d2.sqrt();
        let inv_d = 1.0 / dist;
        let to_mid_n = [to_mid[0] * inv_d, to_mid[1] * inv_d, to_mid[2] * inv_d];
        if to_mid_n[0] * cam_fwd[0] + to_mid_n[1] * cam_fwd[1] + to_mid_n[2] * cam_fwd[2] < -0.25 {
            continue;
        }
        // Valve `point_spotlight` softens when viewed nearly end-on to avoid billboard edge pop
        let axis_dot = (to_mid_n[0] * sp.dir[0] + to_mid_n[1] * sp.dir[1] + to_mid_n[2] * sp.dir[2]).abs();
        let angle_fade = (1.0 - ((axis_dot - 0.80) / 0.20).clamp(0.0, 1.0)).max(0.15);
        let dist_fade = (1.0 - ((dist - 1200.0) / 1000.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let near_fade = ((dist - 24.0) / 48.0).clamp(0.0, 1.0);
        let alpha = sp.alpha * 0.042 * angle_fade * dist_fade * near_fade;
        if alpha <= 0.003 {
            continue;
        }
        let col = [sp.color[0], sp.color[1], sp.color[2], alpha];
        push_fx_ribbon(
            &[sp.origin, sp.end],
            sp.width * 0.30,
            sp.width * 0.85,
            cam_pos,
            col,
            6,
            out,
        );

        // Exact Valve `CPointSpotlight::SpotlightCreate` (`SetHaloTexture("sprites/light_glow03.vmt")`,
        // `SetHaloScale(60)`) + `CViewRenderBeams::DrawBeamWithHalo` (`view_beams.cpp:1798-1865`):
        // draws a directional bulb halo at `sp.origin` when viewed from the spotlight's front hemisphere!
        let to_cam = [
            cam_pos[0] - sp.origin[0],
            cam_pos[1] - sp.origin[1],
            cam_pos[2] - sp.origin[2],
        ];
        let h_d2 = to_cam[0] * to_cam[0] + to_cam[1] * to_cam[1] + to_cam[2] * to_cam[2];
        if h_d2 > 20.0 * 20.0 && h_d2 < 2400.0 * 2400.0 {
            let h_dist = h_d2.sqrt();
            let inv_hd = 1.0 / h_dist;
            let local_dir = [to_cam[0] * inv_hd, to_cam[1] * inv_hd, to_cam[2] * inv_hd];
            let dotpr = local_dir[0] * sp.dir[0] + local_dir[1] * sp.dir[1] + local_dir[2] * sp.dir[2];
            let view_dot = -(local_dir[0] * cam_fwd[0] + local_dir[1] * cam_fwd[1] + local_dir[2] * cam_fwd[2]);
            if dotpr > 0.02 && view_dot > 0.15 {
                let probe = [
                    sp.origin[0] + sp.dir[0] * 2.0,
                    sp.origin[1] + sp.dir[1] * 2.0,
                    sp.origin[2] + sp.dir[2] * 2.0,
                ];
                if bsp_tree.trace_brush_los(cam_pos, probe) {
                    let fade = (dotpr * 2.0).clamp(0.0, 1.0);
                    let color_fade = fade * fade;
                    let proj = (to_cam[0] * sp.dir[0] + to_cam[1] * sp.dir[1] + to_cam[2] * sp.dir[2]).max(0.0);
                    let px = to_cam[0] - sp.dir[0] * proj;
                    let py = to_cam[1] - sp.dir[1] * proj;
                    let pz = to_cam[2] - sp.dir[2] * proj;
                    let dist_to_line = (px * px + py * py + pz * pz).sqrt();
                    let dist_thresh = sp.width * 4.0;
                    let axis_boost = if dist_to_line < dist_thresh {
                        let span = (dist_thresh - sp.width * 0.5).max(1.0);
                        1.0 + ((dist_thresh - dist_to_line) / span).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let h_dist_fade = (1.0 - ((h_dist - 1400.0) / 1000.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let h_near_fade = ((h_dist - 20.0) / 48.0).clamp(0.0, 1.0);
                    let h_gain = 1.10 * sp.alpha * color_fade * h_dist_fade * h_near_fade;
                    if h_gain > 0.004 {
                        // Valve's `SetHaloScale(60)` stays generous even for narrow spotlight cones
                        // (e.g. `cp_hadal` submarine headlights `width=30`), scaling 1x..2x on-axis!
                        let halo_rad = (36.0
                            * (0.75 + 0.25 * (sp.width / 96.0).clamp(0.4, 1.3))
                            * (0.78 + 0.34 * axis_boost))
                            .clamp(26.0, 68.0);
                        let nudged = [
                            sp.origin[0] + local_dir[0] * 5.0,
                            sp.origin[1] + local_dir[1] * 5.0,
                            sp.origin[2] + local_dir[2] * 5.0,
                        ];
                        // `sp.color` is already linearized by `parse_rgb255` in `bsp.rs`!
                        let h_col = [
                            sp.color[0].max(0.0) * h_gain,
                            sp.color[1].max(0.0) * h_gain,
                            sp.color[2].max(0.0) * h_gain,
                            0.0,
                        ];
                        push_fx_billboard(nudged, halo_rad, cam_right, cam_up, h_col, 0, out);
                    }
                }
            }
        }
    }

    // 2. Static `env_sprite` (worldglow/additive) & `env_lightglow` lamp halos
    for g in &bsp_tree.map_light_glows {
        let to_g = [
            g.origin[0] - cam_pos[0],
            g.origin[1] - cam_pos[1],
            g.origin[2] - cam_pos[2],
        ];
        let d2 = to_g[0] * to_g[0] + to_g[1] * to_g[1] + to_g[2] * to_g[2];
        if d2 > g.outer_max_dist * g.outer_max_dist || d2 < 20.0 * 20.0 {
            continue;
        }
        let dist = d2.sqrt();
        let inv_d = 1.0 / dist;
        let to_n = [to_g[0] * inv_d, to_g[1] * inv_d, to_g[2] * inv_d];
        if to_n[0] * cam_fwd[0] + to_n[1] * cam_fwd[1] + to_n[2] * cam_fwd[2] < 0.15 {
            continue;
        }
        if !bsp_tree.trace_brush_los(cam_pos, g.origin) {
            continue;
        }
        let dist_fade = if dist <= g.max_dist {
            1.0
        } else {
            let span = (g.outer_max_dist - g.max_dist).max(1.0);
            (1.0 - (dist - g.max_dist) / span).clamp(0.0, 1.0)
        };
        let near_fade = ((dist - 20.0) / 48.0).clamp(0.0, 1.0);
        let gain = 0.26 * dist_fade * near_fade;
        if gain <= 0.004 {
            continue;
        }
        // Nudge 4 HU toward camera so wall-mounted lamp fixtures don't Z-clip the halo center
        let nudged = [
            g.origin[0] - to_n[0] * 4.0,
            g.origin[1] - to_n[1] * 4.0,
            g.origin[2] - to_n[2] * 4.0,
        ];
        let col = [g.color[0] * gain, g.color[1] * gain, g.color[2] * gain, 0.0];
        push_fx_billboard(nudged, g.radius, cam_right, cam_up, col, 0, out);
    }
}

fn push_fx_billboard(
    center: [f32; 3],
    radius: f32,
    cam_right: [f32; 3],
    cam_up: [f32; 3],
    color: [f32; 4],
    kind: u32,
    out: &mut Vec<FxVertex>,
) {
    let rx = cam_right[0] * radius;
    let ry = cam_right[1] * radius;
    let rz = cam_right[2] * radius;
    let ux = cam_up[0] * radius;
    let uy = cam_up[1] * radius;
    let uz = cam_up[2] * radius;

    let v0 = FxVertex::legacy(
        [center[0] - rx - ux, center[1] - ry - uy, center[2] - rz - uz],
        [-1.0, -1.0],
        color,
        kind,
    );
    let v1 = FxVertex::legacy(
        [center[0] + rx - ux, center[1] + ry - uy, center[2] + rz - uz],
        [1.0, -1.0],
        color,
        kind,
    );
    let v2 = FxVertex::legacy(
        [center[0] + rx + ux, center[1] + ry + uy, center[2] + rz + uz],
        [1.0, 1.0],
        color,
        kind,
    );
    let v3 = FxVertex::legacy(
        [center[0] - rx + ux, center[1] - ry + uy, center[2] - rz + uz],
        [-1.0, 1.0],
        color,
        kind,
    );
    out.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
}

fn push_fx_ribbon(
    pts: &[[f32; 3]],
    w_start: f32,
    w_end: f32,
    cam_pos: [f32; 3],
    color: [f32; 4],
    kind: u32,
    out: &mut Vec<FxVertex>,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let inv_n = 1.0 / (n - 1) as f32;
    let mut prev_l = [0.0f32; 3];
    let mut prev_r = [0.0f32; 3];
    let mut prev_u = 0.0f32;

    for i in 0..n {
        let p = pts[i];
        let u = i as f32 * inv_n;
        let hw = w_start + (w_end - w_start) * u;
        let prev = pts[i.saturating_sub(1)];
        let next = pts[(i + 1).min(n - 1)];
        let tangent = [next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]];
        let to_cam = [cam_pos[0] - p[0], cam_pos[1] - p[1], cam_pos[2] - p[2]];
        let mut side = cross3(tangent, to_cam);
        let sl = len3(side);
        if sl < 1e-4 {
            side = [0.0, 0.0, 1.0];
        } else {
            side = [side[0] / sl, side[1] / sl, side[2] / sl];
        }
        let pl = [p[0] - side[0] * hw, p[1] - side[1] * hw, p[2] - side[2] * hw];
        let pr = [p[0] + side[0] * hw, p[1] + side[1] * hw, p[2] + side[2] * hw];

        if i > 0 {
            let v0 = FxVertex::legacy(prev_l, [prev_u, -1.0], color, kind);
            let v1 = FxVertex::legacy(prev_r, [prev_u,  1.0], color, kind);
            let v2 = FxVertex::legacy(pr,     [u,       1.0], color, kind);
            let v3 = FxVertex::legacy(pl,     [u,      -1.0], color, kind);
            out.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
        }
        prev_l = pl;
        prev_r = pr;
        prev_u = u;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_viewmodel_attachment_preserves_exact_screen_ndc() {
        let cam_pos = [120.0f32, -45.0, 68.0];
        let pitch = -12.0f32;
        let yaw = 37.0f32;
        let aspect = 16.0 / 9.0;
        let world_fov = 75.0f32;
        let vm_fov = 54.0f32;

        let cam_fwd = source_angles_forward(pitch, yaw);
        let mut cam_right = cross3(cam_fwd, [0.0, 0.0, 1.0]);
        let rl = len3(cam_right);
        cam_right = [cam_right[0] / rl, cam_right[1] / rl, cam_right[2] / rl];
        let cam_up = cross3(cam_right, cam_fwd);

        // Simulated POV Medigun nozzle 28 HU forward, 7 HU right, 6 HU down in viewmodel space
        let vm_nozzle = [
            cam_pos[0] + cam_fwd[0] * 28.0 + cam_right[0] * 7.0 - cam_up[0] * 6.0,
            cam_pos[1] + cam_fwd[1] * 28.0 + cam_right[1] * 7.0 - cam_up[1] * 6.0,
            cam_pos[2] + cam_fwd[2] * 28.0 + cam_right[2] * 7.0 - cam_up[2] * 6.0,
        ];
        let world_nozzle = format_viewmodel_attachment_to_world(
            vm_nozzle, cam_pos, cam_fwd, cam_right, cam_up, world_fov, vm_fov,
        );

        let view = Mat4::look_from_source_angles(cam_pos, pitch, yaw);
        let proj = Mat4::perspective_reverse_z_vk(world_fov, aspect, 1.0);
        let vm_proj = Mat4::perspective_reverse_z_vk(vm_fov, aspect, 0.5);
        let project = |vp: Mat4, p: [f32; 3]| -> [f32; 2] {
            let m = vp.0;
            let x = m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0];
            let y = m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1];
            let w = m[0][3] * p[0] + m[1][3] * p[1] + m[2][3] * p[2] + m[3][3];
            [x / w, y / w]
        };

        let ndc_vm = project(vm_proj.mul(view), vm_nozzle);
        let ndc_w = project(proj.mul(view), world_nozzle);
        assert!(
            (ndc_vm[0] - ndc_w[0]).abs() < 1e-4 && (ndc_vm[1] - ndc_w[1]).abs() < 1e-4,
            "expected identical NDC: vm={ndc_vm:?} vs world={ndc_w:?}"
        );
    }
}
