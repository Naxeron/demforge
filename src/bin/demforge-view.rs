use demforge::analyzer::{analyze_file, AnalyzerConfig, ScanMode};
use demforge::bsp::{load_bsp, BspWorld};
use demforge::export::{render_json, render_vdm};
use demforge::gui::{build_ui, configure_style, CameraMode, DemoListItem, GuiState, SideTab, SPEEDS};
use demforge::math::{source_angles_forward, source_angles_right, Mat4};
use demforge::timeline::{DemoTimeline, SampledFrame};
use demforge::vk_renderer::{EguiDrawData, EntityInstance, HudVertex, VkRenderer};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

struct CliOpts {
    demo_path: PathBuf,
    tf_dir: PathBuf,
    map_override: Option<PathBuf>,
    pov_highlights_only: bool,
    vsync: bool,
    no_gui: bool,
    bench_frames: Option<u64>,
    screenshot: Option<PathBuf>,
    start_tick: Option<i32>,
}

fn parse_cli() -> CliOpts {
    let mut args = std::env::args().skip(1);
    let mut demo_path: Option<PathBuf> = None;
    let mut tf_dir: Option<PathBuf> = None;
    let mut map_override: Option<PathBuf> = None;
    let mut pov_highlights_only = false;
    let mut vsync = false;
    let mut no_gui = false;
    let mut bench_frames: Option<u64> = None;
    let mut screenshot: Option<PathBuf> = None;
    let mut start_tick: Option<i32> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "demforge-view — native Vulkan 1.3 bindless TF2 3D demo studio\n\n\
                     USAGE:\n  \
                       demforge-view [OPTIONS] <demo.dem>\n\n\
                     OPTIONS:\n  \
                       --tf-dir <DIR>         Path to TF2 'tf/' folder (auto-detected if omitted)\n  \
                       --bsp <FILE>           Override .bsp map file path\n  \
                       --pov                  Filter highlight markers to recording POV player\n  \
                       --vsync                Start with FIFO VSync enabled (default: uncapped)\n  \
                       --no-gui               Start with GUI hidden (press H to toggle)\n  \
                       --tick <N>             Start at specific tick\n  \
                       --screenshot <FILE>    Save a rendered PPM screenshot and exit\n  \
                       --bench-frames <N>     Render N frames, print FPS/frame-time telemetry, and exit\n\n\
                     CONTROLS:\n  \
                       H / F1           Toggle full GUI overlay\n  \
                       F2               Toggle left Inspector sidebar\n  \
                       1 / 2 / 3        Camera: POV / Free-Cam / Follow Player\n  \
                       WASD + Space/Q   Fly in Free-Cam (Shift = 3x speed, RMB or Tab = mouse look)\n  \
                       [ / ]            Cycle followed player\n  \
                       Space / K        Play / Pause\n  \
                       Left / Right     Seek +/- 1s (Shift = +/- 5 ticks)\n  \
                       - / =            Playback speed (0.1x .. 8x)\n  \
                       N / P            Jump to Next / Previous highlight (<1 ms)\n  \
                       V                Toggle VSync (IMMEDIATE vs FIFO)\n  \
                       Esc              Release mouse / quit"
                );
                std::process::exit(0);
            }
            "--tf-dir" => tf_dir = args.next().map(PathBuf::from),
            "--bsp" => map_override = args.next().map(PathBuf::from),
            "--pov" => pov_highlights_only = true,
            "--vsync" => vsync = true,
            "--no-gui" => no_gui = true,
            "--bench-frames" => bench_frames = args.next().and_then(|s| s.parse().ok()),
            "--screenshot" => screenshot = args.next().map(PathBuf::from),
            "--tick" => start_tick = args.next().and_then(|s| s.parse().ok()),
            other if !other.starts_with('-') && demo_path.is_none() => {
                demo_path = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let demo_path = demo_path.unwrap_or_else(|| {
        eprintln!("usage: demforge-view [OPTIONS] <demo.dem> (run --help for controls)");
        std::process::exit(1);
    });

    let tf_dir = tf_dir.unwrap_or_else(|| auto_detect_tf_dir(&demo_path));

    CliOpts {
        demo_path,
        tf_dir,
        map_override,
        pov_highlights_only,
        vsync,
        no_gui,
        bench_frames,
        screenshot,
        start_tick,
    }
}

fn auto_detect_tf_dir(demo_path: &Path) -> PathBuf {
    for anc in demo_path.ancestors().skip(1) {
        if anc.join("maps").is_dir() && anc.join("tf2_textures_dir.vpk").exists() {
            return anc.to_path_buf();
        }
        if anc.join("tf").join("maps").is_dir() {
            return anc.join("tf");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let candidates = [
            PathBuf::from(&home).join(".local/share/Steam/steamapps/common/Team Fortress 2/tf"),
            PathBuf::from(&home).join(
                ".var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common/Team Fortress 2/tf",
            ),
            PathBuf::from(&home).join(".steam/steam/steamapps/common/Team Fortress 2/tf"),
        ];
        for c in candidates {
            if c.join("maps").is_dir() {
                return c;
            }
        }
    }
    PathBuf::from(".")
}

fn scan_sibling_demos(demo_path: &Path) -> Vec<DemoListItem> {
    let Some(dir) = demo_path.parent() else {
        return Vec::new();
    };
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut items: Vec<DemoListItem> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("dem") {
                return None;
            }
            let name = p.file_name()?.to_string_lossy().into_owned();
            let size_mb = e.metadata().map(|m| m.len() as f32 / 1e6).unwrap_or(0.0);
            Some(DemoListItem {
                path: p,
                name,
                size_mb,
            })
        })
        .collect();
    items.sort_by(|a, b| a.name.cmp(&b.name));
    items
}

struct ViewerApp {
    tf_dir: PathBuf,
    loaded_map_name: String,
    timeline: DemoTimeline,
    bsp: Option<BspWorld>,
    // IMPORTANT: `renderer` MUST be declared before `window` so Vulkan destroys
    // its swapchain & VkSurfaceKHR BEFORE winit destroys the underlying wl_surface!
    renderer: Option<VkRenderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    window: Option<Arc<Window>>,
    vsync: bool,
    bench_frames: Option<u64>,
    screenshot: Option<PathBuf>,

    gui: GuiState,

    // Playback & timeline state
    cur_tick: f64,
    playing: bool,
    speed_idx: usize,
    highlight_cursor: isize,
    sampled: SampledFrame,

    // Camera state
    cam_mode: CameraMode,
    free_pos: [f32; 3],
    free_pitch: f32,
    free_yaw: f32,
    follow_entity: u8,
    mouse_look_rmb: bool,
    mouse_look_locked: bool,
    keys: HashSet<KeyCode>,

    // Reusable per-frame geometry buffers
    instances: Vec<EntityInstance>,
    hud_verts: Vec<HudVertex>,

    // Frame timing & telemetry
    last_frame: Instant,
    fps_window_start: Instant,
    fps_frames: u32,
    bench_start: Option<Instant>,
    bench_count: u64,
    bench_frame_ms: Vec<f64>,
}

impl ViewerApp {
    fn new(timeline: DemoTimeline, bsp: BspWorld, opts: &CliOpts) -> Self {
        let start_tick = opts
            .start_tick
            .or_else(|| {
                timeline
                    .highlights
                    .first()
                    .map(|h| (h.start_tick - 132).max(timeline.min_tick()))
            })
            .unwrap_or_else(|| timeline.min_tick()) as f64;

        let mut sampled = SampledFrame::default();
        timeline.sample_into(start_tick, &mut sampled);

        let initial_pos = if sampled.pov_origin != [0.0; 3] {
            sampled.pov_origin
        } else {
            [
                (bsp.bounds_min[0] + bsp.bounds_max[0]) * 0.5,
                (bsp.bounds_min[1] + bsp.bounds_max[1]) * 0.5,
                (bsp.bounds_min[2] + bsp.bounds_max[2]) * 0.5 + 256.0,
            ]
        };

        let cam_mode = if timeline.is_stv {
            CameraMode::Free
        } else {
            CameraMode::Pov
        };

        let loaded_map_name = timeline.header.map_name.clone();
        let demo_list = scan_sibling_demos(&opts.demo_path);

        let egui_ctx = egui::Context::default();
        configure_style(&egui_ctx);

        Self {
            tf_dir: opts.tf_dir.clone(),
            loaded_map_name,
            timeline,
            bsp: Some(bsp),
            renderer: None,
            egui_ctx,
            egui_state: None,
            window: None,
            vsync: opts.vsync,
            bench_frames: opts.bench_frames,
            screenshot: opts.screenshot.clone(),
            gui: GuiState {
                visible: !opts.no_gui,
                show_sidebar: true,
                active_tab: SideTab::Highlights,
                pov_highlights_only: opts.pov_highlights_only,
                demo_list,
                current_demo_path: opts.demo_path.clone(),
                status_toast: None,
                fps: 0.0,
                frame_ms: 0.0,
            },
            cur_tick: start_tick,
            playing: true,
            speed_idx: 3, // 1.0x
            highlight_cursor: -1,
            sampled,
            cam_mode,
            free_pos: initial_pos,
            free_pitch: 15.0,
            free_yaw: 0.0,
            follow_entity: 1,
            mouse_look_rmb: false,
            mouse_look_locked: false,
            keys: HashSet::new(),
            instances: Vec::with_capacity(512),
            hud_verts: Vec::new(),
            last_frame: Instant::now(),
            fps_window_start: Instant::now(),
            fps_frames: 0,
            bench_start: None,
            bench_count: 0,
            bench_frame_ms: Vec::with_capacity(opts.bench_frames.unwrap_or(0) as usize),
        }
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

    fn jump_highlight(&mut self, dir: isize) {
        if self.timeline.highlights.is_empty() {
            return;
        }
        let n = self.timeline.highlights.len() as isize;
        let next = if self.highlight_cursor < 0 {
            if dir >= 0 { 0 } else { n - 1 }
        } else {
            (self.highlight_cursor + dir).rem_euclid(n)
        };
        self.highlight_cursor = next;
        let h = &self.timeline.highlights[next as usize];
        self.cur_tick = (h.start_tick - 132).max(self.timeline.min_tick()) as f64;
        self.gui.status_toast = Some(format!(
            "HL {}/{}: [{}] {}",
            next + 1,
            n,
            h.kind.as_str(),
            h.detail
        ));
    }

    fn switch_demo(&mut self, new_path: PathBuf) {
        let t0 = Instant::now();
        let tl = match DemoTimeline::load(&new_path, self.gui.pov_highlights_only) {
            Ok(t) => t,
            Err(e) => {
                self.gui.status_toast = Some(format!("Load error: {e}"));
                return;
            }
        };

        let new_map = tl.header.map_name.clone();
        if new_map != self.loaded_map_name {
            let bsp_path = self.tf_dir.join("maps").join(format!("{new_map}.bsp"));
            match load_bsp(&bsp_path, &self.tf_dir) {
                Ok(new_bsp) => {
                    if let Some(r) = self.renderer.as_mut() {
                        if let Err(e) = r.replace_world(&new_bsp) {
                            self.gui.status_toast = Some(format!("Vulkan upload error: {e}"));
                            return;
                        }
                    }
                    self.loaded_map_name = new_map.clone();
                }
                Err(e) => {
                    self.gui.status_toast = Some(format!("Map '{new_map}' missing: {e}"));
                    return;
                }
            }
        }

        let start_tick = tl
            .highlights
            .first()
            .map(|h| (h.start_tick - 132).max(tl.min_tick()))
            .unwrap_or_else(|| tl.min_tick()) as f64;
        self.timeline = tl;
        self.cur_tick = start_tick;
        self.highlight_cursor = -1;
        self.cam_mode = if self.timeline.is_stv {
            CameraMode::Free
        } else {
            CameraMode::Pov
        };
        self.timeline.sample_into(self.cur_tick, &mut self.sampled);
        if self.sampled.pov_origin != [0.0; 3] {
            self.free_pos = self.sampled.pov_origin;
            self.free_pitch = self.sampled.pov_angles[0];
            self.free_yaw = self.sampled.pov_angles[1];
        }
        self.gui.current_demo_path = new_path;
        self.gui.status_toast = Some(format!(
            "Loaded {new_map} ({} highlights) in {:.0} ms",
            self.timeline.highlights.len(),
            t0.elapsed().as_secs_f64() * 1e3
        ));
    }

    fn export_current_vdm(&mut self) {
        let mut cfg = AnalyzerConfig::default();
        cfg.mode = ScanMode::FullSpatial;
        cfg.pov_only = self.gui.pov_highlights_only;
        match analyze_file(&self.gui.current_demo_path, &cfg) {
            Ok(report) => {
                let dest = self.gui.current_demo_path.with_extension("vdm");
                match std::fs::write(&dest, render_vdm(&report)) {
                    Ok(()) => {
                        self.gui.status_toast = Some(format!(
                            "Exported {}",
                            dest.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Err(e) => self.gui.status_toast = Some(format!("VDM write failed: {e}")),
                }
            }
            Err(e) => self.gui.status_toast = Some(format!("Analyze failed: {e}")),
        }
    }

    fn export_current_json(&mut self) {
        let mut cfg = AnalyzerConfig::default();
        cfg.mode = ScanMode::FullSpatial;
        cfg.pov_only = self.gui.pov_highlights_only;
        match analyze_file(&self.gui.current_demo_path, &cfg) {
            Ok(report) => {
                let dest = self.gui.current_demo_path.with_extension("timeline.json");
                match std::fs::write(&dest, render_json(&[report])) {
                    Ok(()) => {
                        self.gui.status_toast = Some(format!(
                            "Exported {}",
                            dest.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Err(e) => self.gui.status_toast = Some(format!("JSON write failed: {e}")),
                }
            }
            Err(e) => self.gui.status_toast = Some(format!("Analyze failed: {e}")),
        }
    }

    fn update_and_render(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;

        // Advance demo playback smoothly
        let speed = SPEEDS[self.speed_idx];
        if self.playing {
            self.cur_tick += (dt * speed) / self.timeline.tick_interval as f64;
            if self.cur_tick > self.timeline.max_tick() as f64 {
                self.cur_tick = self.timeline.min_tick() as f64;
            }
        }

        // Instant O(log N) sub-tick interpolation
        self.timeline.sample_into(self.cur_tick, &mut self.sampled);

        // Free-Cam flight (when GUI isn't typing into a text box)
        if self.cam_mode == CameraMode::Free && !self.egui_ctx.egui_wants_keyboard_input() {
            let mut move_speed = 650.0f32;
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

        // Run egui layout pass
        let (egui_primitives, egui_textures_delta, screen_points, ppp, actions) = {
            let win = self.window.as_ref().unwrap();
            let egui_state = self.egui_state.as_mut().unwrap();
            let raw_input = egui_state.take_egui_input(win);
            let mut ui_actions = None;
            let full_output = self.egui_ctx.run_ui(raw_input, |ui| {
                ui_actions = Some(build_ui(
                    ui,
                    &mut self.gui,
                    &self.timeline,
                    &self.sampled,
                    self.cur_tick,
                    self.playing,
                    self.speed_idx,
                    self.cam_mode,
                    self.follow_entity,
                    self.vsync,
                ));
            });
            egui_state.handle_platform_output(win, full_output.platform_output);
            let ppp = full_output.pixels_per_point;
            let prims = self.egui_ctx.tessellate(full_output.shapes, ppp);
            let (fb_w, fb_h) = self
                .renderer
                .as_ref()
                .map(|r| r.extent())
                .unwrap_or((1600, 900));
            (
                prims,
                full_output.textures_delta,
                [fb_w as f32 / ppp, fb_h as f32 / ppp],
                ppp,
                ui_actions.unwrap_or_default(),
            )
        };

        // Apply UI actions immediately
        if let Some(t) = actions.seek_tick {
            self.cur_tick = t;
            self.timeline.sample_into(self.cur_tick, &mut self.sampled);
        }
        if actions.toggle_play {
            self.playing = !self.playing;
        }
        if let Some(idx) = actions.set_speed_idx {
            self.speed_idx = idx.min(SPEEDS.len() - 1);
        }
        if let Some(mode) = actions.set_cam_mode {
            if mode == CameraMode::Free && self.cam_mode != CameraMode::Free && self.sampled.pov_origin != [0.0; 3] {
                self.free_pos = self.sampled.pov_origin;
                self.free_pitch = self.sampled.pov_angles[0];
                self.free_yaw = self.sampled.pov_angles[1];
            }
            if mode != CameraMode::Free {
                self.set_cursor_grab(false);
            }
            self.cam_mode = mode;
        }
        if let Some(eid) = actions.follow_entity {
            self.follow_entity = eid;
            self.cam_mode = CameraMode::Follow;
        }
        if let Some(dir) = actions.jump_highlight_dir {
            self.jump_highlight(dir);
            self.timeline.sample_into(self.cur_tick, &mut self.sampled);
        }
        if actions.toggle_vsync {
            self.vsync = !self.vsync;
            if let Some(r) = self.renderer.as_mut() {
                r.set_vsync(self.vsync);
            }
        }
        if actions.toggle_pov_filter {
            let p = self.gui.current_demo_path.clone();
            if let Ok(tl) = DemoTimeline::load(&p, self.gui.pov_highlights_only) {
                self.timeline.highlights = tl.highlights;
                self.timeline.clips = tl.clips;
                self.highlight_cursor = -1;
            }
        }
        if actions.export_vdm {
            self.export_current_vdm();
        }
        if actions.export_json {
            self.export_current_json();
        }
        if let Some(new_demo) = actions.load_demo {
            self.switch_demo(new_demo);
        }

        // Compute active camera
        let (cam_pos, cam_pitch, cam_yaw) = match self.cam_mode {
            CameraMode::Pov => {
                let mut pos = self.sampled.pov_origin;
                if pos == [0.0; 3] {
                    if let Some(p) = self.sampled.players.iter().find(|p| p.is_pov()) {
                        pos = [p.origin[0], p.origin[1], p.origin[2] + 68.0];
                    }
                }
                (pos, self.sampled.pov_angles[0], self.sampled.pov_angles[1])
            }
            CameraMode::Free => (self.free_pos, self.free_pitch, self.free_yaw),
            CameraMode::Follow => {
                if let Some(p) = self
                    .sampled
                    .players
                    .iter()
                    .find(|p| p.entity_id == self.follow_entity && p.is_alive())
                    .or_else(|| self.sampled.players.iter().find(|p| p.is_alive()))
                {
                    self.follow_entity = p.entity_id;
                    let fwd = source_angles_forward(p.pitch * 0.4, p.yaw);
                    let pos = [
                        p.origin[0] - fwd[0] * 135.0,
                        p.origin[1] - fwd[1] * 135.0,
                        p.origin[2] + 82.0 - fwd[2] * 60.0,
                    ];
                    (pos, (p.pitch * 0.4 + 10.0).clamp(-85.0, 85.0), p.yaw)
                } else {
                    (self.free_pos, self.free_pitch, self.free_yaw)
                }
            }
        };

        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        if let Err(e) = renderer.update_egui_textures(&egui_textures_delta) {
            eprintln!("egui texture upload error: {e}");
        }

        let (w, h) = renderer.extent();
        let aspect = w as f32 / h.max(1) as f32;
        let view = Mat4::look_from_source_angles(cam_pos, cam_pitch, cam_yaw);
        let proj = Mat4::perspective_reverse_z_vk(75.0, aspect, 4.0);
        let view_proj = proj.mul(view);

        // Build instanced 3D entities
        self.instances.clear();
        for p in &self.sampled.players {
            if !p.is_alive() {
                continue;
            }
            if self.cam_mode == CameraMode::Pov && p.is_pov() {
                continue;
            }
            let base_col: [f32; 3] = match p.team {
                2 => [0.88, 0.24, 0.20],
                3 => [0.22, 0.50, 0.88],
                _ => [0.75, 0.75, 0.75],
            };
            let airborne = p.is_airborne();
            let uber_ready = p.uber_pct >= 90;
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
            let yaw_rad = p.yaw.to_radians();
            let pitch_rad = p.pitch.to_radians();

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

        for pr in &self.sampled.projectiles {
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

        let egui_draw = if self.gui.visible {
            Some(EguiDrawData {
                primitives: &egui_primitives,
                screen_size_points: screen_points,
                pixels_per_point: ppp,
            })
        } else {
            None
        };

        let draw_t0 = Instant::now();
        if self.bench_frames.is_none() && self.fps_frames >= 1 {
            if let Some(shot_path) = self.screenshot.take() {
                match renderer.draw_and_capture(
                    view_proj,
                    cam_pos,
                    &self.instances,
                    &self.hud_verts,
                    egui_draw.as_ref(),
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
            &self.instances,
            &self.hud_verts,
            egui_draw.as_ref(),
        ) {
            eprintln!("render error: {e}");
            event_loop.exit();
            return;
        }
        let draw_ms = draw_t0.elapsed().as_secs_f64() * 1e3;

        // Benchmark exit mode
        if let Some(target_frames) = self.bench_frames {
            if self.bench_start.is_none() {
                self.bench_start = Some(Instant::now());
            } else {
                self.bench_count += 1;
                self.bench_frame_ms.push(draw_ms);
                if self.bench_count >= target_frames {
                    let total_s = self.bench_start.unwrap().elapsed().as_secs_f64();
                    let fps = self.bench_count as f64 / total_s;
                    self.bench_frame_ms.sort_by(|a, b| a.total_cmp(b));
                    let p50 = self.bench_frame_ms[self.bench_frame_ms.len() / 2];
                    let p99 = self.bench_frame_ms[(self.bench_frame_ms.len() * 99) / 100];
                    self.gui.fps = fps;
                    self.gui.frame_ms = p50;
                    println!(
                        "VULKAN BENCH [{} | {w}x{h} | gui={} | vsync={}]: {} frames in {:.2} ms -> {:.1} FPS (p50={p50:.3} ms, p99={p99:.3} ms)",
                        renderer.gpu_name(),
                        self.gui.visible,
                        renderer.vsync(),
                        self.bench_count,
                        total_s * 1e3,
                        fps
                    );
                    if let Some(shot_path) = self.screenshot.take() {
                        if let Ok((sw, sh, rgba)) = renderer.draw_and_capture(
                            view_proj,
                            cam_pos,
                            &self.instances,
                            &self.hud_verts,
                            egui_draw.as_ref(),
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

        // Update FPS telemetry smoothly (fast initial update after 50ms, then every 250ms)
        self.fps_frames += 1;
        let fps_dt = now.duration_since(self.fps_window_start).as_secs_f64();
        let refresh_window = if self.gui.fps == 0.0 { 0.05 } else { 0.25 };
        if fps_dt >= refresh_window {
            self.gui.fps = self.fps_frames as f64 / fps_dt;
            self.gui.frame_ms = (fps_dt / self.fps_frames as f64) * 1e3;
            if let Some(win) = &self.window {
                win.set_title(&format!(
                    "demforge-view | {} | {:.0} FPS ({:.2} ms)",
                    self.timeline.header.map_name, self.gui.fps, self.gui.frame_ms
                ));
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
        let attrs = WindowAttributes::default()
            .with_title(format!("demforge-view — {}", self.timeline.header.map_name))
            .with_inner_size(LogicalSize::new(1600.0, 900.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("create Wayland/X11 window"),
        );
        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let bsp = self.bsp.take().expect("BSP already consumed");
        let t0 = Instant::now();
        let renderer = VkRenderer::new(&window, &bsp, self.vsync).expect("init Vulkan 1.3 renderer");
        println!(
            "Vulkan 1.3 ready on '{}' ({} textures + {}x{} lightmap uploaded in {:.1} ms)",
            renderer.gpu_name(),
            bsp.textures.len(),
            bsp.lightmap_width,
            bsp.lightmap_height,
            t0.elapsed().as_secs_f64() * 1e3
        );
        self.egui_state = Some(egui_state);
        self.window = Some(window);
        self.renderer = Some(renderer);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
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
                self.mouse_look_rmb = pressed;
                if pressed && self.cam_mode != CameraMode::Free {
                    if self.sampled.pov_origin != [0.0; 3] {
                        self.free_pos = self.sampled.pov_origin;
                        self.free_pitch = self.sampled.pov_angles[0];
                        self.free_yaw = self.sampled.pov_angles[1];
                    }
                    self.cam_mode = CameraMode::Free;
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                if event.state == ElementState::Pressed {
                    self.keys.insert(code);
                    if !event.repeat {
                        match code {
                            KeyCode::Escape => {
                                if self.mouse_look_locked {
                                    self.set_cursor_grab(false);
                                } else {
                                    event_loop.exit();
                                }
                            }
                            KeyCode::KeyH | KeyCode::F1 => {
                                self.gui.visible = !self.gui.visible;
                            }
                            KeyCode::F2 => {
                                self.gui.show_sidebar = !self.gui.show_sidebar;
                            }
                            KeyCode::Digit1 => {
                                self.set_cursor_grab(false);
                                self.cam_mode = CameraMode::Pov;
                            }
                            KeyCode::Digit2 => {
                                if self.cam_mode != CameraMode::Free && self.sampled.pov_origin != [0.0; 3] {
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
                            KeyCode::Tab => {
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
                                self.playing = !self.playing;
                            }
                            KeyCode::KeyK => self.playing = !self.playing,
                            KeyCode::Minus => self.speed_idx = self.speed_idx.saturating_sub(1),
                            KeyCode::Equal => {
                                self.speed_idx = (self.speed_idx + 1).min(SPEEDS.len() - 1);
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
                            _ => {}
                        }
                    }
                    let shift = self.keys.contains(&KeyCode::ShiftLeft)
                        || self.keys.contains(&KeyCode::ShiftRight);
                    let step = if shift {
                        5.0
                    } else {
                        1.0 / self.timeline.tick_interval as f64
                    };
                    match code {
                        KeyCode::ArrowRight => {
                            self.cur_tick = (self.cur_tick + step)
                                .clamp(self.timeline.min_tick() as f64, self.timeline.max_tick() as f64);
                        }
                        KeyCode::ArrowLeft => {
                            self.cur_tick = (self.cur_tick - step)
                                .clamp(self.timeline.min_tick() as f64, self.timeline.max_tick() as f64);
                        }
                        _ => {}
                    }
                } else {
                    self.keys.remove(&code);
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
            if self.cam_mode == CameraMode::Free && (self.mouse_look_rmb || self.mouse_look_locked) {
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
    }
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
    let opts = parse_cli();

    let t0 = Instant::now();
    let timeline = DemoTimeline::load(&opts.demo_path, opts.pov_highlights_only)
        .expect("failed to load demo");
    println!(
        "Loaded demo '{}' ({} ticks, {} highlights) in {:.1} ms",
        timeline.header.map_name,
        timeline.ticks.len(),
        timeline.highlights.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );

    let bsp_path = opts.map_override.clone().unwrap_or_else(|| {
        opts.tf_dir
            .join("maps")
            .join(format!("{}.bsp", timeline.header.map_name))
    });
    let t1 = Instant::now();
    let bsp = load_bsp(&bsp_path, &opts.tf_dir).unwrap_or_else(|e| {
        eprintln!("Failed to load BSP {}: {e}", bsp_path.display());
        std::process::exit(1);
    });
    println!(
        "Loaded BSP '{}' ({} brush faces + {} disps -> {} tris, {} textures, {} missing) in {:.1} ms",
        bsp_path.display(),
        bsp.brush_faces,
        bsp.disp_faces,
        bsp.indices.len() / 3,
        bsp.textures.len(),
        bsp.missing_textures.len(),
        t1.elapsed().as_secs_f64() * 1e3
    );

    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = ViewerApp::new(timeline, bsp, &opts);
    event_loop.run_app(&mut app).expect("run event loop");
}
