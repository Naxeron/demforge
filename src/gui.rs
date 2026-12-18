//! Compact, translucent `egui` studio overlay for `demforge-view`:
//! - Top bar: map/demo info, camera mode selector, FPS/frame-time telemetry, VSync & panel toggles
//! - Left panel: Highlights (clickable instant jump + .vdm/JSON export), Live Players (click to follow),
//!   and Demo Browser (click any .dem in the folder to load & hot-swap maps live)
//! - Bottom dock: transport controls, playback speed, and interactive timeline track with clip bands,
//!   kill markers, highlight ticks, hover tooltips, and `<1 ms` drag scrubbing

use crate::analyzer::HighlightKind;
use crate::timeline::{DemoTimeline, SampledFrame};
use egui::{Align, Color32, CornerRadius, FontId, Layout, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use std::path::PathBuf;

pub const SPEEDS: &[f64] = &[0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Pov,
    Free,
    Follow,
}

impl CameraMode {
    pub fn label(self) -> &'static str {
        match self {
            CameraMode::Pov => "POV",
            CameraMode::Free => "Free",
            CameraMode::Follow => "Follow",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SideTab {
    Highlights,
    Players,
    Demos,
}

#[derive(Debug, Clone)]
pub struct DemoListItem {
    pub path: PathBuf,
    pub name: String,
    pub size_mb: f32,
}

/// Persistent UI state owned by the viewer.
pub struct GuiState {
    pub visible: bool,
    pub show_sidebar: bool,
    pub active_tab: SideTab,
    pub pov_highlights_only: bool,
    pub demo_list: Vec<DemoListItem>,
    pub current_demo_path: PathBuf,
    pub status_toast: Option<String>,
    pub fps: f64,
    pub frame_ms: f64,
}

/// Actions emitted by UI interactions for the viewer loop to apply cleanly.
#[derive(Default)]
pub struct GuiActions {
    pub seek_tick: Option<f64>,
    pub toggle_play: bool,
    pub set_speed_idx: Option<usize>,
    pub set_cam_mode: Option<CameraMode>,
    pub follow_entity: Option<u8>,
    pub jump_highlight_dir: Option<isize>,
    pub toggle_vsync: bool,
    pub toggle_pov_filter: bool,
    pub export_vdm: bool,
    pub export_json: bool,
    pub load_demo: Option<PathBuf>,
}

/// Apply our crisp dark translucent studio theme once on startup.
pub fn configure_style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgba_unmultiplied(14, 18, 25, 224);
    visuals.panel_fill = Color32::from_rgba_unmultiplied(13, 17, 24, 214);
    visuals.faint_bg_color = Color32::from_rgba_unmultiplied(24, 30, 42, 200);
    visuals.extreme_bg_color = Color32::from_rgba_unmultiplied(9, 12, 17, 235);
    visuals.selection.bg_fill = Color32::from_rgb(228, 122, 36);
    visuals.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.noninteractive.bg_stroke =
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(70, 88, 112, 95));
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgba_unmultiplied(30, 38, 52, 210);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgba_unmultiplied(46, 58, 78, 235);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(228, 122, 36);
    ctx.set_visuals(visuals);
}

#[allow(clippy::too_many_arguments)]
pub fn build_ui(
    root_ui: &mut egui::Ui,
    gui: &mut GuiState,
    timeline: &DemoTimeline,
    sampled: &SampledFrame,
    cur_tick: f64,
    playing: bool,
    speed_idx: usize,
    cam_mode: CameraMode,
    follow_entity: u8,
    vsync: bool,
) -> GuiActions {
    let mut actions = GuiActions::default();
    if !gui.visible {
        return actions;
    }

    // 1. TOP BAR
    egui::Panel::top("top_bar")
        .exact_size(32.0)
        .frame(
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(12, 16, 22, 225))
                .inner_margin(egui::Margin::symmetric(10, 4)),
        )
        .show(root_ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(
                    egui::RichText::new("DEMFORGE")
                        .strong()
                        .color(Color32::from_rgb(245, 146, 46)),
                );
                ui.separator();
                ui.label(
                    egui::RichText::new(&timeline.header.map_name)
                        .strong()
                        .color(Color32::from_rgb(230, 236, 245)),
                );
                let kind_badge = if timeline.is_stv { "STV" } else { "POV" };
                ui.label(
                    egui::RichText::new(format!("[{kind_badge}]"))
                        .small()
                        .color(Color32::from_rgb(140, 175, 220)),
                );
                ui.separator();

                // Camera mode selector
                for (m, key) in [
                    (CameraMode::Pov, "1"),
                    (CameraMode::Free, "2"),
                    (CameraMode::Follow, "3"),
                ] {
                    let selected = cam_mode == m;
                    if ui
                        .selectable_label(selected, format!("{key}: {}", m.label()))
                        .clicked()
                    {
                        actions.set_cam_mode = Some(m);
                    }
                }

                ui.separator();
                if ui
                    .selectable_label(gui.show_sidebar, "Inspector")
                    .clicked()
                {
                    gui.show_sidebar = !gui.show_sidebar;
                }

                let mut vs = vsync;
                if ui.checkbox(&mut vs, "VSync").changed() {
                    actions.toggle_vsync = true;
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new("H: Hide UI | RMB/Tab: Free-look")
                            .small()
                            .color(Color32::from_rgb(130, 145, 165)),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{:.0} FPS ({:.2} ms)",
                            gui.fps, gui.frame_ms
                        ))
                        .monospace()
                        .strong()
                        .color(Color32::from_rgb(110, 232, 165)),
                    );
                });
            });
        });

    // 2. BOTTOM STUDIO TIMELINE DOCK
    egui::Panel::bottom("timeline_dock")
        .exact_size(74.0)
        .frame(
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(12, 16, 22, 228))
                .inner_margin(egui::Margin::symmetric(10, 6)),
        )
        .show(root_ui, |ui| {
            let min_t = timeline.min_tick() as f64;
            let max_t = timeline.max_tick() as f64;
            let span = (max_t - min_t).max(1.0);
            let tick_dt = timeline.tick_interval as f64;

            // Transport controls row
            ui.horizontal(|ui| {
                if ui.button("<< -1s").clicked() {
                    actions.seek_tick = Some((cur_tick - 1.0 / tick_dt).clamp(min_t, max_t));
                }
                if ui.button("< -5t").clicked() {
                    actions.seek_tick = Some((cur_tick - 5.0).clamp(min_t, max_t));
                }
                let play_label = if playing { "Pause" } else { "Play" };
                if ui
                    .add(egui::Button::new(
                        egui::RichText::new(play_label).strong(),
                    ))
                    .clicked()
                {
                    actions.toggle_play = true;
                }
                if ui.button("+5t >").clicked() {
                    actions.seek_tick = Some((cur_tick + 5.0).clamp(min_t, max_t));
                }
                if ui.button("+1s >>").clicked() {
                    actions.seek_tick = Some((cur_tick + 1.0 / tick_dt).clamp(min_t, max_t));
                }

                ui.separator();
                if ui.button("Prev HL (P)").clicked() {
                    actions.jump_highlight_dir = Some(-1);
                }
                if ui.button("Next HL (N)").clicked() {
                    actions.jump_highlight_dir = Some(1);
                }

                ui.separator();
                ui.label(egui::RichText::new("Speed:").small().color(Color32::GRAY));
                for (idx, &sp) in SPEEDS.iter().enumerate() {
                    let label = if sp < 1.0 {
                        format!("{sp:.2}x")
                    } else {
                        format!("{sp:.0}x")
                    };
                    if ui.selectable_label(speed_idx == idx, label).clicked() {
                        actions.set_speed_idx = Some(idx);
                    }
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let cur_s = (cur_tick - min_t).max(0.0) * tick_dt;
                    let tot_s = span * tick_dt;
                    ui.label(
                        egui::RichText::new(format!(
                            "tick {:6}/{:<6}  |  {} / {}",
                            cur_tick as i32,
                            timeline.max_tick(),
                            fmt_time(cur_s),
                            fmt_time(tot_s)
                        ))
                        .monospace()
                        .color(Color32::from_rgb(220, 228, 240)),
                    );
                });
            });

            ui.add_space(4.0);

            // Custom-painted interactive scrubber track
            let desired = Vec2::new(ui.available_width(), 28.0);
            let (rect, resp) = ui.allocate_exact_size(desired, Sense::click_and_drag());
            let painter = ui.painter_at(rect);

            // Track backdrop
            painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(22, 28, 38));

            // Clip windows (shaded amber bands)
            for c in &timeline.clips {
                let x0 = rect.left() + (((c.start_tick as f64 - min_t) / span).clamp(0.0, 1.0) as f32) * rect.width();
                let x1 = rect.left() + (((c.end_tick as f64 - min_t) / span).clamp(0.0, 1.0) as f32) * rect.width();
                let cr = Rect::from_min_max(Pos2::new(x0, rect.top() + 2.0), Pos2::new(x1.max(x0 + 2.0), rect.bottom() - 2.0));
                painter.rect_filled(cr, CornerRadius::same(2), Color32::from_rgba_unmultiplied(245, 166, 35, 42));
            }

            // Progress bar along bottom edge of track
            let frac = ((cur_tick - min_t) / span).clamp(0.0, 1.0) as f32;
            let prog_rect = Rect::from_min_max(
                Pos2::new(rect.left(), rect.bottom() - 5.0),
                Pos2::new(rect.left() + rect.width() * frac, rect.bottom()),
            );
            painter.rect_filled(prog_rect, CornerRadius::same(2), Color32::from_rgb(240, 136, 40));

            // Kill markers (subtle red ticks)
            for k in timeline.kills.iter().take(1500) {
                let kx = rect.left() + (((k.tick as f64 - min_t) / span).clamp(0.0, 1.0) as f32) * rect.width();
                painter.line_segment(
                    [Pos2::new(kx, rect.top() + 10.0), Pos2::new(kx, rect.bottom() - 6.0)],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(220, 72, 64, 105)),
                );
            }

            // Highlight markers (gold = airshot/uber drop, cyan = streaks/flicks/gardens)
            for hl in &timeline.highlights {
                let hx = rect.left() + (((hl.peak_tick as f64 - min_t) / span).clamp(0.0, 1.0) as f32) * rect.width();
                let col = highlight_color(hl.kind);
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(hx - 2.0, rect.top() + 2.0), Pos2::new(hx + 2.0, rect.bottom() - 2.0)),
                    CornerRadius::same(1),
                    col,
                );
            }

            // Crisp white playhead needle
            let px = rect.left() + rect.width() * frac;
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(px - 1.5, rect.top()), Pos2::new(px + 1.5, rect.bottom())),
                CornerRadius::same(1),
                Color32::WHITE,
            );
            painter.rect_stroke(
                rect,
                CornerRadius::same(4),
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(90, 110, 140, 120)),
                StrokeKind::Inside,
            );

            // Scrub interaction
            if resp.clicked() || resp.dragged() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let f = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
                    actions.seek_tick = Some(min_t + f * span);
                }
            }

            // Hover tooltip showing tick/time and nearest highlight
            if let Some(hover) = resp.hover_pos() {
                let hf = ((hover.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
                let h_tick = (min_t + hf * span) as i32;
                let h_secs = (h_tick as f64 - min_t).max(0.0) * tick_dt;
                let near_hl = timeline
                    .highlights
                    .iter()
                    .min_by_key(|h| (h.peak_tick - h_tick).abs())
                    .filter(|h| (h.peak_tick - h_tick).abs() < (span * 0.018).max(120.0) as i32);

                let tip = if let Some(hl) = near_hl {
                    format!(
                        "tick {h_tick} ({})\n[{}] {} — {}",
                        fmt_time(h_secs),
                        hl.kind.as_str(),
                        hl.attacker,
                        hl.detail
                    )
                } else {
                    format!("tick {h_tick} ({})", fmt_time(h_secs))
                };
                resp.on_hover_text(tip);
            }
        });

    // 3. LEFT SIDEBAR (HIGHLIGHTS / PLAYERS / DEMOS)
    if gui.show_sidebar {
        egui::Panel::left("inspector_panel")
            .resizable(true)
            .default_size(300.0)
            .size_range(240.0..=460.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(13, 17, 24, 212))
                    .inner_margin(egui::Margin::same(8)),
            )
            .show(root_ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(
                            gui.active_tab == SideTab::Highlights,
                            format!("Highlights ({})", timeline.highlights.len()),
                        )
                        .clicked()
                    {
                        gui.active_tab = SideTab::Highlights;
                    }
                    let alive_cnt = sampled.players.iter().filter(|p| p.is_alive()).count();
                    if ui
                        .selectable_label(
                            gui.active_tab == SideTab::Players,
                            format!("Players ({alive_cnt})"),
                        )
                        .clicked()
                    {
                        gui.active_tab = SideTab::Players;
                    }
                    if ui
                        .selectable_label(
                            gui.active_tab == SideTab::Demos,
                            format!("Demos ({})", gui.demo_list.len()),
                        )
                        .clicked()
                    {
                        gui.active_tab = SideTab::Demos;
                    }
                });
                ui.separator();

                match gui.active_tab {
                    SideTab::Highlights => {
                        ui.horizontal(|ui| {
                            let mut pov = gui.pov_highlights_only;
                            if ui.checkbox(&mut pov, "POV only").changed() {
                                gui.pov_highlights_only = pov;
                                actions.toggle_pov_filter = true;
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("Export JSON").clicked() {
                                    actions.export_json = true;
                                }
                                if ui.small_button("Export .vdm").clicked() {
                                    actions.export_vdm = true;
                                }
                            });
                        });
                        if let Some(msg) = &gui.status_toast {
                            ui.label(
                                egui::RichText::new(msg)
                                    .small()
                                    .color(Color32::from_rgb(120, 232, 165)),
                            );
                        }
                        ui.add_space(4.0);

                        egui::ScrollArea::vertical().show(ui, |ui| {
                            if timeline.highlights.is_empty() {
                                ui.label(
                                    egui::RichText::new(
                                        "No highlights matched current filter.\nUncheck 'POV only' to see all players.",
                                    )
                                    .weak(),
                                );
                            }
                            for hl in &timeline.highlights {
                                let col = highlight_color(hl.kind);
                                let secs = (hl.peak_tick - timeline.min_tick()).max(0) as f64
                                    * timeline.tick_interval as f64;
                                let frame = egui::Frame::new()
                                    .fill(Color32::from_rgba_unmultiplied(24, 31, 44, 210))
                                    .stroke(Stroke::new(1.0, Color32::from_rgba_unmultiplied(70, 88, 115, 90)))
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(egui::Margin::same(6));
                                let resp = frame
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new(hl.kind.as_str().to_uppercase())
                                                    .font(FontId::proportional(11.0))
                                                    .strong()
                                                    .color(col),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} (t{})",
                                                        fmt_time(secs),
                                                        hl.peak_tick
                                                    ))
                                                    .monospace()
                                                    .small()
                                                    .color(Color32::from_rgb(160, 175, 195)),
                                                );
                                            });
                                        });
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{}  •  {}",
                                                hl.attacker, hl.weapon
                                            ))
                                            .strong()
                                            .color(Color32::from_rgb(232, 238, 248)),
                                        );
                                        ui.label(
                                            egui::RichText::new(&hl.detail)
                                                .small()
                                                .color(Color32::from_rgb(175, 190, 210)),
                                        );
                                    })
                                    .response
                                    .interact(Sense::click());
                                if resp.clicked() {
                                    actions.seek_tick = Some(
                                        (hl.start_tick - 132).max(timeline.min_tick()) as f64,
                                    );
                                }
                                ui.add_space(4.0);
                            }
                        });
                    }
                    SideTab::Players => {
                        ui.label(
                            egui::RichText::new("Click any player to Follow in 3D")
                                .small()
                                .weak(),
                        );
                        ui.add_space(4.0);
                        let mut alive: Vec<_> = sampled.players.iter().filter(|p| p.is_alive()).collect();
                        alive.sort_by_key(|p| (p.team, p.entity_id));
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            for p in alive {
                                let name = timeline
                                    .player_names
                                    .get(p.entity_id as usize)
                                    .filter(|s| !s.is_empty())
                                    .map(|s| s.as_str())
                                    .unwrap_or("Player");
                                let team_col = match p.team {
                                    2 => Color32::from_rgb(235, 86, 74),
                                    3 => Color32::from_rgb(84, 156, 240),
                                    _ => Color32::LIGHT_GRAY,
                                };
                                let cls = class_short(p.class_id);
                                let selected = cam_mode == CameraMode::Follow && follow_entity == p.entity_id;
                                let extra = if p.uber_pct > 0 {
                                    format!("  {cls} | {} HP | {}% UBER", p.health, p.uber_pct)
                                } else if p.is_airborne() {
                                    format!("  {cls} | {} HP | AIR", p.health)
                                } else {
                                    format!("  {cls} | {} HP", p.health)
                                };
                                ui.horizontal(|ui| {
                                    if ui
                                        .selectable_label(
                                            selected,
                                            egui::RichText::new(name).color(team_col).strong(),
                                        )
                                        .clicked()
                                    {
                                        actions.follow_entity = Some(p.entity_id);
                                    }
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            egui::RichText::new(extra)
                                                .small()
                                                .monospace()
                                                .color(Color32::from_rgb(175, 188, 205)),
                                        );
                                    });
                                });
                            }
                        });
                    }
                    SideTab::Demos => {
                        ui.label(
                            egui::RichText::new("Click any .dem to load & hot-swap map")
                                .small()
                                .weak(),
                        );
                        ui.add_space(4.0);
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            for item in &gui.demo_list {
                                let is_cur = item.path == gui.current_demo_path;
                                ui.horizontal(|ui| {
                                    if ui.selectable_label(is_cur, &item.name).clicked() && !is_cur {
                                        actions.load_demo = Some(item.path.clone());
                                    }
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            egui::RichText::new(format!("{:.1} MB", item.size_mb))
                                                .small()
                                                .monospace()
                                                .weak(),
                                        );
                                    });
                                });
                            }
                        });
                    }
                }
            });
    }

    actions
}

fn highlight_color(kind: HighlightKind) -> Color32 {
    match kind {
        HighlightKind::Airshot | HighlightKind::AirHeadshot => Color32::from_rgb(255, 214, 48),
        HighlightKind::UberDrop => Color32::from_rgb(255, 120, 48),
        HighlightKind::MultiKill => Color32::from_rgb(64, 224, 255),
        HighlightKind::FlickHeadshot => Color32::from_rgb(218, 130, 255),
        HighlightKind::MarketGarden => Color32::from_rgb(120, 240, 120),
        HighlightKind::LongRangeDirect => Color32::from_rgb(150, 200, 255),
    }
}

fn class_short(id: u8) -> &'static str {
    match id {
        1 => "Scout",
        2 => "Sniper",
        3 => "Soldier",
        4 => "Demo",
        5 => "Medic",
        6 => "Heavy",
        7 => "Pyro",
        8 => "Spy",
        9 => "Engi",
        _ => "?",
    }
}

fn fmt_time(secs: f64) -> String {
    let total = secs.max(0.0);
    let mins = (total / 60.0).floor() as u32;
    let rem = total - (mins as f64) * 60.0;
    format!("{mins:02}:{rem:04.1}")
}
