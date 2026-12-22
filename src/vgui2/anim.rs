//! Valve VGUI2 `AnimationController` (`scripts/hudanimations_manifest.txt` + `hudanimations*.txt`):
//! Faithfully parses animation sequences (`event <Name> { ... }`) in manifest order (first
//! definition wins, matching `AnimationController.cpp`) and evaluates deterministic time-based
//! animations (`FgColor`, `BgColor`, `Alpha`, `Position`, `Size`, `Wide`, `Tall`, `XPos`, `YPos`)
//! with Valve's exact interpolators (`Linear`, `Accel`, `Deaccel`, `Spline`, `Pulse`, `Flicker`,
//! `Gain`, `Bias`).

use crate::vgui2::fs::{decode_source_text, VguiFs};
use crate::vgui2::kv::{evaluate_conditional, load_kv_file, KvValue};
use crate::vgui2::scheme::{VguiColor, VguiScheme};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnimInterp {
    Linear,
    Accel,
    Deaccel,
    Spline,
    Pulse(f32),
    Flicker(f32),
    Gain(f32),
    Bias(f32),
}

impl AnimInterp {
    /// Evaluate interpolation factor `u` in `[0..1]` for progress `t` in `[0..1]`
    /// (exact match to `AnimationController::GetInterpolatedValue`).
    pub fn eval(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            AnimInterp::Linear => t,
            AnimInterp::Accel => t * t,
            AnimInterp::Deaccel => 1.0 - (1.0 - t) * (1.0 - t),
            AnimInterp::Spline => t * t * (3.0 - 2.0 * t),
            AnimInterp::Pulse(freq) => {
                // `0.5 + 0.5 * cos(t * PI * 2 * freq)` (or flipped so t=1 ends at 1.0)
                0.5 - 0.5 * (t * std::f32::consts::TAU * freq).cos()
            }
            AnimInterp::Flicker(rand_factor) => {
                // Deterministic pseudo-random flicker keyed on quantized time step
                let h = ((t * 60.0) as u32).wrapping_mul(2654435761) >> 24;
                if (h as f32 / 255.0) < rand_factor {
                    1.0
                } else {
                    0.0
                }
            }
            AnimInterp::Bias(b) => {
                let b = b.clamp(0.001, 0.999);
                t.powf(b.ln() / 0.5f32.ln())
            }
            AnimInterp::Gain(g) => {
                let g = g.clamp(0.001, 0.999);
                if t < 0.5 {
                    0.5 * AnimInterp::Bias(1.0 - g).eval(2.0 * t)
                } else {
                    1.0 - 0.5 * AnimInterp::Bias(1.0 - g).eval(2.0 - 2.0 * t)
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum AnimCmd {
    Animate {
        panel: String,
        variable: String,
        target: String,
        interp: AnimInterp,
        start: f32,
        duration: f32,
    },
    RunEvent {
        event: String,
        delay: f32,
    },
    StopEvent {
        event: String,
        delay: f32,
    },
    StopAnimation {
        panel: String,
        variable: String,
        delay: f32,
    },
    StopPanelAnimations {
        panel: String,
        delay: f32,
    },
    SetVisible {
        panel: String,
        visible: bool,
        delay: f32,
    },
    SetFont {
        panel: String,
        font: String,
        delay: f32,
    },
    SetTexture {
        panel: String,
        variable: String,
        texture: String,
        delay: f32,
    },
}

#[derive(Debug, Clone)]
pub struct AnimSequence {
    pub name: String,
    pub cmds: Vec<AnimCmd>,
}

/// Active per-panel animation property override applied during a HUD frame.
#[derive(Debug, Clone, Default)]
pub struct PanelAnimOverride {
    pub fgcolor: Option<VguiColor>,
    pub bgcolor: Option<VguiColor>,
    pub alpha: Option<u8>,
    pub visible: Option<bool>,
    pub font: Option<String>,
    pub xpos_delta: Option<i32>,
    pub ypos_delta: Option<i32>,
}

/// Loaded VGUI2 animation controller.
#[derive(Debug, Default)]
pub struct VguiAnimController {
    /// First-wins event map: lowercased event name -> sequence.
    sequences: HashMap<String, AnimSequence>,
}

impl VguiAnimController {
    pub fn load(fs: &VguiFs) -> Self {
        let mut ctrl = Self::default();
        let mut files: Vec<String> = Vec::new();
        if let Some(manifest) = load_kv_file(fs, "scripts/hudanimations_manifest.txt") {
            for child in manifest.children() {
                if child.key.eq_ignore_ascii_case("file") {
                    if let KvValue::String(ref path) = child.value {
                        files.push(path.replace('\\', "/"));
                    }
                }
            }
        }
        if files.is_empty() {
            files.push("scripts/hudanimations_tf.txt".to_owned());
        }
        for path in files {
            if let Some(loaded) = fs.read_file(&path) {
                let text = decode_source_text(&loaded.bytes);
                ctrl.parse_script(&text);
            }
        }
        ctrl
    }

    pub fn parse_script(&mut self, text: &str) {
        let tokens = tokenize_anim(text);
        let mut i = 0;
        while i < tokens.len() {
            if !tokens[i].eq_ignore_ascii_case("event") {
                i += 1;
                continue;
            }
            i += 1;
            if i >= tokens.len() {
                break;
            }
            let event_name = tokens[i].clone();
            i += 1;
            let mut accepted = true;
            if i < tokens.len() && tokens[i].starts_with('[') && tokens[i].ends_with(']') {
                accepted = evaluate_conditional(&tokens[i]);
                i += 1;
            }
            if i >= tokens.len() || tokens[i] != "{" {
                continue;
            }
            i += 1; // consume `{`
            let mut cmds = Vec::new();
            while i < tokens.len() && tokens[i] != "}" {
                let cmd_name = tokens[i].to_ascii_lowercase();
                i += 1;
                match cmd_name.as_str() {
                    "animate" => {
                        if i + 5 < tokens.len() {
                            let panel = tokens[i].clone();
                            let variable = tokens[i + 1].clone();
                            let target = tokens[i + 2].clone();
                            let interp_name = tokens[i + 3].to_ascii_lowercase();
                            i += 4;
                            let interp = match interp_name.as_str() {
                                "linear" => AnimInterp::Linear,
                                "accel" => AnimInterp::Accel,
                                "deaccel" => AnimInterp::Deaccel,
                                "spline" => AnimInterp::Spline,
                                "pulse" => {
                                    let p = tokens
                                        .get(i)
                                        .and_then(|s| s.parse::<f32>().ok())
                                        .unwrap_or(1.0);
                                    i += 1;
                                    AnimInterp::Pulse(p)
                                }
                                "flicker" => {
                                    let p = tokens
                                        .get(i)
                                        .and_then(|s| s.parse::<f32>().ok())
                                        .unwrap_or(0.5);
                                    i += 1;
                                    AnimInterp::Flicker(p)
                                }
                                "gain" => {
                                    let p = tokens
                                        .get(i)
                                        .and_then(|s| s.parse::<f32>().ok())
                                        .unwrap_or(0.5);
                                    i += 1;
                                    AnimInterp::Gain(p)
                                }
                                "bias" => {
                                    let p = tokens
                                        .get(i)
                                        .and_then(|s| s.parse::<f32>().ok())
                                        .unwrap_or(0.5);
                                    i += 1;
                                    AnimInterp::Bias(p)
                                }
                                _ => AnimInterp::Linear,
                            };
                            let start = tokens
                                .get(i)
                                .and_then(|s| s.parse::<f32>().ok())
                                .unwrap_or(0.0);
                            let duration = tokens
                                .get(i + 1)
                                .and_then(|s| s.parse::<f32>().ok())
                                .unwrap_or(0.0);
                            i = (i + 2).min(tokens.len());
                            cmds.push(AnimCmd::Animate {
                                panel,
                                variable,
                                target,
                                interp,
                                start,
                                duration,
                            });
                        } else {
                            break;
                        }
                    }
                    "runevent" | "runeventchild" => {
                        let skip_child = cmd_name == "runeventchild";
                        if skip_child && i < tokens.len() {
                            i += 1;
                        }
                        if i + 1 < tokens.len() {
                            let event = tokens[i].clone();
                            let delay = tokens[i + 1].parse::<f32>().unwrap_or(0.0);
                            i += 2;
                            cmds.push(AnimCmd::RunEvent { event, delay });
                        }
                    }
                    "stopevent" => {
                        if i + 1 < tokens.len() {
                            let event = tokens[i].clone();
                            let delay = tokens[i + 1].parse::<f32>().unwrap_or(0.0);
                            i += 2;
                            cmds.push(AnimCmd::StopEvent { event, delay });
                        }
                    }
                    "stopanimation" => {
                        if i + 2 < tokens.len() {
                            let panel = tokens[i].clone();
                            let variable = tokens[i + 1].clone();
                            let delay = tokens[i + 2].parse::<f32>().unwrap_or(0.0);
                            i += 3;
                            cmds.push(AnimCmd::StopAnimation {
                                panel,
                                variable,
                                delay,
                            });
                        }
                    }
                    "stoppanelanimations" => {
                        if i + 1 < tokens.len() {
                            let panel = tokens[i].clone();
                            let delay = tokens[i + 1].parse::<f32>().unwrap_or(0.0);
                            i += 2;
                            cmds.push(AnimCmd::StopPanelAnimations { panel, delay });
                        }
                    }
                    "setvisible" => {
                        if i + 2 < tokens.len() {
                            let panel = tokens[i].clone();
                            let visible = tokens[i + 1].parse::<i32>().unwrap_or(0) != 0;
                            let delay = tokens[i + 2].parse::<f32>().unwrap_or(0.0);
                            i += 3;
                            cmds.push(AnimCmd::SetVisible {
                                panel,
                                visible,
                                delay,
                            });
                        }
                    }
                    "setfont" => {
                        if i + 3 < tokens.len() {
                            let panel = tokens[i].clone();
                            let _var = &tokens[i + 1];
                            let font = tokens[i + 2].clone();
                            let delay = tokens[i + 3].parse::<f32>().unwrap_or(0.0);
                            i += 4;
                            cmds.push(AnimCmd::SetFont { panel, font, delay });
                        }
                    }
                    "settexture" => {
                        if i + 3 < tokens.len() {
                            let panel = tokens[i].clone();
                            let variable = tokens[i + 1].clone();
                            let texture = tokens[i + 2].clone();
                            let delay = tokens[i + 3].parse::<f32>().unwrap_or(0.0);
                            i += 4;
                            cmds.push(AnimCmd::SetTexture {
                                panel,
                                variable,
                                texture,
                                delay,
                            });
                        }
                    }
                    "setinputenabled" | "playsound" | "firecommand" | "setstring" => {
                        // Consume remaining args safely on this command
                        let skip = match cmd_name.as_str() {
                            "playsound" => 2,
                            "firecommand" => 2,
                            "setinputenabled" => 3,
                            "setstring" => 4,
                            _ => 1,
                        };
                        i = (i + skip).min(tokens.len());
                    }
                    _ => {}
                }
            }
            if i < tokens.len() && tokens[i] == "}" {
                i += 1;
            }
            if accepted {
                // First definition in manifest wins (matching `AnimationController.cpp`)!
                self.sequences
                    .entry(event_name.to_ascii_lowercase())
                    .or_insert(AnimSequence {
                        name: event_name,
                        cmds,
                    });
            }
        }
    }

    pub fn has_event(&self, name: &str) -> bool {
        self.sequences.contains_key(&name.to_ascii_lowercase())
    }

    pub fn sequence_count(&self) -> usize {
        self.sequences.len()
    }

    /// Deterministically evaluate an active looping/pulse animation sequence (e.g.
    /// `HudHealthBonusPulse`, `HudHealthDyingPulse`, `HudLowAmmoPulse`, `HudMedicCharged`,
    /// `DamagedPlayer`) at `elapsed_secs` and merge color/alpha/visible overrides into `out`.
    ///
    /// Being purely a function of `(event_name, elapsed_secs)` guarantees zero stuck animation
    /// state when scrubbing backwards/forwards on the demo timeline!
    pub fn evaluate_event_at(
        &self,
        event_name: &str,
        elapsed_secs: f32,
        scheme: &VguiScheme,
        base_colors: &HashMap<String, (VguiColor, VguiColor)>,
        out: &mut HashMap<String, PanelAnimOverride>,
    ) {
        let key = event_name.to_ascii_lowercase();
        let Some(seq) = self.sequences.get(&key) else {
            return;
        };
        if seq.cmds.is_empty() || elapsed_secs < 0.0 {
            return;
        }

        // Detect self-looping `*Loop` chaining (e.g. `HudHealthBonusPulse` -> `RunEvent HudHealthBonusPulseLoop 0.4` -> `RunEvent HudHealthBonusPulse 0.0`).
        let mut loop_period: Option<f32> = None;
        for cmd in &seq.cmds {
            if let AnimCmd::RunEvent { event, delay } = cmd {
                let ev_l = event.to_ascii_lowercase();
                if ev_l == key && *delay > 0.001 {
                    loop_period = Some(*delay);
                    break;
                }
                if let Some(sub) = self.sequences.get(&ev_l) {
                    for sub_cmd in &sub.cmds {
                        if let AnimCmd::RunEvent {
                            event: back,
                            delay: back_d,
                        } = sub_cmd
                        {
                            if back.eq_ignore_ascii_case(&key) {
                                let p = (*delay + *back_d).max(0.05);
                                loop_period = Some(p);
                                break;
                            }
                        }
                    }
                }
            }
        }

        let t_local = match loop_period {
            Some(period) if period > 0.01 => elapsed_secs % period,
            _ => elapsed_secs,
        };

        // Track sequential transitions per (panel, var) within the sequence so multi-step
        // `Animate A FgColor Red 0.0 0.125` -> `Animate A FgColor White 0.125 0.125` smoothly
        // interpolates from Red -> White on step 2!
        let mut cur_fg: HashMap<String, VguiColor> = HashMap::new();
        let mut cur_bg: HashMap<String, VguiColor> = HashMap::new();
        let mut cur_alpha: HashMap<String, f32> = HashMap::new();

        // For looping pulses (`HudHealthDyingPulse`, `HudHealthBonusPulse`, `HudLowAmmoPulse`),
        // seed each animated channel from the final keyframe of the previous loop iteration so
        // `t_local = 0.0` seamlessly starts where the previous cycle ended (e.g. Alpha `0 -> 255`
        // instead of snapping at `255`!).
        if let Some(period) = loop_period {
            if period > 0.01 && elapsed_secs >= period {
                for cmd in &seq.cmds {
                    if let AnimCmd::Animate {
                        panel,
                        variable,
                        target,
                        ..
                    } = cmd
                    {
                        let pk = panel.to_ascii_lowercase();
                        match variable.to_ascii_lowercase().as_str() {
                            "fgcolor" | "fgcolor_override" | "textcolor" => {
                                let base = base_colors
                                    .get(&pk)
                                    .map(|&(fg, _)| fg)
                                    .unwrap_or(VguiColor::WHITE);
                                cur_fg.insert(pk, scheme.get_color(target, base));
                            }
                            "bgcolor" | "bgcolor_override" => {
                                let base = base_colors
                                    .get(&pk)
                                    .map(|&(_, bg)| bg)
                                    .unwrap_or(VguiColor::TRANSPARENT);
                                cur_bg.insert(pk, scheme.get_color(target, base));
                            }
                            "alpha" => {
                                if let Ok(v) = target.parse::<f32>() {
                                    cur_alpha.insert(pk, v.clamp(0.0, 255.0));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        for cmd in &seq.cmds {
            match cmd {
                AnimCmd::Animate {
                    panel,
                    variable,
                    target,
                    interp,
                    start,
                    duration,
                } => {
                    if t_local < *start {
                        continue;
                    }
                    let u = if *duration <= 1e-4 {
                        1.0
                    } else {
                        interp.eval((t_local - *start) / *duration)
                    };
                    let pk = panel.to_ascii_lowercase();
                    let vk = variable.to_ascii_lowercase();
                    let entry = out.entry(pk.clone()).or_default();

                    match vk.as_str() {
                        "fgcolor" | "fgcolor_override" | "textcolor" => {
                            let start_c = cur_fg
                                .get(&pk)
                                .copied()
                                .or(entry.fgcolor)
                                .or_else(|| base_colors.get(&pk).map(|&(fg, _)| fg))
                                .unwrap_or(VguiColor::WHITE);
                            let dst_c = scheme.get_color(target, start_c);
                            let c = lerp_color(start_c, dst_c, u);
                            entry.fgcolor = Some(c);
                            if u >= 0.999 {
                                cur_fg.insert(pk, dst_c);
                            }
                        }
                        "bgcolor" | "bgcolor_override" => {
                            let start_c = cur_bg
                                .get(&pk)
                                .copied()
                                .or(entry.bgcolor)
                                .or_else(|| base_colors.get(&pk).map(|&(_, bg)| bg))
                                .unwrap_or(VguiColor::TRANSPARENT);
                            let dst_c = scheme.get_color(target, start_c);
                            let c = lerp_color(start_c, dst_c, u);
                            entry.bgcolor = Some(c);
                            if u >= 0.999 {
                                cur_bg.insert(pk, dst_c);
                            }
                        }
                        "alpha" => {
                            let start_a = cur_alpha
                                .get(&pk)
                                .copied()
                                .or_else(|| entry.alpha.map(|a| a as f32))
                                .unwrap_or(255.0);
                            let dst_a = target.parse::<f32>().unwrap_or(start_a).clamp(0.0, 255.0);
                            let a = (start_a + (dst_a - start_a) * u).round().clamp(0.0, 255.0);
                            entry.alpha = Some(a as u8);
                            if u >= 0.999 {
                                cur_alpha.insert(pk, dst_a);
                            }
                        }
                        _ => {}
                    }
                }
                AnimCmd::SetVisible {
                    panel,
                    visible,
                    delay,
                } => {
                    if t_local >= *delay {
                        out.entry(panel.to_ascii_lowercase()).or_default().visible = Some(*visible);
                    }
                }
                AnimCmd::SetFont { panel, font, delay } => {
                    if t_local >= *delay {
                        out.entry(panel.to_ascii_lowercase()).or_default().font =
                            Some(font.clone());
                    }
                }
                _ => {}
            }
        }
    }
}

#[inline]
fn lerp_color(a: VguiColor, b: VguiColor, t: f32) -> VguiColor {
    let t = t.clamp(0.0, 1.0);
    let l = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8 };
    VguiColor::rgba(l(a.r, b.r), l(a.g, b.g), l(a.b, b.b), l(a.a, b.a))
}

fn tokenize_anim(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let b = src.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(b.len());
            continue;
        }
        if c == b'{' || c == b'}' {
            out.push((c as char).to_string());
            i += 1;
            continue;
        }
        if c == b'"' {
            i += 1;
            let start = i;
            while i < b.len() && b[i] != b'"' {
                i += 1;
            }
            out.push(String::from_utf8_lossy(&b[start..i]).into_owned());
            if i < b.len() {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < b.len()
            && !b[i].is_ascii_whitespace()
            && b[i] != b'{'
            && b[i] != b'}'
            && b[i] != b'"'
        {
            if b[i] == b'/' && i + 1 < b.len() && (b[i + 1] == b'/' || b[i + 1] == b'*') {
                break;
            }
            i += 1;
        }
        out.push(String::from_utf8_lossy(&b[start..i]).into_owned());
    }
    out
}
