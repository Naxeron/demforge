//! Exporters for moviemaking and downstream timeline tooling:
//! - Native TF2 `.vdm` (Valve Demo Manager) auto-jump scripts
//! - Clean dependency-free JSON timeline/index output

use crate::analyzer::{ClipWindow, DemoReport, Highlight};
use crate::browser::SequenceClip;
use std::fmt::Write;
use std::path::Path;

/// Render a native TF2 `.vdm` file that skips straight between detected highlight clips.
///
/// Place `<demo_stem>.vdm` next to `<demo_stem>.dem` and run `playdemo <demo_stem>` in TF2;
/// the engine automatically executes the skip/spectate actions!
pub fn render_vdm(report: &DemoReport) -> String {
    let mut out = String::from("demoactions\n{\n");
    let mut idx = 1usize;

    if let Some(first) = report.clips.first() {
        if first.start_tick > 66 {
            let _ = writeln!(
                out,
                "\t\"{idx}\"\n\t{{\n\t\tfactory \"SkipAhead\"\n\t\tname \"skip_intro\"\n\t\tstarttick \"32\"\n\t\tskiptotick \"{}\"\n\t}}",
                first.start_tick
            );
            idx += 1;
        }
    }

    for (i, clip) in report.clips.iter().enumerate() {
        if report.is_stv && clip.attacker_userid != 0 {
            let _ = writeln!(
                out,
                "\t\"{idx}\"\n\t{{\n\t\tfactory \"PlayCommands\"\n\t\tname \"spec_{i}\"\n\t\tstarttick \"{}\"\n\t\tcommands \"spec_player {}\"\n\t}}",
                clip.start_tick,
                clip.attacker_userid
            );
            idx += 1;
        }

        if let Some(next) = report.clips.get(i + 1) {
            if next.start_tick > clip.end_tick + 33 {
                let _ = writeln!(
                    out,
                    "\t\"{idx}\"\n\t{{\n\t\tfactory \"SkipAhead\"\n\t\tname \"skip_{i}\"\n\t\tstarttick \"{}\"\n\t\tskiptotick \"{}\"\n\t}}",
                    clip.end_tick,
                    next.start_tick
                );
                idx += 1;
            }
        } else {
            let _ = writeln!(
                out,
                "\t\"{idx}\"\n\t{{\n\t\tfactory \"PlayCommands\"\n\t\tname \"end_stop\"\n\t\tstarttick \"{}\"\n\t\tcommands \"stopdemo\"\n\t}}",
                clip.end_tick
            );
            idx += 1;
        }
    }

    out.push_str("}\n");
    out
}

/// Write a `.vdm` file for every report that has at least one clip.
pub fn write_vdm_dir(reports: &[DemoReport], out_dir: &Path) -> std::io::Result<usize> {
    std::fs::create_dir_all(out_dir)?;
    let mut written = 0usize;
    for r in reports {
        if r.clips.is_empty() {
            continue;
        }
        let stem = r
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("demo");
        let dest = out_dir.join(format!("{stem}.vdm"));
        std::fs::write(dest, render_vdm(r))?;
        written += 1;
    }
    Ok(written)
}

/// Serialize a list of demo reports into clean, dependency-free JSON suitable
/// for feeding a timeline editor, beat-sync tool, or external 3D viewer.
pub fn render_json(reports: &[DemoReport]) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("{\n  \"demos\": [\n");
    for (di, r) in reports.iter().enumerate() {
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"path\": {},", json_str(&r.path.to_string_lossy()));
        let _ = writeln!(out, "      \"map\": {},", json_str(&r.header.map_name));
        let _ = writeln!(out, "      \"client\": {},", json_str(&r.header.client_name));
        let _ = writeln!(out, "      \"is_stv\": {},", r.is_stv);
        let _ = writeln!(out, "      \"playback_ticks\": {},", r.header.playback_ticks);
        let _ = writeln!(out, "      \"playback_time\": {:.3},", r.header.playback_time);
        let _ = writeln!(out, "      \"tick_interval\": {:.6},", r.tick_interval);
        let _ = writeln!(out, "      \"total_kills\": {},", r.total_kills);
        let _ = writeln!(out, "      \"entities_decoded\": {},", r.entities_decoded);
        let _ = writeln!(out, "      \"props_decoded\": {},", r.props_decoded);

        out.push_str("      \"highlights\": [");
        for (hi, h) in r.highlights.iter().enumerate() {
            if hi > 0 {
                out.push(',');
            }
            out.push('\n');
            write_highlight_json(&mut out, h);
        }
        if !r.highlights.is_empty() {
            out.push_str("\n      ");
        }
        out.push_str("],\n");

        out.push_str("      \"clips\": [");
        for (ci, c) in r.clips.iter().enumerate() {
            if ci > 0 {
                out.push(',');
            }
            out.push('\n');
            write_clip_json(&mut out, c);
        }
        if !r.clips.is_empty() {
            out.push_str("\n      ");
        }
        out.push_str("]\n");

        out.push_str("    }");
        if di + 1 < reports.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    out
}

fn write_highlight_json(out: &mut String, h: &Highlight) {
    let _ = write!(
        out,
        "        {{\"kind\":{},\"score\":{},\"start_tick\":{},\"peak_tick\":{},\"end_tick\":{},\"attacker\":{},\"victim\":{},\"weapon\":{},\"detail\":{}",
        json_str(h.kind.as_str()),
        h.score,
        h.start_tick,
        h.peak_tick,
        h.end_tick,
        json_str(&h.attacker),
        json_str(&h.victim),
        json_str(&h.weapon),
        json_str(&h.detail),
    );
    if let Some(p) = h.attacker_pos {
        let _ = write!(out, ",\"attacker_pos\":[{:.1},{:.1},{:.1}]", p[0], p[1], p[2]);
    }
    if let Some(p) = h.victim_pos {
        let _ = write!(out, ",\"victim_pos\":[{:.1},{:.1},{:.1}]", p[0], p[1], p[2]);
    }
    if let Some(d) = h.distance_hu {
        let _ = write!(out, ",\"distance_hu\":{d:.1}");
    }
    if let Some(t) = h.airtime_ticks {
        let _ = write!(out, ",\"airtime_ticks\":{t}");
    }
    if let Some(f) = h.flick_deg {
        let _ = write!(out, ",\"flick_deg\":{f:.1}");
    }
    if let Some(u) = h.uber_pct {
        let _ = write!(out, ",\"uber_pct\":{u:.1}");
    }
    out.push('}');
}

fn write_clip_json(out: &mut String, c: &ClipWindow) {
    let labels: Vec<String> = c.labels.iter().map(|l| json_str(l)).collect();
    let _ = write!(
        out,
        "        {{\"start_tick\":{},\"peak_tick\":{},\"end_tick\":{},\"score\":{},\"attacker\":{},\"labels\":[{}]}}",
        c.start_tick,
        c.peak_tick,
        c.end_tick,
        c.max_score,
        json_str(&c.attacker),
        labels.join(",")
    );
}

/// Render a custom NLE sequence of clips (for one demo) into a native TF2 `.vdm` script,
/// including `demo_timescale` commands if any clip uses slow-motion or fast-forward speed.
pub fn render_sequence_vdm(clips: &[SequenceClip]) -> String {
    let mut out = String::from("demoactions\n{\n");
    let mut idx = 1usize;

    let mut ordered: Vec<&SequenceClip> = clips.iter().collect();
    ordered.sort_by_key(|c| c.start_tick);

    if let Some(first) = ordered.first() {
        if first.start_tick > 66 {
            let _ = writeln!(
                out,
                "\t\"{idx}\"\n\t{{\n\t\tfactory \"SkipAhead\"\n\t\tname \"skip_intro\"\n\t\tstarttick \"32\"\n\t\tskiptotick \"{}\"\n\t}}",
                first.start_tick
            );
            idx += 1;
        }
    }

    for (i, clip) in ordered.iter().enumerate() {
        if (clip.speed - 1.0).abs() > 0.01 {
            let _ = writeln!(
                out,
                "\t\"{idx}\"\n\t{{\n\t\tfactory \"PlayCommands\"\n\t\tname \"speed_{i}\"\n\t\tstarttick \"{}\"\n\t\tcommands \"demo_timescale {:.2}\"\n\t}}",
                clip.start_tick, clip.speed
            );
            idx += 1;
            let _ = writeln!(
                out,
                "\t\"{idx}\"\n\t{{\n\t\tfactory \"PlayCommands\"\n\t\tname \"speed_reset_{i}\"\n\t\tstarttick \"{}\"\n\t\tcommands \"demo_timescale 1\"\n\t}}",
                clip.end_tick
            );
            idx += 1;
        }

        if let Some(next) = ordered.get(i + 1) {
            if next.start_tick > clip.end_tick + 33 {
                let _ = writeln!(
                    out,
                    "\t\"{idx}\"\n\t{{\n\t\tfactory \"SkipAhead\"\n\t\tname \"skip_{i}\"\n\t\tstarttick \"{}\"\n\t\tskiptotick \"{}\"\n\t}}",
                    clip.end_tick, next.start_tick
                );
                idx += 1;
            }
        } else {
            let _ = writeln!(
                out,
                "\t\"{idx}\"\n\t{{\n\t\tfactory \"PlayCommands\"\n\t\tname \"end_stop\"\n\t\tstarttick \"{}\"\n\t\tcommands \"stopdemo\"\n\t}}",
                clip.end_tick
            );
            idx += 1;
        }
    }

    out.push_str("}\n");
    out
}

/// Serialize a multi-demo NLE Sequence EDL into clean JSON.
pub fn render_sequence_json(clips: &[SequenceClip]) -> String {
    let mut out = String::from("{\n  \"sequence\": [\n");
    for (i, c) in clips.iter().enumerate() {
        let _ = write!(
            out,
            "    {{\"id\":{},\"demo\":{},\"map\":{},\"label\":{},\"start_tick\":{},\"end_tick\":{},\"speed\":{:.2}}}",
            c.id,
            json_str(&c.demo_path.to_string_lossy()),
            json_str(&c.map_name),
            json_str(&c.label),
            c.start_tick,
            c.end_tick,
            c.speed
        );
        if i + 1 < clips.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ]\n}\n");
    out
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
