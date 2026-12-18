use demforge::analyzer::{analyze_file, AnalyzerConfig, DemoReport, ScanMode};
use demforge::export::{render_json, write_vdm_dir};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "demforge — zero-copy TF2 (.dem) bitstream parser & highlight analyzer\n\n\
         USAGE:\n  \
           demforge [OPTIONS] <file_or_dir.dem> [...]\n\n\
         OPTIONS:\n  \
           --fast              Event-only scan (skips PacketEntities in O(1); multi-GB/s)\n  \
           --full              Full selective spatial decode (default: airshots, uber drops, flicks)\n  \
           --pov               Only show highlights by the recording player in POV demos\n  \
           --player <SUBSTR>   Filter highlights to attackers matching substring\n  \
           --min-streak <N>    Minimum kills for MultiKill highlights (default: 3)\n  \
           --threads <N>       Worker threads (default: available CPU parallelism)\n  \
           --json <FILE>       Write JSON timeline & highlight index\n  \
           --vdm <DIR>         Write TF2 .vdm auto-jump scripts into directory\n  \
           --top <N>           Max highlights to print per demo (default: 10)\n  \
           --bench             Compact benchmark output only"
    );
}

fn collect_dem_files(inputs: &[String]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for raw in inputs {
        let p = PathBuf::from(raw);
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(&p) {
                let mut entries: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|e| e.extension().and_then(|s| s.to_str()) == Some("dem"))
                    .collect();
                entries.sort();
                out.extend(entries);
            }
        } else {
            out.push(p);
        }
    }
    out
}

fn run_parallel(
    files: &[PathBuf],
    cfg: &AnalyzerConfig,
    num_threads: usize,
) -> Vec<(PathBuf, Result<DemoReport, String>)> {
    if files.len() <= 1 || num_threads <= 1 {
        return files
            .iter()
            .map(|p| (p.clone(), analyze_file(p, cfg).map_err(|e| e.to_string())))
            .collect();
    }

    // LPT scheduling: dispatch largest demos first so a single 75 MB file never
    // sits at the tail end of the batch starving other cores.
    let mut order: Vec<(usize, u64)> = files
        .iter()
        .enumerate()
        .map(|(i, p)| (i, std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)))
        .collect();
    order.sort_by(|a, b| b.1.cmp(&a.1));

    let workers = num_threads.min(files.len());
    let next_idx = AtomicUsize::new(0);
    let mut results: Vec<Option<(PathBuf, Result<DemoReport, String>)>> =
        (0..files.len()).map(|_| None).collect();

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next_ref = &next_idx;
            let order_ref = &order;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let slot = next_ref.fetch_add(1, Ordering::Relaxed);
                    if slot >= order_ref.len() {
                        break;
                    }
                    let i = order_ref[slot].0;
                    let path = &files[i];
                    let res = analyze_file(path, cfg).map_err(|e| e.to_string());
                    local.push((i, path.clone(), res));
                }
                local
            }));
        }
        for h in handles {
            for (i, path, res) in h.join().expect("worker thread panicked") {
                results[i] = Some((path, res));
            }
        }
    });

    results.into_iter().map(|o| o.unwrap()).collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut cfg = AnalyzerConfig::default();
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut json_out: Option<PathBuf> = None;
    let mut vdm_dir: Option<PathBuf> = None;
    let mut top_n: usize = 10;
    let mut bench_only = false;
    let mut inputs = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "--fast" => cfg.mode = ScanMode::FastEvents,
            "--full" => cfg.mode = ScanMode::FullSpatial,
            "--pov" => cfg.pov_only = true,
            "--bench" => bench_only = true,
            "--player" => {
                cfg.player_filter = Some(args.next().unwrap_or_else(|| {
                    eprintln!("--player requires a value");
                    std::process::exit(2);
                }));
            }
            "--min-streak" => {
                cfg.min_streak = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(3);
            }
            "--threads" => {
                threads = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(threads)
                    .max(1);
            }
            "--top" => {
                top_n = args.next().and_then(|s| s.parse().ok()).unwrap_or(10);
            }
            "--json" => {
                json_out = Some(PathBuf::from(args.next().unwrap_or_else(|| {
                    eprintln!("--json requires a file path");
                    std::process::exit(2);
                })));
            }
            "--vdm" => {
                vdm_dir = Some(PathBuf::from(args.next().unwrap_or_else(|| {
                    eprintln!("--vdm requires a directory path");
                    std::process::exit(2);
                })));
            }
            other if other.starts_with('-') => {
                eprintln!("unknown option: {other}");
                print_usage();
                std::process::exit(2);
            }
            path => inputs.push(path.to_string()),
        }
    }

    let files = collect_dem_files(&inputs);
    if files.is_empty() {
        print_usage();
        std::process::exit(1);
    }

    let t0 = Instant::now();
    let outcomes = run_parallel(&files, &cfg, threads);
    let elapsed = t0.elapsed().as_secs_f64();

    let mut reports = Vec::with_capacity(outcomes.len());
    let mut errors = 0usize;
    let mut total_bytes = 0usize;
    let mut total_msgs = 0u64;
    let mut total_kills = 0u32;
    let mut total_ents = 0u64;
    let mut total_props = 0u64;
    let mut total_highlights = 0usize;
    let mut total_clips = 0usize;

    for (path, outcome) in outcomes {
        match outcome {
            Ok(r) => {
                total_bytes += r.file_bytes;
                total_msgs += r.total_net_msgs;
                total_kills += r.total_kills;
                total_ents += r.entities_decoded;
                total_props += r.props_decoded;
                total_highlights += r.highlights.len();
                total_clips += r.clips.len();

                if !bench_only {
                    print_report(&r, top_n);
                }
                reports.push(r);
            }
            Err(e) => {
                errors += 1;
                eprintln!("ERROR {}: {e}", path.display());
            }
        }
    }

    if let Some(json_path) = json_out {
        let content = render_json(&reports);
        if let Err(e) = std::fs::write(&json_path, content) {
            eprintln!("Failed to write JSON {}: {e}", json_path.display());
        } else {
            println!("Wrote JSON timeline -> {}", json_path.display());
        }
    }

    if let Some(dir) = vdm_dir {
        match write_vdm_dir(&reports, &dir) {
            Ok(n) => println!("Wrote {n} .vdm auto-jump scripts -> {}", dir.display()),
            Err(e) => eprintln!("Failed to write VDM dir {}: {e}", dir.display()),
        }
    }

    let mode_label = match cfg.mode {
        ScanMode::FastEvents => "fast-events",
        ScanMode::FullSpatial => "full-spatial",
    };
    let mb = total_bytes as f64 / 1e6;
    let mb_s = mb / elapsed;
    println!(
        "\n[{mode_label} | {}t] {} demos ({:.2} MB) | {} msgs | {} kills | {} ents | {} props | {} highlights ({} clips) in {:.2} ms ({:.2} MB/s / {:.2} GB/s){}",
        threads.min(files.len()),
        reports.len(),
        mb,
        total_msgs,
        total_kills,
        total_ents,
        total_props,
        total_highlights,
        total_clips,
        elapsed * 1e3,
        mb_s,
        mb_s / 1000.0,
        if errors > 0 { format!(" | {errors} ERRORS") } else { String::new() }
    );
}

fn print_report(r: &DemoReport, top_n: usize) {
    let fname = Path::new(&r.path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("?");
    let kind = if r.is_stv { "STV" } else { "POV" };
    println!(
        "=== {fname} [{kind}] map={} dur={:.1}s kills={} highlights={} clips={} ===",
        r.header.map_name,
        r.header.playback_time,
        r.total_kills,
        r.highlights.len(),
        r.clips.len()
    );
    if !r.highlights.is_empty() && top_n > 0 {
        let mut ranked: Vec<_> = r.highlights.iter().collect();
        ranked.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.peak_tick.cmp(&b.peak_tick)));
        for h in ranked.into_iter().take(top_n) {
            let secs = h.peak_tick as f32 * r.tick_interval;
            println!(
                "  [{:16}] score={:3} tick={:6} ({:6.1}s) | {:20} | {} — {}",
                h.kind.as_str(),
                h.score,
                h.peak_tick,
                secs,
                h.attacker,
                h.weapon,
                h.detail
            );
        }
    }
}
