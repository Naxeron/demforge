# DemForge Studio Guide (`demforge-view`)

`demforge-view` ([`src/bin/demforge-view.rs`](../src/bin/demforge-view.rs), [`src/gui.rs`](../src/gui.rs)) is a native Vulkan 1.3 NLE-style Team Fortress 2 demo browser, 3D viewer, and fragmovie sequence editor.

---

## Launching & CLI Options

```bash
demforge-view [OPTIONS] [demo.dem | demo_folder/]
```

- Launch with **no arguments** to open the **Welcome Dashboard & Media Pool** in your TF2 demos folder.
- Pass a **directory** to browse that folder directly.
- Pass a **`.dem` file** to open straight into the 3D Program Monitor (jumps to `--tick` if given, otherwise to the first detected highlight minus 2 s, or the demo start).

| Flag | Description |
| :--- | :--- |
| `--tf-dir <DIR>` | Override auto-detected TF2 `tf/` directory. |
| `--bsp <FILE>` | Override `.bsp` map file path. |
| `--pov` | Filter highlights to the recording POV player on startup. |
| `--vsync` | Force VSync ON (`FIFO`). *(Default in interactive mode.)* |
| `--uncapped` | Force VSync OFF (`IMMEDIATE` → `MAILBOX` → `FIFO`). *(Default under `--bench-frames`.)* |
| `--no-gui` | Start in fullscreen 3D monitor mode (hides Studio panels; press `H`, `F1`, or `Esc` to restore). |
| `--tick <N>` | Start playback at tick `<N>` (supports fractional sub-ticks, e.g. `44000.5`). |
| `--cl-interp <SEC>` | Emulate Source `C_BaseEntity::Interpolate` entity interpolation delay in seconds (e.g. `0.015152` or `0.0303`), applying Valve's `TIME_TO_TICKS(cl_interp) + 1 + sim_lead` split clock between POV camera/HUD and remote players/projectiles/props. *(Default: `0`.)* |
| `--hud <MODE>` | VGUI2 HUD profile: `vanilla` *(default)*, `auto`, `off`, or a custom HUD name under `tf/custom/`. |
| `--hud-minmode` | Enable TF2 HUD minimal mode (`cl_hud_minmode 1`). |
| `--match-hud <MODE>` | Top Casual Match HUD bar: `auto` *(default)*, `on`, or `off` (`tf_use_match_hud`). |
| `--width <PX>`, `--height <PX>` | Initial window size in logical pixels (`--screenshot` renders borderless at the exact requested dimensions). |
| `--screenshot <FILE>` | Render and save a binary PPM (`P6`) screenshot to `<FILE>`, then exit. |
| `--bench-frames <N>` | Render `<N>` timed frames (after 1 warmup frame), print FPS + p50/p99 frame/draw timings, and exit. |
| `-h`, `--help` | Print usage and shortcut summary. |

---

## Workspace Overview

### Top Header Bar
- **Left**: `DEMFORGE STUDIO` brand and workspace panel toggles (**Media Pool**, **Inspector**, **Timeline**).
- **Center**: Active map name, `[POV]`/`[STV]` badge, filename, and camera mode buttons (`1: POV`, `2: Free`, `3: Follow`).
- **Right**: **Export** menu, **Full (`H`)** toggle, **VSync / Uncapped** switch, and live FPS + frame-time readout.

### Left Panel (`F2`) — Media Pool & Highlights
- **Media Pool**: Fast header-only directory browser (`1072 B` peek per `.dem`, ~0.02 ms/file) displaying map name, POV/STV type, duration, size, UTC timestamp, client name, and local `.bsp` availability.
  - Quick bookmarks (`TF2 Demos`, `TF2`, `Home`, `.. Up`, `Refresh`), editable path bar, live search filter, and 6 sort modes (`Newest`, `Name`, `Map`, `Length`, `Size`, `Highlights`).
  - **Scan HL**: parallel multi-core highlight scan across every demo in the folder, populating `HL` and kill count badges live.
  - Drag and drop any `.dem` file or folder onto the window at any time to load or browse it.
- **Highlights**: Ranked highlight list for the active demo with `POV only` filter, click-to-seek (`start_tick - 132`), per-highlight `+ Seq`, and `+ All to Seq`.

### Center Panel — Welcome Dashboard & Program Monitor
- **Welcome Dashboard** *(no demo loaded)*: Displays TF2 asset connection status, one-click **Open Latest**, **Scan All Demos for Highlights**, and a recent-demos grid.
- **Program Monitor** *(demo loaded)*: Exact physical-pixel 4× MSAA linear HDR Vulkan viewport with live overlays (all rendered in fullscreen `--no-gui` / `H` mode as well):
  - **TF2 POV HUD** (`POV` mode while alive): competitive crosshair, `player_hurt` hitmarker, draining Health Cross with overheal/low-HP glow, live clip ammo, Medic Übercharge bar, condition banners (`ÜBERCHARGED`, `CRIT BOOSTED`, `ON FIRE`), and authentic 4:3 Sniper scope overlay when zoomed.
  - **3D Floating Damage & Healing Numbers**: Valve `CDamageAccountPanel` head projection with hit-time BSP brush LOS occlusion, Spy stealth suppression, optional rolling-window batching, and color presets (TF2 Red, Yellow, Green).
  - **Live Killfeed**: Top-right 5-entry killfeed using TF2's native `d_images*.vtf` / `dneg_images*.vtf` weapon icons (`scripts/mod_textures.txt`) and cream highlight pills for POV kills/deaths.

### Right Panel (`F3`) — Inspector, Sequence & Players
- **Inspector**:
  - **Clip Properties**: map, demo type, client, duration/ticks, tickrate, world GPU triangle/texture counts, and baked static prop count.
  - **Camera & Monitor**: FOV (`70–110°`, default `90°`), Viewmodel FOV (`54–95°`, default `70°`), Free-Cam fly speed (`200–2200 HU/s`, default `650`), and live toggles for 3D Class Models, POV Viewmodel + Min Viewmodels, Cosmetics/Hats, Player Shadows, Combat FX, HDR Bloom, TF2 HUD, Damage Numbers (+ Batch + color presets), Killfeed, and Player Aim Sightlines.
  - **Cut Range (In / Out)**: Mark In (`I`) / Out (`O`) and add custom clips to the Sequence EDL.
  - **Selected Sequence Clip**: Edit clip label, start/end ticks, playback speed (`0.10×–4.00×`), preview, or delete.
  - **TF2 Assets Directory**: Change and hot-reload your TF2 asset folder live.
- **Sequence (EDL)**: Multi-demo fragmovie cut-list with clip reordering, speed-adjusted total duration, sequential cross-demo **Play Seq**, and `.vdm` / JSON export.
- **Players**: Live RED/BLU roster showing class, HP, Übercharge %, and `AIR` state; click any player to lock the **Follow** camera onto them.

### Bottom Panel (`F4`) — Multi-Track Zoomable Timeline
- Transport bar with frame stepping (`±1 tick`, `±1 s`), jump to start/end, **Prev/Next HL**, **In/Out**, **+ Clip**, quick speed buttons (`0.25×`, `0.50×`, `1×`, `2×`, `4×`), logarithmic zoom slider (`1×–32×`), `Fit`, and `Follow` playhead auto-scroll.
- **4 Synchronized Tracks**:
  - `TIME` — Adaptive time ruler & gridlines.
  - `V1 DEMO` — Active demo clip bar + green In/Out cut-range highlight.
  - `S1 CLIPS` — Amber auto-detected clip windows and bright green clickable Sequence clips.
  - `E1 EVENTS` — Red kill ticks and color-coded highlight pins with hover tooltips.

---

## Camera Modes & Playback Speeds

| Mode | Shortcut | Behavior |
| :--- | :--- | :--- |
| **POV** | `1` | Exact POV eye origin & angles (default for POV demos). Handles `OBS_MODE_IN_EYE` spectated viewmodels, `OBS_MODE_CHASE` BSP-clipped chase camera, and automatic Sniper zoom FOV (`20°`). |
| **Free-Cam** | `2` | Unrestricted 6-DOF fly camera (default for STV demos). Entering Free-Cam from POV or Follow inherits the current camera pose. |
| **Follow** | `3` | Third-person over-the-shoulder chase camera behind the selected living player (`[` / `]` to cycle). |

**Playback Speed Steps**: `0.1×`, `0.25×`, `0.5×`, `1.0×` *(default)*, `2.0×`, `4.0×`, `8.0×`. Keyboard `J`/`-` and `L`/`=` step across the full range; the timeline toolbar provides direct buttons for `0.25×–4×`.

---

## Keyboard & Mouse Controls

*(Shortcuts pause automatically while typing in text fields.)*

### Window & Layout

| Input | Action |
| :--- | :--- |
| `H` / `F1` | Toggle fullscreen 3D monitor (hide/show Studio UI) |
| `F2` / `F3` / `F4` | Toggle Left (Media Pool) / Right (Inspector) / Bottom (Timeline) panels |
| `V` | Toggle VSync (`FIFO`) vs Uncapped (`IMMEDIATE`) |
| `Esc` | Release mouse-look grab, or exit fullscreen monitor back to Studio UI |
| `Ctrl + Q` | Quit |
| Drag & Drop | Drop a `.dem` file to open it, or drop a folder to browse it |

### Camera & Free-Cam

| Input | Action |
| :--- | :--- |
| `1` / `2` / `3` | Switch to POV / Free-Cam / Follow camera |
| `[` / `]` | Cycle Follow camera through living players |
| `Tab` | Toggle cursor-locked Free-Cam mouse look |
| Hold `RMB` + Drag *(in monitor)* | Momentary Free-Cam mouse look |
| `W` / `A` / `S` / `D` | Fly forward / left / back / right *(Free-Cam)* |
| `Space` / `E` | Fly up *(Free-Cam)* |
| `Left Ctrl` / `Q` | Fly down *(Free-Cam)* |
| `Shift` | `3×` Free-Cam fly speed boost |

### Playback, Seeking & Editing

| Input | Action |
| :--- | :--- |
| `Space` *(POV/Follow)* or `K` *(any mode)* | Play / Pause |
| `J` or `-` / `L` or `=` | Slower / Faster playback (`0.1×`–`8.0×`) |
| `Left` / `Right` | Seek `±1` second *(repeatable)* |
| `Shift + Left` / `Shift + Right` | Step `±1` tick *(repeatable)* |
| `N` / `P` | Jump to Next / Previous highlight (`<1 ms`) |
| `I` / `O` | Mark cut In / Out at current tick |

### Timeline Mouse Controls

| Input | Action |
| :--- | :--- |
| Click / Drag on tracks | Scrub playhead to exact tick |
| Click clip on `S1 CLIPS` | Select Sequence clip, open in Inspector, and jump to start |
| `Ctrl + Scroll` over tracks | Cursor-anchored zoom (`1×`–`32×`) |
| `Scroll` *(when zoomed)* | Horizontal pan (or drag the bottom pan bar) |
| Hover over tracks | Inspect timestamp, tick, and nearest kill or highlight |

---

## Exporting from Studio

Open the **Export** dropdown in the top bar (or use the buttons in the **Sequence** tab):

- **Export Highlights (`.vdm`)** → writes `<demo_stem>.vdm` next to the active demo.
- **Export Highlights (`.json`)** → writes `<demo_stem>.timeline.json` next to the active demo.
- **Export Sequence (`.vdm`)** → writes `<demo_stem>.vdm` for the active demo's Sequence clips, including `demo_timescale` commands for speed-ramped clips.
- **Export Sequence (`.json`)** → writes `<browser_dir>/demforge_sequence.json` containing the full multi-demo EDL.

See [CLI Reference & Export Formats](cli-and-exports.md#export-formats) for exact schemas and `.vdm` playback instructions.

---

## Benchmarking and Screenshots

`demforge-view` supports deterministic uncapped benchmarking and framebuffer capture (requires an active desktop display/swapchain):

```bash
# Uncapped 500-frame GPU benchmark at a specific tick with per-stage profiling
DEMFORGE_PROFILE=1 ./target/release/demforge-view \
  --no-gui --tick 12000 --bench-frames 500 /path/to/demo.dem

# Capture a single rendered frame to PPM (P6) at an exact tick
./target/release/demforge-view \
  --no-gui --tick 12000 --screenshot frame.ppm /path/to/demo.dem
```

When `--bench-frames` and `--screenshot` are combined, the screenshot is captured immediately after the benchmark finishes.
