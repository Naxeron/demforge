# CLI Reference & Export Formats

The `demforge` binary ([`src/main.rs`](../src/main.rs)) is a zero-dependency, multi-threaded Team Fortress 2 (`.dem`, protocol 3 / network protocol 24) bitstream parser and highlight detector.

---

## Usage

```bash
demforge [OPTIONS] <file_or_dir.dem> [...]
```

Inputs can be any mix of `.dem` files and directories. Directories are scanned non-recursively for `*.dem` files in sorted order. Multiple files are dispatched across worker threads using **LPT (Longest Processing Time)** scheduling—largest demos first—to prevent tail stragglers.

### Common Examples

```bash
# Full spatial highlight scan (airshots, uber drops, flicks, multikills, etc.)
demforge --pov /path/to/tf/demos

# Fast event-only benchmark (skips PacketEntities in O(1); multi-GB/s)
demforge --fast --bench /path/to/tf/demos

# Filter to a specific player and export JSON + TF2 .vdm auto-jump scripts
demforge --player "naxeron" --json timeline.json --vdm ./vdm_out /path/to/tf/demos

# Require 4+ kill streaks and show top 20 highlights per demo
demforge --min-streak 4 --top 20 match.dem
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--full` | *(default)* | Full selective spatial entity decode (`PacketEntities`, positions, aim history, Medigun charge, airborne state). |
| `--fast` | off | Event-only scan: skips `dem_datatables` and `svc_PacketEntities` in `O(1)`. Detects `MultiKill` and event-based `UberDrop`. |
| `--pov` | off | Restrict highlights to the recording player in POV demos (no-op on SourceTV demos). |
| `--player <SUBSTR>` | none | Case-insensitive substring filter on the attacker's name. |
| `--min-streak <N>` | `3` | Minimum kills required to emit a `MultiKill` highlight. |
| `--threads <N>` | CPU count | Number of parallel worker threads. |
| `--json <FILE>` | none | Write combined JSON highlight & clip timeline report to `<FILE>`. |
| `--vdm <DIR>` | none | Write per-demo TF2 `.vdm` auto-jump scripts into `<DIR>`. |
| `--top <N>` | `10` | Maximum ranked highlights printed per demo (`0` prints headers only). |
| `--bench` | off | Suppress per-demo output and print only the aggregate throughput line. |
| `-h`, `--help` | — | Print usage help and exit `0`. |

### Exit Codes

- `0` — Normal completion (including `--help`). Per-file parse errors are logged to `stderr` and counted in the summary line.
- `1` — No `.dem` files found in inputs.
- `2` — Unknown option or missing required option argument (`--player`, `--json`, `--vdm`).

---

## Highlight Detection

Highlights are detected in [`src/analyzer.rs`](../src/analyzer.rs). Dead Ringer feigns (`death_flags & 32`), suicides, and world deaths are automatically ignored.

| Kind (`json`) | Mode | Detection Criteria | Score |
| :--- | :--- | :--- | :--- |
| **MultiKill** (`multikill`) | Fast & Full | `>= min_streak` (default `3`) kills by the same attacker with consecutive gaps `<= 6.0s`. Flushed on gap expiry, attacker death, or EOF. | `70 + count × 12` |
| **Airshot** (`airshot`) | Full | Projectile weapon kill on an airborne victim in PVS (updated within `<= 6` ticks, airborne `<= 240` ticks) meeting either `>= 16` air ticks + `>= 40 HU` arc rise, or `>= 28` air ticks + (`>= 24 HU` rise or `>= 56 HU` vertical delta). | `95 + min(air_ticks, 60) / 3` (`95–115`) |
| **AirHeadshot** (`air_headshot`) | Full | Headshot (`custom_kill` 1 or 51, non-projectile) on a victim meeting the same airborne gate as `Airshot`. | `92` |
| **UberDrop** (`uber_drop`) | Fast & Full | **Full:** entity-verified `CWeaponMedigun` charge `>= 90%` on `player_death` (catches 90–99% near-drops, score `98`). **Fast & Full:** `medic_death` event with `charged == true` (score `100`, deduplicated by tick + attacker). | `98` / `100` |
| **FlickHeadshot** (`flick_headshot`) | Full | Headshot where the attacker's 16-sample aim ring shows `>= 18.0°` angular delta within `1–10` ticks (~150 ms) prior to the kill. | `82 + min(flick_deg, 90) / 3` (`82–112`) |
| **LongRangeDirect** (`long_range_direct`) | Full | Projectile weapon kill with both players in PVS and 3D distance `>= 1200 HU`. | `75 + min((dist - 1200) / 100, 25)` (`75–100`) |
| **MarketGarden** (`market_garden`) | Full | `market_gardener` kill with full crit (`crit_type >= 2`). | `85` |

### POV vs SourceTV Behavior

- **POV demos**: The recording player's exact aim angles come from `DemoCmdInfo` (frame view angles), and `--pov` filters highlights to `player_slot + 1`.
- **SourceTV (STV) demos**: All players' aim angles are sampled from networked `m_angEyeAngles`. Generated `.vdm` files automatically insert `spec_player <userid>` at the start of each clip.

### Auto-Clip Merging

Detected highlights are expanded into playable clip windows (`start_tick - 200` to `end_tick + 132`, i.e., ~3 s lead-in and ~2 s tail at 66.7 Hz) and overlapping windows for the same attacker are merged into single `ClipWindow` entries.

---

## Export Formats

All exporters live in [`src/export.rs`](../src/export.rs) with zero external serialization dependencies.

### 1. TF2 `.vdm` Auto-Jump Scripts

`.vdm` (Valve Demo Manager) files use Valve KeyValues `demoactions` blocks. Place `<demo_stem>.vdm` alongside `<demo_stem>.dem` and run `playdemo <demo_stem>` in TF2—the engine automatically executes all skips and commands.

- **Highlight `.vdm`** (`demforge --vdm <DIR>` or Studio `Export → Export Highlights (.vdm)`):
  - `SkipAhead` past intro dead air when the first clip starts after tick `66`.
  - `PlayCommands` with `spec_player <userid>` on STV demos.
  - `SkipAhead` between consecutive clips separated by more than `33` ticks.
  - `PlayCommands` with `stopdemo` at the end of the final clip.
- **Sequence `.vdm`** (Studio `Export → Export Sequence (.vdm)`):
  - Same intro/inter-clip/end actions, plus `demo_timescale <speed>` / `demo_timescale 1` pairs around any clip whose playback speed differs from `1.0×`.

Example generated `.vdm`:

```vdf
demoactions
{
	"1"
	{
		factory "SkipAhead"
		name "skip_intro"
		starttick "32"
		skiptotick "4120"
	}
	"2"
	{
		factory "PlayCommands"
		name "spec_0"
		starttick "4120"
		commands "spec_player 14"
	}
	"3"
	{
		factory "PlayCommands"
		name "end_stop"
		starttick "4610"
		commands "stopdemo"
	}
}
```

### 2. Highlight & Clip Timeline JSON

Produced by `demforge --json <FILE>` or Studio `Export → Export Highlights (.json)` (saved to `<demo_stem>.timeline.json`):

```json
{
  "demos": [
    {
      "path": "/path/to/match.dem",
      "map": "pl_barnblitz",
      "client": "naxeron",
      "is_stv": false,
      "playback_ticks": 42000,
      "playback_time": 630.000,
      "tick_interval": 0.015000,
      "total_kills": 84,
      "entities_decoded": 1842310,
      "props_decoded": 9104220,
      "highlights": [
        {
          "kind": "airshot",
          "score": 103,
          "start_tick": 4320,
          "peak_tick": 4320,
          "end_tick": 4320,
          "attacker": "naxeron",
          "victim": "Scout",
          "weapon": "tf_projectile_rocket",
          "detail": "airshot (24t / 118 HU up, 642 HU)",
          "attacker_pos": [120.4, -512.0, 64.0],
          "victim_pos": [590.2, -104.5, 292.1],
          "distance_hu": 642.0,
          "airtime_ticks": 24
        }
      ],
      "clips": [
        {
          "start_tick": 4120,
          "peak_tick": 4320,
          "end_tick": 4452,
          "score": 103,
          "attacker": "naxeron",
          "labels": ["airshot"]
        }
      ]
    }
  ]
}
```

Optional per-highlight spatial fields (`attacker_pos`, `victim_pos`, `distance_hu`, `airtime_ticks`, `flick_deg`, `uber_pct`) are emitted only when present for that highlight type.

### 3. Sequence EDL JSON

Produced by Studio `Export → Export Sequence (.json)` (saved to `<browser_dir>/demforge_sequence.json`):

```json
{
  "sequence": [
    {
      "id": 1,
      "demo": "/path/to/match.dem",
      "map": "pl_barnblitz",
      "label": "Airshot on last",
      "start_tick": 4120,
      "end_tick": 4452,
      "speed": 0.50
    }
  ]
}
```
