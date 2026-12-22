# demforge

From-scratch **Team Fortress 2** (`.dem`, protocol 3 / network protocol 24) bitstream parser, highlight analyzer, and native **Vulkan 1.3 3D demo studio**.

![koth_suijin courtyard comparison — TF2 mastercomfig ultra vs demforge-view](docs/comparisons/koth_suijin_courtyard.jpg)

![pl_citadel HUD & killstreak comparison — TF2 mastercomfig ultra vs demforge-view](docs/comparisons/pl_citadel_killstreak.jpg)

![cp_hadal custom objectives & character pose comparison — TF2 mastercomfig ultra vs demforge-view](docs/comparisons/cp_hadal_pyramid.jpg)

Side-by-side captures of stock TF2 (**mastercomfig `ultra`**) vs **`demforge-view`** on the same `.dem` ticks.
**[View all 15 comparisons & parity notes →](docs/visual-parity.md)**

---

## Highlights

- **Zero-dependency core (`demforge`)**: `mmap`-backed LSB bitstream parser, protocol 24 net-message & `PacketEntities` delta decoder, built-in Snappy/LZSS string tables, and parallel LPT highlight detection (`MultiKill`, `Airshot`, `AirHeadshot`, `UberDrop`, `FlickHeadshot`, `LongRangeDirect`, `MarketGarden`).
- **Instant `.vdm` & JSON exports**: Generate native TF2 `.vdm` auto-jump/timescale scripts (with STV `spec_player`) and structured timeline/EDL JSON directly from the CLI or Studio.
- **Native Vulkan 1.3 Studio (`demforge-view`)**: From-scratch Source asset stack (VPK v1/v2, BSP `LUMP_PAKFILE`, VTF, VBSP v19–21 with 4-layer VRAD HDR `$ssbump` lightmaps, StudioMDL skeletal animation + `EF_BONEMERGE` cosmetics, `items_game.txt`, and DMX/PCF combat particles) rendered with 4× MSAA linear HDR, quarter-res bloom, and a per-player depth shadow atlas.
- **From-scratch VGUI2 HUD Engine**: Authentic Vanilla & custom `tf/custom/` TF2 HUDs parsed directly from Valve `.res`, `ClientScheme.res`, `HudLayout.res`, `hudanimations*.txt`, `mod_textures.txt`, and `tf_english.txt` — rendering class/mode HUDs, BSP-packed custom control point icons & circular progress rings, payload carts/recede timers, animated sniper scope & charge gauges, directional damage arcs, killstreaks, killfeeds, and 3D damage numbers via a dedicated Vulkan 1.3 pass.
- **NLE workflow**: Fast 1072-byte header Media Pool, `<1 ms` random scrubbing across a zoomable multi-track timeline, POV / Free-Cam / Follow cameras, multi-demo Sequence EDL, and live HUD hot-reloading.

---

## Quick Start

> **Requirements:** Rust (Edition 2024). Building `demforge-view` additionally requires `glslangValidator`, a Vulkan 1.3 GPU, and (for full 3D maps/models) a local Team Fortress 2 installation. Optional system `liblzma` accelerates BSP decompression. See [Getting Started](docs/getting-started.md) for details.

```bash
# 1. Zero-dependency CLI analyzer
cargo build --release --bin demforge
./target/release/demforge --pov /path/to/tf/demos
./target/release/demforge --pov --json timeline.json --vdm ./vdm_out /path/to/tf/demos

# 2. Native Vulkan 1.3 Studio GUI
cargo build --release --features viewer --bin demforge-view
./target/release/demforge-view                    # Open Welcome & Media Pool
./target/release/demforge-view /path/to/demo.dem  # Open directly into a demo

# 3. Install ~/.local/bin binaries, desktop launcher, icon & *.dem file association
./install-desktop.sh
```

---

## Documentation

| Guide | Covers |
| :--- | :--- |
| **[Getting Started](docs/getting-started.md)** | Requirements, build options, Linux desktop integration, TF2 asset/map discovery, profiling & troubleshooting |
| **[CLI Reference & Exports](docs/cli-and-exports.md)** | `demforge` flags, all 7 highlight detectors & scoring formulas, JSON schemas, and TF2 `.vdm` scripts |
| **[Studio Guide](docs/studio-guide.md)** | `demforge-view` CLI flags, UI workspace tour, camera modes, full keyboard/mouse controls, and GPU benchmarking |
| **[Architecture](docs/architecture.md)** | Core parser, timeline & PCHIP smoothing, VPK/VTF/BSP/MDL/Anim/`items_game`/PCF stack, and CPU/mmap design |
| **[Vulkan 1.3 Renderer](docs/renderer.md)** | 4-pass Dynamic Rendering frame graph, shading models, depth shadow atlas, bindless/ReBAR memory, and shader inventory |
| **[Visual Parity Gallery](docs/visual-parity.md)** | All 15 `TF2 mastercomfig ultra` vs `demforge-view` side-by-side screenshots and known parity differences |
