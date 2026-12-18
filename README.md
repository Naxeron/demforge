# demforge

From-scratch **Team Fortress 2** (`.dem`, protocol 3/24) bitstream parser, highlight analyzer, and native **Vulkan 1.3 bindless 3D demo previewer**.

## Architecture

### Zero-Dependency Core (`demforge`)
- [`src/bitreader.rs`](src/bitreader.rs) — Zero-copy, arbitrary-bit-offset LSB-first `BitReader` backed by a 16-byte tail-padded buffer (`PaddedBuf`) compiling `1..=56`-bit reads into a single unaligned `u64` load + shift + mask, with zero-copy `sub_reader()` slices.
- [`src/demo.rs`](src/demo.rs) — Zero-copy `HL2DEMO` container header & outer frame streamer.
- [`src/netmsg.rs`](src/netmsg.rs) — Protocol 24 net-message framing (`net_*` / `svc_*`) with O(1) payload skipping in `--fast` mode.
- [`src/stringtable.rs`](src/stringtable.rs) — String tables with built-in pure-Rust **Snappy (`SNAP`)** and **LZSS** decompressors, TF2 `player_info_t`, and `instancebaseline` storage.
- [`src/gameevent.rs`](src/gameevent.rs) — `svc_GameEventList` schema decoder and integer-dispatched `svc_GameEvent` parser.
- [`src/datatable.rs`](src/datatable.rs) — `dem_datatables` parser, Valve-exact `SendTable` hierarchy flattener + pairwise `SPROP_CHANGES_OFTEN` sort, and 4-byte L1-cache `FastProp` skip table.
- [`src/entity.rs`](src/entity.rs) — Bit-exact `svc_PacketEntities` delta decoder tracking `CTFPlayer` (including `m_vecViewOffset[2]` for exact POV eye height), `CWeaponMedigun`, and `CTFProjectile_*`.
- [`src/analyzer.rs`](src/analyzer.rs), [`src/browser.rs`](src/browser.rs) & [`src/export.rs`](src/export.rs) — Parallel LPT highlight detector (multi-kills, true airshots, mid-air headshots, entity-verified uber drops, flick headshots, long-range directs, market gardens), 1072-byte fast demo header browser, custom Sequence EDL, `.vdm` auto-jump scripts, and JSON export.
- [`src/timeline.rs`](src/timeline.rs) — Compact flat-array random-access timeline store for `<1 ms` scrubbing and smooth high-refresh sub-tick interpolation.

### Native Vulkan 1.3 Studio (`demforge-view`, `--features viewer`)
- [`src/vpk.rs`](src/vpk.rs) — Valve VPK v1/v2 reader + embedded BSP `LUMP_PAKFILE` ZIP reader (Store, Deflate, and Valve `bsp_repack` ZIP method 14 LZMA) + VMT `$basetexture`, `$basetexture2`, `$alphatest`, `$translucent`, `$color`, and `Patch` resolver.
- [`src/vtf.rs`](src/vtf.rs) — VTF v7.0–v7.5 parser uploading hardware BC1/BC2/BC3 blocks directly to Vulkan without CPU decompression.
- [`src/mdl.rs`](src/mdl.rs) & [`src/models.rs`](src/models.rs) — From-scratch Valve StudioMDL v44–49 (`.mdl` + `.vvd` + `.dx90.vtx`) loader with LOD-0 vertex fixups, skin families (`RED`/`BLU` & prop skins), and a GPU-ready pack of all 9 TF2 mercenary class models + rocket model.
- [`src/bsp.rs`](src/bsp.rs) — VBSP v20 loader with Valve LZMA lump decompression, `LUMP_ENTITIES` (`skyname`, `light_environment`, `env_fog_controller`, static brush entities `func_brush`/`func_illusionary`/`func_wall`), `SURF_SKY` depth-occlusion skybox mesh, 2-texture `WorldVertexTransition` terrain displacements, shelf-packed `4096x4096` VRAD HDR lightmap atlas, and `LUMP_GAME_LUMP` (`sprp`) static props lit by baked VRAD 6-sided leaf ambient cubes (`LUMP_LEAF_AMBIENT_LIGHTING_HDR`).
- [`src/vk_renderer.rs`](src/vk_renderer.rs) — Raw `ash` Vulkan 1.3 renderer using Dynamic Rendering, Synchronization2, Reverse-Z `D32_SFLOAT` depth, **Bindless Descriptor Indexing** (`u_textures[4096]`) drawing the entire TF2 map + 4,000+ static props in **1 draw call**, real 6-face TF2 skybox + Early-Z `SURF_SKY` stage occlusion, TF2 Illustrative Half-Lambert + Fresnel Rim Lighting for class models, sub-viewport Program Monitor rendering, live `replace_world()` map hot-swapping, and a native premultiplied-sRGB Vulkan 1.3 `egui` pass.
- [`src/gui.rs`](src/gui.rs) & [`src/bin/demforge-view.rs`](src/bin/demforge-view.rs) — Double-click NLE studio workspace:
  - **Zero-arg Welcome & Media Pool**: opens immediately with auto-detected TF2 demos (map, duration, POV/STV, date, size, local `.bsp` status), folder navigation, search/sort, drag-and-drop `.dem` loading, and parallel multi-core folder highlight scanning.
  - **Framed 3D Program Monitor**: exact-aspect Vulkan viewport, live killfeed overlay, non-blocking async demo + BSP loading, and entity-only fallback when a map `.bsp` is missing.
  - **Inspector, Sequence & Players**: FOV/fly-speed controls, Mark In/Out cut tool, editable fragmovie Sequence cut-list with per-clip speed & sequential playback, and live RED/BLU follow roster.
  - **Multi-Track Zoomable Timeline**: Time Ruler, `V1 DEMO`, `S1 CLIPS`, and `E1 EVENTS` tracks with `Ctrl+Scroll` zoom, `<1 ms` scrubbing, and rich kill/highlight tooltips.
- [`install-desktop.sh`](install-desktop.sh) & [`assets/`](assets/) — Installs `~/.local/bin/demforge-view`, `~/.local/share/applications/demforge.desktop`, SVG icon, and `*.dem` (`application/x-tf2-demo`) desktop file association.

## Build & Run

```bash
# 1. Zero-dependency CLI demo analyzer
cargo build --release
./target/release/demforge --pov /path/to/tf/demos
./target/release/demforge --fast --bench /path/to/tf/demos
./target/release/demforge --pov --json timeline.json --vdm ./vdm_out /path/to/tf/demos

# 2. Native Vulkan 1.3 Studio GUI (requires glslangValidator + Vulkan 1.3 GPU)
cargo build --release --features viewer --bin demforge-view
./target/release/demforge-view                    # Opens Welcome + Media Pool directly
./target/release/demforge-view /path/to/demo.dem  # Opens directly into a demo

# Install desktop launcher, ~/.local/bin binaries, icon, and *.dem file association
./install-desktop.sh

# Uncapped GPU benchmark + screenshot capture
./target/release/demforge-view --pov --bench-frames 500 --screenshot frame.ppm /path/to/demo.dem
```

### Studio Controls
| Input | Action |
| :--- | :--- |
| `H` / `F1` | Toggle fullscreen 3D monitor (hide/show all panels) |
| `F2` / `F3` / `F4` | Toggle Media Pool / Inspector / Timeline panels |
| `1` / `2` / `3` | Camera: POV / Free-Cam / Follow Player |
| `WASD` + `Space`/`Ctrl` (`Shift` 3×) | Fly in Free-Cam (`RMB` drag in monitor or `Tab` toggles mouse look) |
| `[` / `]` | Cycle followed player |
| `Space` (`K` in Free-Cam) | Play / Pause (`J` / `L` or `-` / `=` = slower / faster) |
| `Left` / `Right` (`Shift` = ±1 tick) | Seek ±1 second / frame-accurate single-tick step |
| `I` / `O` | Mark cut In / Out on the timeline |
| `N` / `P` | Jump instantaneously (`<1 ms`) to Next / Previous highlight |
| `Ctrl + Scroll` on timeline | Smooth cursor-anchored timeline zoom (`1x`..`32x`) |
| `V` | Toggle VSync (`FIFO` vs `IMMEDIATE` uncapped) |
| `Esc` / `Ctrl+Q` | Release mouse grab or exit fullscreen / Quit |
