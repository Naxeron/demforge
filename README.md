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
- [`src/analyzer.rs`](src/analyzer.rs) & [`src/export.rs`](src/export.rs) — Parallel LPT highlight detector (multi-kills, true airshots, mid-air headshots, entity-verified uber drops, flick headshots, long-range directs, market gardens), `.vdm` auto-jump scripts, and JSON timeline export.
- [`src/timeline.rs`](src/timeline.rs) — Compact flat-array random-access timeline store for `<1 ms` scrubbing and smooth high-refresh sub-tick interpolation.

### Native Vulkan 1.3 3D Preview (`demforge-view`, `--features viewer`)
- [`src/vpk.rs`](src/vpk.rs) — Valve VPK v1/v2 reader + embedded BSP `LUMP_PAKFILE` ZIP reader (Store, Deflate, and Valve `bsp_repack` ZIP method 14 LZMA) + VMT `$basetexture` / `Patch` resolver.
- [`src/vtf.rs`](src/vtf.rs) — VTF v7.0–v7.5 parser uploading hardware BC1/BC2/BC3 blocks directly to Vulkan without CPU decompression.
- [`src/bsp.rs`](src/bsp.rs) — VBSP v20 loader with Valve LZMA lump decompression, worldspawn brushes + terrain displacements (`LUMP_DISPINFO`), and shelf-packed `4096x4096` baked VRAD HDR lightmap atlas.
- [`src/vk_renderer.rs`](src/vk_renderer.rs) — Raw `ash` Vulkan 1.3 renderer using Dynamic Rendering, Synchronization2, Reverse-Z `D32_SFLOAT` depth, **Bindless Descriptor Indexing** (`u_textures[1024]`) drawing the entire TF2 map in **1 draw call**, live `replace_world()` map hot-swapping, and a native premultiplied-sRGB Vulkan 1.3 `egui` overlay pass.
- [`src/gui.rs`](src/gui.rs) & [`src/bin/demforge-view.rs`](src/bin/demforge-view.rs) — Interactive Wayland/X11 studio UI over the 3D viewport: top status/camera bar, collapsible left Inspector (**Highlights** with click-to-jump & one-click `.vdm`/JSON export, **Players** live scoreboard with click-to-follow, **Demos** browser with live map hot-swapping), and bottom timeline scrubber with clip bands, kill/highlight ticks, and hover tooltips.

## Build & Run

```bash
# 1. Zero-dependency CLI demo analyzer
cargo build --release
./target/release/demforge --pov /path/to/tf/demos
./target/release/demforge --fast --bench /path/to/tf/demos
./target/release/demforge --pov --json timeline.json --vdm ./vdm_out /path/to/tf/demos

# 2. Native Vulkan 1.3 3D previewer (requires glslangValidator + Vulkan 1.3 GPU)
cargo build --release --features viewer --bin demforge-view
./target/release/demforge-view --pov /path/to/demo.dem

# Uncapped GPU benchmark + screenshot capture
./target/release/demforge-view --pov --bench-frames 1000 --screenshot frame.ppm /path/to/demo.dem
```

### Viewer Controls
| Input | Action |
| :--- | :--- |
| `H` / `F1` | Toggle full GUI overlay (cinematic mode) |
| `F2` | Toggle left Inspector sidebar |
| `1` / `2` / `3` | Camera: POV / Free-Cam / Follow Player |
| `WASD` + `Space`/`Ctrl` (`Shift` 3×) | Fly in Free-Cam (`RMB` hold or `Tab` toggles mouse look) |
| `[` / `]` | Cycle followed player |
| `Space` (`K` in Free-Cam) | Play / Pause |
| `Left` / `Right` (`Shift` = ±5 ticks) | Seek ±1 second |
| `-` / `=` | Playback speed (`0.1x` .. `8x`) |
| `N` / `P` | Jump instantaneously (`<1 ms`) to Next / Previous highlight |
| Drag bottom bar | Instant timeline scrubbing across the full demo |
| `V` | Toggle VSync (`IMMEDIATE` uncapped vs `FIFO`) |
| `Esc` | Release mouse grab / quit |
