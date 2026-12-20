# demforge

From-scratch **Team Fortress 2** (`.dem`, protocol 3/24) bitstream parser, highlight analyzer, and native **Vulkan 1.3 bindless 3D demo previewer**.

## Visual Parity (`TF2 mastercomfig ultra` vs `demforge-view`)

Side-by-side captures of stock Team Fortress 2 running **mastercomfig `ultra`** (`mat_hdr_level 2`, `mat_bumpmap 1`, `mat_specular 1`, `mat_forceaniso 16`, `fov_desired 90`, `viewmodel_fov 70`) against **`demforge-view`** on the same `.dem` ticks:

**`pl_barnblitz` — Indoor barn, 4-layer VRAD `$ssbump` concrete, volumetric `point_spotlight` beams & `env_sprite` halos**
![pl_barnblitz indoor comparison](docs/comparisons/pl_barnblitz_barn.jpg)

**`pl_swiftwater_final1` — Indoor 3D bumped diamond-plate metal (`$bumpmap`), `$ssbump` concrete & `$selfillum` console**
![pl_swiftwater_final1 indoor comparison](docs/comparisons/pl_swiftwater_indoor.jpg)

**`pl_barnblitz` — Third-person animated players, cosmetics (`EF_BONEMERGE`), payload cart & snow**
![pl_barnblitz payload comparison](docs/comparisons/pl_barnblitz_payload.jpg)

**`koth_suijin` — Cherry blossoms, ceramic roofs, koi pond water, 3D skybox mountains & Rocket Jumper POV**
![koth_suijin courtyard comparison](docs/comparisons/koth_suijin_courtyard.jpg)

**`koth_suijin` — `OBS_MODE_IN_EYE` spectated viewmodel, glowing lanterns, pickups & Source PS2b squared range fog**
![koth_suijin spectate comparison](docs/comparisons/koth_suijin_spectate.jpg)

**`pl_swiftwater_final1` — Sunlit `$ssbump` grass displacements, `cappoint_hologram` (`Additive` + `Mod2x`) & payload cart**
![pl_swiftwater_final1 outdoor comparison](docs/comparisons/pl_swiftwater_outdoor.jpg)

> Note: Custom Steam Item Schema War Paints/Unusuals (not embedded in `.dem` files) render as stock weapon models, and live combat particles/animations may differ by 1–6 ticks due to client `cl_interp`.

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
- [`src/vpk.rs`](src/vpk.rs) — Valve VPK v1/v2 reader + embedded BSP `LUMP_PAKFILE` ZIP reader (Store, Deflate, and Valve `bsp_repack` ZIP method 14 LZMA) + VMT `$basetexture`, `$basetexture2`, `$bumpmap`, `$ssbump`, `$detail`/`$detailscale`/`$detailblendfactor`/`$detailblendmode`, `$phong`/`$basemapalphaphongmask`, `$envmap`, `$rimlight`, `$colortint_base`/`$blendtintbybasealpha`, `$alphatest`, `$translucent`, `$additive`, `$nocull`, `$selfillum`, `UnlitGeneric`, `Water`/`Refract`, `DecalModulate`, `TextureScroll`, `$color`, and `Patch` resolver.
- [`src/vtf.rs`](src/vtf.rs) — VTF v7.0–v7.5 parser uploading hardware sRGB & linear UNORM BC1/BC2/BC3 blocks directly to Vulkan without CPU decompression.
- [`src/mdl.rs`](src/mdl.rs), [`src/anim.rs`](src/anim.rs) & [`src/models.rs`](src/models.rs) — From-scratch Valve StudioMDL v44–49 (`.mdl` + `.vvd` + `.dx90.vtx`) loader with LOD-0 vertex fixups, `.vvd` bone weights, `mstudiobone_t` skeletons, **all bodypart variants for live `m_nBody` bodygroup switching** (hiding default helmets/hats/Pyro head under cosmetics, Gunslinger arm, Spy mask), skin families (`RED`/`BLU` & prop skins), Valve RLE/compressed + sectioned skeletal animation decoder with **multi-stance (`PRIMARY` / `SECONDARY` / `MELEE`) third-person locomotion** and `c_<class>_arms.mdl` + `c_<class>_animations.mdl` via exact `virtualmodel_t::AppendSequences`, true Valve multi-bone `EF_BONEMERGE` for equipped **player cosmetics/hats (`CTFWearable`)**, **first-person POV viewmodels** driven by live `CTFViewModel::m_nSequence` + `CTFWearableVM` weapon bone-merge, third-person weapons, and dynamic demo model loading from `modelprecache` (payload carts, Engineer buildings, health/ammo kits, dropped weapons, rockets, pipes, stickies, arrows, flares).
- [`src/bsp.rs`](src/bsp.rs) — VBSP v20 loader with Valve LZMA lump decompression, `LUMP_NODES`/`LUMP_LEAFS`/`LUMP_VISIBILITY` PVS connected-component stage partitioning & 16× 3D Skybox (`sky_camera`) extraction, `LUMP_ENTITIES` (`skyname`, `light_environment`, `env_fog_controller`, static brush entities & dynamic `*N` brush submodels), `LUMP_OVERLAYS` clipped against target brush faces with VRAD ambient cube lighting, 2-texture `WorldVertexTransition` terrain displacements, `$detail` painterly surface grain packing, shelf-packed `4096x4096` VRAD HDR lightmap atlas, `LUMP_GAME_LUMP` (`sprp`) static props lit by baked VRAD 6-sided leaf ambient cubes (respecting `m_LightingOrigin`), and runtime `BspTree::sample_entity_lighting()` for dynamic characters, hats, props, and POV viewmodels.
- [`src/vk_renderer.rs`](src/vk_renderer.rs) — Raw `ash` Vulkan 1.3 renderer using Dynamic Rendering, Synchronization2, **4× Hardware MSAA** on a `R16G16B16A16_SFLOAT` linear HDR render target + Reverse-Z `D32_SFLOAT` depth, **Quarter-Res Separable HDR Bloom** (`mat_hdr_level 2`) + unified calibrated Source HDR filmic tonemap composite, **16 real-time dynamic point lights** (`u_dlights[16]`) illuminating world geometry, characters, and POV viewmodels from explosions, rockets, Medigun beams, burning/Ubered players, and muzzle flashes, **Bindless Descriptor Indexing** (`u_textures[4096]`), 2D 6-face TF2 skybox + 16× 3D skybox + depth-only `SURF_SKY` pre-occlusion, active-PVS-stage world rendering with screen-space TBN `$bumpmap`/`$ssbump` normal relief & `$detail` grain, **GPU linear-blend skeletal skinning** (`u_bones[16384]` SSBO) with Valve TF2 Illustrative Rendering (warped Half-Lambert lightwarp, per-entity VRAD ambient cubes, masked `$phong` specular, `$envmap` sky reflections, Fresnel Rim Lighting, live `TF_COND_INVULNERABLE` metallic Ubercharge chrome sheen & Spy cloak), dedicated overlay/glass/skybox-reflecting animated water pass, single-pass premultiplied/additive **Combat FX & Ground Contact Shadows** pass (curved Medigun beams, rocket exhaust & curling smoke trails, crit sparks, sticky LEDs, multi-layer cartoon explosions with radiating sparks, POV & third-person muzzle flash stars, burning flames, hitscan tracers, soft player/building floor shadows), depth-cleared **POV Viewmodel** pass with configurable `VM FOV` & Min Viewmodels mode, live `replace_world()` map hot-swapping, and a native premultiplied-sRGB Vulkan 1.3 `egui` pass.
- [`src/gui.rs`](src/gui.rs) & [`src/bin/demforge-view.rs`](src/bin/demforge-view.rs) — Double-click NLE studio workspace:
  - **Zero-arg Welcome & Media Pool**: opens immediately with auto-detected TF2 demos (map, duration, POV/STV, date, size, local `.bsp` status), folder navigation, search/sort, drag-and-drop `.dem` loading, and parallel multi-core folder highlight scanning.
  - **Framed 3D Program Monitor**: exact-aspect 4× MSAA HDR Vulkan viewport, toggleable authentic **TF2 POV HUD** (crosshair, live hitmarker, floating damage numbers, Health Cross with overheal/low-HP alert, live clip ammo, Medic Übercharge meter, Sniper scope vignette, & condition banners), team-colored RTL-isolated TF2 killfeed overlay (with cream POV highlight pills), non-blocking async demo + BSP + model loading, and entity-only fallback when a map `.bsp` is missing.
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
