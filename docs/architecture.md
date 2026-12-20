# Architecture

`demforge` is structured as a **zero-dependency core library and CLI** (`default = []`) with an optional **native Vulkan 1.3 viewer & Source asset stack** behind `--features viewer`.

```mermaid
flowchart LR
    DEM[".dem file (mmap + 16B tail pad)"] --> BIT["BitReader + DemoFrame"]
    BIT --> NET["NetMessage + StringTables + GameEvents"]
    BIT --> DT["DataTables (FastProp L1 table)"]
    DT --> ENT["EntityWorld (PacketEntities + TempEntities)"]
    NET --> ENT
    NET --> ANA["Highlight Analyzer (CLI & Studio)"]
    ENT --> ANA
    ANA --> EXP["Export (.vdm / JSON)"]
    ENT --> TL["DemoTimeline (SoA + PCHIP + O(1) Cursor)"]
    TF["TF2 VPKs + BSP + items_game.txt"] --> ASSETS["VPK / VTF / BSP / MDL / Anim / PCF / HUD"]
    TL --> VIEW["demforge-view (Vulkan 1.3 + egui)"]
    ASSETS --> VIEW
```

---

## 1. Crate Layout & System Primitives

| Layer | Modules | Dependencies |
| :--- | :--- | :--- |
| **Core parser & analyzer** | `bitreader`, `demo`, `netmsg`, `stringtable`, `gameevent`, `datatable`, `entity`, `analyzer`, `browser`, `export`, `timeline` | None (`std` only) |
| **Viewer & Source stack** (`--features viewer`) | `vpk`, `vtf`, `bsp`, `mdl`, `anim`, `models`, `items_game`, `pcf`, `hud_assets`, `math`, `vk_renderer`, `gui` | `ash`, `ash-window`, `raw-window-handle`, `winit`, `egui`, `egui-winit`, `lzma-rs`, `miniz_oxide` *(+ optional system `liblzma`)* |

### Runtime Helpers in [`src/lib.rs`](../src/lib.rs)

- **`mmap`**: Zero-dependency read-only `mmap` (`PROT_READ | MAP_PRIVATE`, `MADV_SEQUENTIAL`, `MADV_HUGEPAGE`). `MappedFile::open_padded` guarantees readable trailing zero bytes past EOF (reusing partial-page zero slack or overlaying an anonymous zero tail) so the bitstream reader can perform unaligned 64-bit loads without per-read bounds checks.
- **`sched`**: Linux SMT-aware thread affinity helper reading `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`. On CPUs with `>= 4` physical cores, it reserves two middle physical cores (`slot 0` for `LUMP_LIGHTING_HDR` LZMA decompression, `slot 1` for `DemoTimeline` parsing) and pins parallel worker pools away from their SMT siblings so background work never starves critical-path single-threaded loaders.
- **`fxhash`**: Zero-dependency `FxHasher` / `FxHashMap` / `FxHashSet` for hot VPK/material/entity lookups.
- **`prof`**: `DEMFORGE_PROFILE`-gated high-resolution stage profiler printing `[PROF total_ms | step_ms]` markers to `stderr`.

---

## 2. Core Bitstream & Demo Parsing Pipeline

### Bitstream & Container ([`src/bitreader.rs`](../src/bitreader.rs), [`src/demo.rs`](../src/demo.rs))
- `PaddedBuf` backs zero-copy `BitReader<'a>` slices with 16 tail-zero bytes, compiling `1..=56`-bit LSB-first reads into a single unaligned `u64` load + shift + mask.
- Includes fused single-load helpers (`read_entity_header`, `read_prop_index_delta`), LEB128/ZigZag varints, and zero-float-math table-driven skippers for Source coordinates (`BitCoord`, `BitCoordMP`, `BitNormal`).
- `demo.rs` validates the `HL2DEMO\0` 1072-byte header (`demo_protocol == 3`, network protocol 24), exposes `peek_header_file` for instant Media Pool scanning, and streams zero-copy `DemoFrame` slices (`Signon`, `Packet`, `SyncTick`, `ConsoleCmd`, `UserCmd`, `DataTables`, `Stop`, `StringTables`).

### Net Messages, String Tables & Game Events ([`src/netmsg.rs`](../src/netmsg.rs), [`src/stringtable.rs`](../src/stringtable.rs), [`src/gameevent.rs`](../src/gameevent.rs))
- `netmsg.rs` frames protocol 24 `net_*` / `svc_*` messages (`0..=15`, `17..=21`, `23..=33`). Variable-length payloads carve out `sub_reader()` slices in `O(1)`, letting `--fast` mode skip `svc_PacketEntities` without parsing.
- `stringtable.rs` decodes `dem_stringtables`, `svc_CreateStringTable`, and `svc_UpdateStringTable` with Valve's exact 32-entry substring history ring and built-in pure-Rust **Snappy (`SNAP`)** and **LZSS** decompressors.
  - Tracks only 5 relevant tables: `userinfo` (including Valve's big-endian `userID` byteswap quirk), `instancebaseline`, `modelprecache`, `DynamicModels` (mapped into a unified `u16` model index space at `>= 4096`), and `ParticleEffectNames`.
- `gameevent.rs` decodes `svc_GameEventList` into a 512-slot integer-indexed dispatch table (`KnownEventKind` for 16 combat/round/healing events) and skips uninteresting events with zero allocations.

### DataTables & Selective Entity Delta Decoding ([`src/datatable.rs`](../src/datatable.rs), [`src/entity.rs`](../src/entity.rs))
- `datatable.rs` replicates Valve's `CSendTablePrecalc::BuildHierarchy` and non-stable pairwise-swap `SPROP_CHANGES_OFTEN` sort, compiling each `ServerClass` into a 4-byte-per-prop L1-resident `FastProp` table (`CTFPlayer`'s ~885 props fit in ~3.5 KiB). Untracked fixed-width properties reduce to `bit_pos += n`.
- `datatable.rs` compiles two tracking tiers:
  - **Analyzer mode** (`track_scene = false`): `CTFPlayer`, `CWeaponMedigun`, `CTFProjectile_*` / `CTFGrenadePipebombProjectile`.
  - **Scene mode** (`track_scene = true`): adds `CTFObjectiveResource`, `DT_BaseCombatWeapon`, `CTFFlameManager`, `CTFViewModel`, `CTFWearableVM`, `CTFWearable*` / `CEconWearable`, 25 dynamic prop/building/pickup/brush classes, and 4 TempEntity classes (`CTEPlayerAnimEvent`, `CTEFireBullets`, `CTETFExplosion`, `CTETFParticleEffect`).
- `entity.rs` maintains `MAX_EDICTS = 2048` using a 2-level `BitSet2048` and `u128` player bitmask for `O(active)` iteration:
  - Double-buffered static baselines with dirty-mask copying.
  - 128-entry RTT-accurate PVS frame transmit ring keyed by `net_Tick` (`CL_MarkEntitiesOutOfPVS`), cleanly retiring expired projectiles.
  - Specialized register-hoisted prop decoders per entity class, exact mod-256 `m_flSimulationTime` unwrapping, `moveparent` chain resolution (depth 4), wearable script attribute decoding (paints `142`/`261`, style `542`), and persistent out-of-PVS state for map props and wearables until explicit deletion.

---

## 3. Random-Access Timeline & Trajectory Engine ([`src/timeline.rs`](../src/timeline.rs))

`DemoTimeline` converts a streaming demo into a compact, flat-array random-access store built in a single pass alongside `HighlightTracker`. During loading, it incrementally emits `ModelStreamBatch` messages so 3D MDL/VTF decoding overlaps demo parsing.

- **Cache-friendly SoA storage**:
  - `ticks: Vec<TimelineTick>` stores POV camera state (`pov_origin`, `pov_angles`, observer mode/target), `PovViewModelSnapshot`, and `(start, len)` ranges into flat arrays for projectiles, wearables (O(1)-deduplicated across unchanged ticks), and medibeams.
  - `player_tracks: Vec<PlayerTrack>` stores contiguous per-player `(ticks, samples, burn_runs)` with hugepage hints when large; `prop_tracks` and `objective_states` store sparse change-points.
  - Sorted event streams store explosions, damage/healing numbers, airblasts, muzzle flashes, hitscan tracers, Sniper rails, kills, and animation events.
- **Post-parse physics & smoothing**:
  - **Fritsch-Butland (1984) monotonic PCHIP cubic Hermite splines** smooth non-POV player tracks across choked/stalled packets (5 channels: `x, y, z, unwrapped yaw, pitch`) with zero overshoot on hard stops, parallelized with LPT track scheduling.
  - Replicates `CTFPlayerAnimState::HandleJumping` (distinguishing crouch-jumps vs blast airwalks), reconstructs straight/ballistic projectile heading legs, and integrates speed-slew-limited `CalcViewModelBobHelper` checkpoints.
- **Sub-tick sampling (`sample_into`)**:
  - Uses validated sequential cursors (`O(1)` during playback, `O(log N)` binary search on random scrubs) for `<1 ms` scrubbing.
  - Sub-tick interpolates POV/player/projectile/prop transforms, server animation cycles, pose parameters, and overlay weights, and bridges brief PVS-seam blinks (`<= 0.55 s`) for live non-POV players.

---

## 4. Source Engine Asset & Simulation Stack

### Archives, Materials & Textures ([`src/vpk.rs`](../src/vpk.rs), [`src/vtf.rs`](../src/vtf.rs))
- **VPK v1/v2 & BSP Pakfile**: Zero-copy `mmap` of stock TF2/HL2 `*_dir.vpk` files indexed into a flat-arena `FxHash` table (filtering to rendering/script extensions only), plus loose `tf/` and `tf/download/` indexing. `ZipPak` reads embedded BSP `LUMP_PAKFILE` entries in Store (`0`), Deflate (`8`), and Valve `bsp_repack` LZMA (`14`, accelerated via native `liblzma` with 2 MiB THP pooling when available). Lookup priority: BSP Pakfile → TF2/HL2 VPKs → loose `tf/` & `tf/download/`.
- **VMT Material Resolver**: DX9 high-settings parser with recursive `include` resolution (depth 4), BSP cubemap patch stripping, shader classification (`LightmappedGeneric`, `VertexLitGeneric`, `WorldVertexTransition`, `Water`, `UnlitGeneric`, `UnLitTwoTexture`, `Refract`, `EyeRefract`, `Modulate`, `DecalModulate`), and proxy parsing (`TextureScroll`, `Sine`, `AnimatedTexture`, `InvulnLevel`, `ItemTintColor`).
- **VTF v7.0–v7.5**: Zero-decompression GPU pass-through for BC1/BC2/BC3, `RGBA16F`, `RGBA8`, `BGRA8`/`BGRX8` with full mip chains; CPU conversion for legacy formats; RGBS HDR skybox decoding into `B10G11R11_UFLOAT_PACK32`; 6-face cubemap packing (handling v7.1–7.4 7th-face spheremap quirk); animated normal/fire tile-atlas packing with border gutters; and embedded `.sht` particle sprite sheet parsing.

### World BSP & Lighting ([`src/bsp.rs`](../src/bsp.rs))
- Zero-copy `mmap` **VBSP v19–21** loader reading 30 lumps with Valve `LZMA` decompression. `LUMP_LIGHTING_HDR` starts at `t = 0` on critical core slot 0 while geometry, VMTs, VTFs, and static props build in parallel; if still decompressing, the world renders immediately and hot-swaps the finished lightmap.
- **PVS Stages & 3D Skybox**: Union-Find over RLE `LUMP_VISIBILITY` clusters separates multi-stage maps into independent `StageRanges` partitioned into 8×8 XY `WorldChunk`s for runtime frustum + PVS culling. `sky_camera` clusters are extracted as the 16× 3D skybox.
- **4-Layer VRAD HDR Lightmap Atlas**: Height-sorted shelf packer into a `4096 × H` (`H <= 4096`) 4-layer `B10G11R11_UFLOAT_PACK32` texture array (layer 0 flat, layers 1–3 VRAD `bumpBasis` for `$ssbump` and `$bumpmap`), decoded via RGBExp32 LUTs.
- **Geometry & Props**: Displacements (`WorldVertexTransition` + `$blendmodulatetexture`), Sutherland-Hodgman clipped `LUMP_OVERLAYS`, `LUMP_GAME_LUMP` (`sprp`) static props lit by checksum-verified VRAD per-vertex `.vhv` colors (falling back to leaf ambient cubes + worldlights), local-space `*1..*N` dynamic brush submodels, and out-of-PVS BSP seeding (`prop_dynamic*`, doors, pickups, control points).
- **Runtime `BspTree`**: Compact `MASK_OPAQUE` brush ray/LOS tracing, exact `Mod_LeafAmbientColorAtPos` leaf ambient cubes, 48×48 XY-binned `WorldLightGrid`, 5-point sky sun visibility, `LightingOrigin` entity resolution, `env_fog_controller`, `shadow_control`, `color_correction` 32³ 3D LUTs, static `point_spotlight` beams, and `env_sprite` halos.

### StudioMDL, Skeletal Animation & Item Schema ([`src/mdl.rs`](../src/mdl.rs), [`src/anim.rs`](../src/anim.rs), [`src/models.rs`](../src/models.rs), [`src/items_game.rs`](../src/items_game.rs))
- **StudioMDL v44–49** (`.mdl` + `.vvd` + `.dx90.vtx`): LOD-0 geometry with up to 3 bone weights/vertex, up to 256 bones, 64 attachments, hitbox set 0, full bodypart variants, skin families, and straight-ahead `EyeRefract` iris UV projection.
- **Skeletal Animation (`anim.rs`)**:
  - Decodes `Quaternion64`/`Quaternion48`/`Vector48`, RLE `mstudioanimvalue_t`, multi-section animations, weightlists, and pose tables.
  - **Mercenaries**: 6 weapon stances, 3×3 directional locomotion grids, 3×4 additive aim matrices, sequence autolayers, deployed Heavy/Sniper stances, 3-stage jumps/airwalks, combat gestures, and procedural Minigun barrel spin.
  - **BoneMerge**: Exact Valve `EF_BONEMERGE` by bone name with a zero-SSBO 1-bone rigid fast path and full multi-bone skinning for coats, capes, shields, and spinning weapons.
  - **POV Viewmodels**: `c_<class>_arms.mdl` merged with `$includemodel` (`c_<class>_animations.mdl`) via `virtualmodel_t::AppendSequences`.
  - **Dynamic Props & Buildings**: Transitive `$includemodel` resolution, 1D/2D pose-parameter blend grids (e.g., Sentry `aim_yaw`/`aim_pitch`, Teleporter `direction`), sequence autolayers, and up to 4 sorted `DT_BaseAnimatingOverlay` layers.
- **Item Schema (`items_game.rs`)**: Streaming KeyValues parser over `tf/scripts/items/items_game.txt` resolving `prefab` inheritance, per-team skins, 19 player bodygroup hide bits (hiding default hats/helmets/Pyro head/Spy mask under cosmetics), and cosmetic `styles`. Cosmetic paints are driven by networked demo attributes (`142`, `261`).
- **Asset Caching (`models.rs`)**: Process-caches the 9 base mercenaries + stock weapons per `tf_dir` and stock VPK assets across demo switches, streaming newly referenced demo models and textures into Vulkan incrementally.

### Particle Simulator & HUD Assets ([`src/pcf.rs`](../src/pcf.rs), [`src/hud_assets.rs`](../src/hud_assets.rs), [`src/math.rs`](../src/math.rs))
- **PCF/DMX Engine (`pcf.rs`)**: Parses DMX Binary v0–v2 across 12 whitelisted combat PCF packs (`explosion`, `flamethrower`, `drg_pyro`, `burningplayer`, `rockettrail`, `crit`, `muzzle_flash`, `bullet_tracers`, `medicgun_beam`, `medicgun_attrib` + `*_high.pcf` variants). Implements 2 emitters, 21 initializers, 21 operators/forces/constraints, and 2 renderers (`render_animated_sprites`, `render_sprite_trail`), plus:
  - Authentic Jungle Inferno `CTFFlameManager` 30-point ring physics with BSP brush wall-sliding.
  - Anti-FPS-config restoration (`ensure_vanilla_*`) that detects stripped VPK particles and restores stock Valve emitter/operator graphs while keeping native TF2 textures.
  - Deterministic warm-simulation on seek/scrub/pause and painter-sorted quad output.
- **HUD Assets (`hud_assets.rs`)**: Background-loads `tf2.ttf`, `tf2build.ttf`, and `tf2secondary.ttf`, parses `scripts/mod_textures.txt` + `d_images*.vtf`/`dneg_images*.vtf` killfeed atlases, and builds the Sniper scope alpha mask (`scope_sniper_ul.vtf`).
- **3D Math (`math.rs`)**: Source Z-up right-handed matrices, Vulkan reverse-Z infinite perspective, exact Valve 4:3 horizontal-to-vertical FOV conversion (`2 * atan(tan(fov_43 / 2) * 3/4)`), and HUD world-to-screen projection.
