# Getting Started

`demforge` builds two binaries from one Cargo package:

- **`demforge`** — zero-dependency CLI parser, parallel highlight analyzer, and `.vdm`/JSON exporter.
- **`demforge-view`** (`--features viewer`) — native Vulkan 1.3 3D demo browser, previewer, and NLE Studio.

---

## Requirements

### Core CLI (`demforge`)

- **Rust toolchain** supporting **Edition 2024**.
- Zero third-party crate dependencies and no system libraries required.

### 3D Studio Viewer (`demforge-view`)

- Everything above, plus:
- **Vulkan 1.3-capable GPU & driver** with `VK_KHR_swapchain`, Dynamic Rendering, Synchronization2, and Descriptor Indexing.
- **`glslangValidator`** on `PATH` at build time (compiles the 18 GLSL 460 shaders in [`shaders/`](../shaders/) + 2 `-DOPAQUE_ONLY` Early-Z variants into SPIR-V via [`build.rs`](../build.rs)).
- **Wayland or X11** display session (`winit` / `egui-winit`).
- **Local Team Fortress 2 installation** (optional for entity-only preview; required for `.bsp` maps, VPK textures/models, particles, HUD assets, and `items_game.txt`).
- **Optional: system `liblzma` (`xz-utils`)** — detected automatically by [`build.rs`](../build.rs) via `pkg-config` or standard library paths. When present, `demforge-view` links `liblzma` for ~6× faster BSP lightmap and `bsp_repack` LZMA decompression; otherwise it falls back cleanly to pure-Rust `lzma-rs`.

> **Build flag note:** [`.cargo/config.toml`](../.cargo/config.toml) sets `rustflags = ["-C", "target-cpu=native"]` for maximum local CPU throughput. Remove or override `RUSTFLAGS` when building portable binaries for other machines.

---

## Building

```bash
# 1. Zero-dependency CLI analyzer only
cargo build --release --bin demforge

# 2. Native Vulkan 1.3 Studio viewer (requires glslangValidator)
cargo build --release --features viewer --bin demforge-view

# 3. Both binaries
cargo build --release --features viewer --bin demforge --bin demforge-view
```

---

## Linux Desktop Integration

Run [`install-desktop.sh`](../install-desktop.sh) to compile both release binaries and register **DemForge Studio** as your desktop handler for `*.dem` files:

```bash
./install-desktop.sh
```

What it installs:

| Target | Purpose |
| :--- | :--- |
| `~/.local/bin/demforge` | CLI demo analyzer |
| `~/.local/bin/demforge-view` | Studio GUI viewer |
| `~/.local/share/applications/demforge.desktop` | Application launcher (`DemForge Studio`) |
| `~/.local/share/icons/hicolor/scalable/apps/demforge.svg` | Vector app icon |
| `~/.local/share/mime/packages/demforge-tf2-demo.xml` | `application/x-tf2-demo` (`*.dem`, magic `HL2DEMO`) |

If `~/.local/bin/normal-prio` exists and is executable, the `.desktop` entry wraps `demforge-view` with it automatically. The script also runs `update-mime-database`, `update-desktop-database`, and `xdg-mime default` when available.

---

## TF2 Asset & Map Discovery

`demforge-view` locates your Team Fortress 2 `tf/` directory automatically ([`src/browser.rs`](../src/browser.rs)):

1. Walks parent directories of the opened `.dem` file looking for `maps/` + `tf2_textures_dir.vpk` (or `<ancestor>/tf/maps/`).
2. Checks standard Linux Steam installation paths in order:
   - `~/.local/share/Steam/steamapps/common/Team Fortress 2/tf`
   - `~/.var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common/Team Fortress 2/tf` (Flatpak Steam)
   - `~/.steam/steam/steamapps/common/Team Fortress 2/tf`
   - `~/.steam/root/steamapps/common/Team Fortress 2/tf`

When resolving a demo's map (`<map_name>.bsp`), `demforge-view` searches:

1. `<tf_dir>/maps/`
2. `<tf_dir>/download/maps/`
3. `<tf_dir>/maps/workshop/`
4. `<tf_dir>/workshop/maps/`

### Manual Overrides

- **CLI**: pass `--tf-dir /path/to/Team Fortress 2/tf` and/or `--bsp /path/to/map.bsp` to `demforge-view`.
- **Studio UI**: edit the **TF2 Assets Directory** field in the right-hand **Inspector** panel and click **Apply TF2 Folder**.

### Asset Mounting Notes

- Stock VPK archives mounted from `tf_dir`: `tf2_textures_dir.vpk`, `tf2_misc_dir.vpk`, `../hl2/hl2_textures_dir.vpk`, and `../hl2/hl2_misc_dir.vpk`, plus loose files in `tf/` and `tf/download/` and assets packed inside each map's BSP `LUMP_PAKFILE`.
- `tf/custom/` is **not** mounted, so custom FPS configs or mods in `tf/custom/` will not interfere with asset rendering.
- If a map `.bsp` is not installed locally, `demforge-view` still opens the demo in **entity-only 3D preview mode** and shows a `no bsp` badge.

---

## Troubleshooting & Diagnostics

- **`failed to execute glslangValidator`**: install your distro's `glslang` package (e.g. `dev-util/glslang` on Gentoo, `glslang` on Arch, `glslang-tools` on Debian/Ubuntu) and rebuild.
- **Startup or frame profiling**: set `DEMFORGE_PROFILE=1` to print millisecond `[PROF ...]` pipeline milestones (and per-frame GPU/CPU stage timings under `--bench-frames`) to `stderr`:
  ```bash
  DEMFORGE_PROFILE=1 ./target/release/demforge-view --bench-frames 500 demo.dem
  ```
- **Uncapped benchmarking & frame capture**: see [Benchmarking and Screenshots](studio-guide.md#benchmarking-and-screenshots) in the Studio Guide.
