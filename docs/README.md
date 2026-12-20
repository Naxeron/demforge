# DemForge Documentation

Documentation for **demforge** (CLI parser & highlight analyzer) and **demforge-view** (native Vulkan 1.3 Studio).

## Guides

- **[Getting Started](getting-started.md)** — Build requirements, compiling `demforge` and `demforge-view`, Linux desktop integration (`install-desktop.sh`), TF2 asset/map auto-discovery, and troubleshooting.
- **[CLI Reference & Export Formats](cli-and-exports.md)** — All `demforge` CLI flags, highlight detection rules & scoring formulas, JSON schemas, and native TF2 `.vdm` auto-jump scripts.
- **[Studio Guide (`demforge-view`)](studio-guide.md)** — Workspace tour, Media Pool, TF2 POV HUD, Sequence EDL, camera modes, complete keyboard/mouse controls, and benchmarking/screenshots.

## Technical Reference

- **[Architecture](architecture.md)** — Zero-dependency core bitstream/entity parser, random-access timeline & PCHIP smoothing, Source Engine VPK/VTF/BSP/MDL/Anim/PCF/`items_game` stack, and systems-level optimizations.
- **[Vulkan 1.3 Renderer & Shaders](renderer.md)** — 4-pass Dynamic Rendering frame graph, 4-layer VRAD `$ssbump`/Illustrative Rendering shading, per-player depth shadow atlas, bindless/ReBAR/slab memory model, and shader inventory.
- **[Visual Parity Gallery](visual-parity.md)** — Full side-by-side comparison captures (`TF2 mastercomfig ultra` vs `demforge-view`) and known parity differences.
