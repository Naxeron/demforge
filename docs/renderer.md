# Vulkan 1.3 Renderer & Shader Pipeline

The 3D renderer ([`src/vk_renderer.rs`](../src/vk_renderer.rs)) is written directly against raw Vulkan 1.3 via `ash`, with all 18 GLSL 460 shaders (+ 2 Early-Z `-DOPAQUE_ONLY` variants) compiled to SPIR-V at build time by [`build.rs`](../build.rs).

---

## 1. API Requirements & Render Targets

| Feature / Target | Configuration |
| :--- | :--- |
| **Vulkan API** | **Vulkan 1.3** (`VK_KHR_swapchain` only; no legacy `VkRenderPass` / `VkFramebuffer`) |
| **Core Features** | `dynamicRendering`, `synchronization2`, `descriptorIndexing`, `shaderSampledImageArrayNonUniformIndexing`, `descriptorBindingPartiallyBound`, `runtimeDescriptorArray`, optional `samplerAnisotropy` (`16×`) |
| **Linear HDR Color** | Packed `B10G11R11_UFLOAT_PACK32` (halves 4× MSAA/resolve/bloom bandwidth), fallback `R16G16B16A16_SFLOAT` |
| **Anti-Aliasing** | Highest common color + depth MSAA (`4×` → `2×` → `1×`) with `TRANSIENT_ATTACHMENT` + inline hardware resolve |
| **Depth Buffer** | `D32_SFLOAT`, **Reverse-Z infinite perspective** (clear `0.0`, `GREATER_OR_EQUAL`, near `1.0` → far `0.0`) |
| **Shadow Atlas** | `2048 × 1024` 1× depth-only (`D16_UNORM`, fallback `D32_SFLOAT`), standard Z (`LESS` write, `LESS_OR_EQUAL` hardware PCF) |
| **Swapchain** | `B8G8R8A8_SRGB` → `R8G8B8A8_SRGB` (`SRGB_NONLINEAR`); `FIFO` (VSync) or `IMMEDIATE` → `MAILBOX` → `FIFO` (Uncapped) |

---

## 2. Frame Graph (4 Dynamic Rendering Passes)

Every frame executes up to four Dynamic Rendering passes synchronized with `Synchronization2` barriers:

```mermaid
flowchart TD
    P0["Pass 0: Shadow Atlas (2048x1024, up to 32 players)"] --> P1["Pass 1: 4x MSAA Linear HDR 3D Scene + Resolve"]
    P1 --> P2["Pass 2: Quarter-Res Separable HDR Bloom (Downsample + Blur H + Blur V)"]
    P2 --> P3["Pass 3: Swapchain Composite (Uber Refract + Bloom + Source Tonemap + 3D LUT) + 2D HUD + egui"]
```

### Pass 0 — Per-Player Hardware Depth Shadow Atlas
- Skipped when no shadow casters are active.
- Renders up to **32** closest frustum-visible living players within `2200 HU` into an `8 × 4` grid of `256 × 256` tiles (3 px scissor inset prevents cross-tile PCF bleed) using GPU skeletal skinning (`shadow.vert`, no fragment shader, `CullMode::NONE`).

### Pass 1 — 4× MSAA Linear HDR 3D Scene
Draws in strict order onto `hdr_msaa_image` and hardware-resolves to 1× `hdr_resolve_image`:

1. **2D Skybox Dome** (`sky_bg.vert` + `sky.frag`, depth off): fullscreen triangle sampling the 6-face HDR/sRGB skybox at LOD 0.
2. **16× 3D Skybox** (when present): binds `sky3d` UBO and draws opaque, nocull, overlay, and translucent 3D skybox geometry, then calls `cmd_clear_attachments` on **depth only** (`0.0`) so sky color remains behind the playable world.
   - *Design note:* `SURF_SKY` / `SURF_SKY2D` brush faces are intentionally **never rasterized** (matching Source Engine's `gl_rsurf.cpp`) so stepped `toolsskybox` hulls never clip through roofs or cliffs; disjoint map stages are isolated by PVS stage partitioning and chunks.
3. **World, Displacements, Static Props & Submodels — Opaque** (`world_opaque.frag`, Early-Z, `CullMode::BACK`): frustum + BSP PVS culled chunks sorted front-to-back, followed by moving `*N` brush submodels.
4. **World & Submodels — `$nocull` / `$alphatest`** (`world.frag`, `CullMode::NONE`).
5. **Dynamic / GPU-Skinned Models — Solid** (`model.vert` + `model_opaque.frag` / `model.frag`): mercenaries, bone-merged weapons & cosmetics, buildings, carts, props, and projectiles in `Opaque` (Early-Z) and `OpaqueNoCull` buckets.
6. **Overlays, Glass & Water** (`world.frag`, alpha blend, depth write off): clipped map overlays, then translucent world surfaces and water, then translucent brush submodels.
7. **Blended Dynamic Models** (`model.frag`, depth write off): `Translucent` → `Additive` → `Mod2x` (matching `cappoint_hologram.mdl` layering).
8. **3D Combat FX & PCF `SpriteCard` Particles** (`fx.vert` + `fx.frag`, premultiplied alpha): single draw call for all world particles, beams, tracers, spotlights, and explosions.
9. **Instanced Entity Markers / Sightlines** (`entity.vert` + `entity.frag`): single instanced draw for aim sightlines and entity-only fallback boxes.
10. **First-Person POV Viewmodel Pass**: clears **depth only** (`0.0`), binds the `vm` UBO (`viewmodel_fov` + proximity-culled dynamic lights), disables player shadow lookup, and draws viewmodel buckets (`Opaque` → `Mod2x`).
11. **POV Viewmodel FX & Screen Fire Overlay**: renders VM-FOV muzzle flashes and fullscreen burning borders (`effects/imcookin.vmt`) at Reverse-Z near `z = 1.0`.

### Pass 2 — Quarter-Res Separable HDR Bloom
- Skipped when bloom strength is `<= 0.001`.
- Operates on `extent / 4` targets (`bloom_a`, `bloom_b`):
  1. 4-tap box downsample + soft bright-extract (threshold `1.42`, knee `0.25`, firefly clamp `8.0`, clamped to 3D viewport UV bounds).
  2. 9-tap (5 linearly sampled taps) horizontal Gaussian blur.
  3. 9-tap vertical Gaussian blur.

### Pass 3 — Swapchain Composite, 2D HUD & Native `egui`
1. **Composite & Tonemap** (`post.vert` + `composite.frag`): applies optional POV Übercharge `Refract` distortion (0.81 s sine wave, 4-tap blur, team tint), adds bloom, runs Source's calibrated HDR tonemapper (linear up to `0.86`, smooth rational roll-off above), and applies optional `32³` `color_correction` 3D LUTs.
2. **2D HUD Overlay** (`hud.vert` + `hud.frag`): single alpha-blended draw.
3. **Native `egui` UI** (`egui.vert` + `egui.frag`): premultiplied alpha with sRGB→linear conversion, per-primitive scissor rects, and deduplicated texture binds.

---

## 3. Shading & Lighting Features

- **4-Layer VRAD Lightmaps, `$ssbump` & `$bumpmap` (`world.frag`)**:
  - Evaluates exact Valve `g_localBumpBasis` vectors against the 4-layer `B10G11R11` lightmap array (`layer 0` flat, `layers 1–3` directional `SURF_BUMPLIGHT`), reconstructing tangent-space normals via screen-space `dFdx/dFdy` TBN for specular and cubemap reflections.
  - Supports 2-texture `WorldVertexTransition` displacements (`$blendmodulatetexture`), 16 quantized `$detail` scales, and water blending between the 2 nearest `env_cubemap` probes and the skybox with Fresnel reflection and depth-based alpha.
- **TF2 Illustrative Rendering (`model.frag`)**:
  - Per-entity VRAD leaf ambient cubes, 5-point sun visibility, and a dominant indoor worldlight (16-bit octahedral direction + 8-bit linear radiance packed into vertex/push metadata).
  - Exact `$lightwarptexture` lookup (`× 2.0`), `$phong` with `$phongexponenttexture` + Valve piecewise-quadratic Fresnel + `$phongalbedotint`, dedicated directional + ambient-cube Rim Lighting (`skin_ps20b.fxc`), `$envmap` cubemap reflections, and selective `ItemTintColor` cosmetic painting.
  - Authentic **Übercharge** rendering: invuln skins, `ForcedMaterialOverride` for weapons/wearables/viewmodels, 60-frame 70 FPS animated water normal atlas, studio cubemaps (`invun_red`, `cubemapper`), `$selfIllumFresnel` wear-off pulsing, and glowing golden eyes (`$detailblendmode 5`), plus burning-player `$detailblendmode 6` overlay (`fireLayeredSlowTiled512.vtf`).
- **XY-Bitmask Culled Depth Shadows**:
  - World and model shaders accelerate shadow evaluation via a `32 × 32` XY bitmask grid (`4 KiB` SSBO) + `findLSB` loop, running a 5-tap rotated hardware `2 × 2` PCF kernel (`sampler2DShadow`, 20 sub-texels) with slope bias, distance fade (`1700–2200 HU`), and per-draw `skip_slot` self-shadow masking.
- **Dynamic Point Lights**: Up to `16` real-time point lights per pass (explosions, rockets, Medigun beams, burning/Ubered players, muzzle flashes) with quadratic `(1 - d/r)²` falloff.
- **Source PS2b Fog**: Exact view-space `proj_z = 1.0 / gl_FragCoord.w` squared range fog in linear HDR space, scaled by `1 / sky_camera.scale` in the 3D skybox.
- **Early-Z `-DOPAQUE_ONLY` Variants**: `world_opaque.frag.spv` and `model_opaque.frag.spv` compile out every `discard` path so solid draws retain full hardware Early-Z / Hi-Z rejection.

---

## 4. Bindless Descriptors, Memory & Streaming

| Resource | Limit / Layout |
| :--- | :--- |
| World bindless textures (`Set 0, b2`) | `texture2D[4096]` (`PARTIALLY_BOUND`) |
| World cubemaps (`Set 0, b5`) | `textureCube[256]` (`PARTIALLY_BOUND`) |
| Character/model textures (`Set 1, b0`) | `texture2D[2048]` (`PARTIALLY_BOUND`) |
| Character/Uber cubemaps (`Set 1, b3`) | `textureCube[8]` (`PARTIALLY_BOUND`) |
| GPU skinning bone SSBO (`Set 1, b1`) | `16,384` `mat4`s (`1 MiB` / frame, up to 3 bone weights/vertex) |
| Scene UBO (`Set 0, b3`) | Dynamic UBO (`1024 B` stride × 3 views `[main, sky3d, vm]` × 2 frames) |
| `egui` textures | Up to `64` descriptor sets (`FREE_DESCRIPTOR_SET`) |
| Frames in flight | `2` (`FRAMES_IN_FLIGHT = 2`) |

### Memory & Upload Architecture
- **ReBAR Direct VRAM**: Static and per-frame dynamic buffers prefer `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory when a `>= 2 GiB` ReBAR heap has `>= 4×` headroom, avoiding staging copies and keeping buffers persistently mapped to eliminate `munmap` TLB shootdowns.
- **64 MiB Image Slabs**: Optimal-tiling textures are sub-allocated inside `64 MiB` `DEVICE_LOCAL` memory slabs, collapsing hundreds of `vkAllocateMemory` calls into 1–4 allocations.
- **Double-Buffered `StagingRing`**: Two persistently mapped `32 MiB` staging halves overlap parallel CPU `memcpy` (`N + 1`) with GPU DMA transfers (`N`), supporting incremental texture streaming during demo/BSP startup.
- **Map Hot-Swapping**: Switching demos replaces BSP geometry, lightmaps, cubemaps, LUTs, and world textures live (`replace_world` / `replace_world_and_models`) without recreating the window, swapchain, pipelines, or persistent FX texture bank.
- **Readback (`draw_and_capture`)**: Copies the swapchain image via `TRANSFER_SRC_OPTIMAL` into a host-cached readback buffer, swizzles `BGRA → RGBA` if needed, and outputs raw RGBA8 pixels for `--screenshot`.

---

## 5. Shader Inventory ([`shaders/`](../shaders/))

| Shader(s) | Purpose |
| :--- | :--- |
| `shadow.vert` | GPU-skinned depth-only player shadow atlas pass |
| `sky_bg.vert`, `sky.frag` | Fullscreen 6-face HDR/sRGB 2D skybox dome |
| `world.vert`, `world.frag` *(+ `world_opaque.frag.spv`)* | BSP faces, displacements, static props, overlays, water, 4-layer VRAD `$ssbump`/`$bumpmap`, shadows, fog |
| `model.vert`, `model.frag` *(+ `model_opaque.frag.spv`)* | GPU-skinned mercenaries, cosmetics, weapons, viewmodels, dynamic props, Illustrative Rendering, Uber/burn |
| `fx.vert`, `fx.frag` | PCF `SpriteCard` particles, beams, explosions, tracers, spotlights, contact shadows, POV fire overlay |
| `entity.vert`, `entity.frag` | Instanced entity markers, aim sightlines, and missing-BSP fallback boxes |
| `post.vert`, `bloom.frag` | Quarter-res bright-extract downsample + separable 9-tap Gaussian blur |
| `composite.frag` | POV Uber `Refract` overlay, bloom add, Source HDR tonemap, 32³ 3D LUT |
| `hud.vert`, `hud.frag` | 2D HUD overlay geometry |
| `egui.vert`, `egui.frag` | Native premultiplied-alpha Vulkan `egui` Studio UI |
