# Visual Parity (`TF2 mastercomfig ultra` vs `demforge-view`)

Side-by-side captures comparing stock Team Fortress 2 running **mastercomfig `ultra`** (`mat_hdr_level 2`, `mat_bumpmap 1`, `mat_specular 1`, `mat_forceaniso 16`, `fov_desired 90`, `viewmodel_fov 70`) against **`demforge-view`** on the exact same `.dem` ticks.

---

## Comparisons

### `pl_barnblitz` — Indoor Barn Lighting & Volumetrics
4-layer VRAD `$ssbump` concrete, volumetric `point_spotlight` beams, `env_sprite` halos, and POV viewmodel.

![pl_barnblitz indoor comparison](comparisons/pl_barnblitz_barn.jpg)

### `pl_swiftwater_final1` — Bumped Metal & Self-Illum Props
Indoor 3D bumped diamond-plate metal (`$bumpmap`), `$ssbump` concrete, and `$selfillum` console details.

![pl_swiftwater_final1 indoor comparison](comparisons/pl_swiftwater_indoor.jpg)

### `pl_barnblitz` — Third-Person Players, Cosmetics & Payload
GPU-skinned mercenaries, multi-bone `EF_BONEMERGE` cosmetics, payload cart, snow displacements, and killfeed.

![pl_barnblitz payload comparison](comparisons/pl_barnblitz_payload.jpg)

### `koth_suijin` — Courtyard, Water, 3D Skybox & POV Viewmodel
Cherry blossoms, ceramic roofs, koi pond cubemap-blended water, 16× 3D skybox mountains, Rocket Jumper POV, and TF2 HUD.

![koth_suijin courtyard comparison](comparisons/koth_suijin_courtyard.jpg)

### `koth_suijin` — Spectated `OBS_MODE_IN_EYE` & Range Fog
Spectated POV viewmodel, glowing lanterns, health/ammo pickups, and Source PS2b squared range fog.

![koth_suijin spectate comparison](comparisons/koth_suijin_spectate.jpg)

### `pl_swiftwater_final1` — Outdoor Displacements & Control Point Hologram
Sunlit `$ssbump` grass displacements, `cappoint_hologram` (`Additive` + `Mod2x`), and payload cart.

![pl_swiftwater_final1 outdoor comparison](comparisons/pl_swiftwater_outdoor.jpg)

---

## Known Parity Differences & Scope Limits

These differences are expected given `.dem` format limits and current viewer scope:

- **War Paints & Unusual Effects**: Steam Item Schema War Paint textures and Unusual particle effects are not embedded in `.dem` files; weapons render with their stock models/materials and cosmetic Unusual particles are omitted.
- **`cl_interp` Timing Offset**: Live combat animations, particles, and projectiles may differ by `1–6` ticks relative to live TF2 client playback due to client-side `cl_interp` buffering.
- **Spy Cloak**: Fully cloaked (`TF_COND_STEALTHED`) non-POV players are hidden at draw submission rather than rendered through a refractive cloak shader pass.
- **Whitelisted Combat Particles**: `demforge-view` simulates 12 whitelisted combat PCF packs (explosions, flamethrowers, Phlogistinator, burning players, rocket trails, Dragon's Fury, crits, muzzle flashes, bullet tracers, Medigun beams). Ambient map particles, blood/impact decals, and hat particles are not simulated.
- **Facial Flexes & Lower LODs**: StudioMDL loads LOD 0 without facial flex morphs (`flexdesc`).
- **`tf/custom/`**: Custom VPKs or loose asset overrides under `tf/custom/` are intentionally not mounted; only BSP `LUMP_PAKFILE`, stock TF2/HL2 VPKs, and `tf/` / `tf/download/` are read.
