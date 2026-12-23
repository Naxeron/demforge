# Visual Parity (`TF2 mastercomfig ultra` vs `demforge-view`)

Side-by-side captures comparing stock Team Fortress 2 running **mastercomfig `ultra`** (`mat_hdr_level 2`, `mat_bumpmap 1`, `mat_specular 1`, `mat_forceaniso 16`, `fov_desired 90`, `viewmodel_fov 70`, `cl_hud_playerclass_use_playermodel 1`, true-paused at exact zero-remainder integer ticks via `host_framerate 0.015` + `demo_interpolateview 0` + `demo_pause`) against **`demforge-view`** (`--hud vanilla --cl-interp 0.0`, matching `--hud-minmode`, `--match-hud`, and exact borderless resolution; live unpaused playback uses `--cl-interp 0.015152`) on the exact same `.dem` ticks.

---

## Comparisons

### `pl_pier` — Match HUD, Team-Colored `CMainTargetID` & Friendly Cloak Refraction
Top Casual Match HUD (`CTFMatchSummary` class portraits, health bars, respawn timers & team round timer), team-colored translucent `CMainTargetID` (`Random Cap`, `SpectatorGUIHealth`-shifted `TanLight` label), Fresnel/refract friendly Spy cloak, live 3D Demoman portrait, killstreak meter, payload bar, and killfeed.

![pl_pier match hud and targetid comparison](comparisons/pl_pier_targetid.jpg)

### `cp_outpost` — Match HUD, PCHIP `OBS_MODE_IN_EYE` Spectator POV, Festivizers & X-Ray Outlines
Post-death first-person spectating anchored to PCHIP-smoothed player tracks at exact per-class standing eye height, bone-merged weapon Festivizer lights (`is_festivized` / `attached_models_festive`), `CSpectatorTargetID` with killstreak chevron (`Kyoko Kirigiri`), `ReinforcementsLabel` respawn timer, occluded team X-Ray glow outlines & floating health labels, and Match HUD portrait bar.

![cp_outpost spectate and match hud comparison](comparisons/cp_outpost_spectate.jpg)

### `pl_citadel` — Killstreaks, Killfeed, Teleporter Rings & Payload Recede
Top-center `HudKillStreakNotice` banner, localized objective defense notice (`defended A`), killstreak chevrons (`5 >`), live 3D class portrait (`CTFPlayerModelPanel`), `particles/teleport_status.pcf` rising teleporter rings, Payload `15` recede countdown, and weapon-specific `+` crosshair.

![pl_citadel killstreak comparison](comparisons/pl_citadel_killstreak.jpg)

### `pl_citadel` — Hardware `Multiply` Sniper Scope & Animated Charge Gauge
4-quadrant `$refracttinttexture` Sniper scope lens, `UnlitTwoTexture` + `CProxySniperRifleCharge` additive scrolling charge gauge (`HudScopeCharge`), reticle crosshair, and local `dneg` killfeed badge.

![pl_citadel sniper scope comparison](comparisons/pl_citadel_scope.jpg)

### `cp_hadal` — BSP-Packed Custom CP Pyramid & Demoman Stance
Multi-row `m_pszCapLayoutInHUD` (`3,0 1 2`) layout with BSP `LUMP_PAKFILE` custom `CORE` / `A` / `B` / `C` icons and overlays, third-person Demoman Loch-n-Load + Chargin' Targe pose, and suicide killfeed notice.

![cp_hadal pyramid comparison](comparisons/cp_hadal_pyramid.jpg)

### `cp_sunshine` — Stand-On-Point Circular Progress Ring & Capping Swipe
`ControlPointProgressBar` teardrop with Valve's clockwise reversed pie ring, `x3` capper counter, `CControlPointIconCapArrow` swipe on mid, 5CP lock states, and HDR auto-exposure.

![cp_sunshine capture ring comparison](comparisons/cp_sunshine_capring.jpg)

### `koth_harvest_final` — Directional Damage Arc, Crit Killfeed & Combat Pose
Rotated additive `VGUI/damageindicator` arc from `svc_UserMessage` `Damage`, jumping Demoman Grenade Launcher pose, crit-glow local killfeed notice, floating 3D damage number, and `$detailblendmode 5` glowing pumpkins.

![koth_harvest combat comparison](comparisons/koth_harvest_combat.jpg)

### `cp_snakewater_final1` — 5CP Midfight, Multi-Directional Damage Arcs & Cables
Simultaneous `HudDamageIndicator` arcs, static `move_rope` catenary cables, 3D skybox lighting, weapon-specific circle crosshair, and 5CP lock bar.

![cp_snakewater mid comparison](comparisons/cp_snakewater_mid.jpg)

### `pl_barnblitz` — War Paints, Indoor Barn Lighting, Volumetrics & 3D Class Portrait
Native `proto_defs.vpd` War Paint synthesis (Field-Tested BLU Gift Wrapped Iron Bomber with preserved alpha phong mask), 4-layer VRAD `$ssbump` concrete, volumetric `point_spotlight` beams, `env_sprite` halos, live 3D HUD class portrait (`CTFPlayerModelPanel`), Healer `CSecondaryTargetID` box, payload `x2` cart bar, and killstreak killfeed.

![pl_barnblitz indoor comparison](comparisons/pl_barnblitz_barn.jpg)

### `pl_barnblitz` — Entity Glow Outlines, War Paints, Spectator X-Ray Labels & Decals
Valve `CGlowObjectManager` 2-pass soft occluded entity outlines (including friendly cloaked Spies), synthesized Secretly Serviced Stickybomb Launcher War Paint, `CTFHudSpectatorExtras` floating team-colored names & health bars, `CTETFBlood` projected blood splatters on concrete, `CTETFExplosion` snow blast scorches, and class-filtered dropped-weapon highlights.

![pl_barnblitz xray comparison](comparisons/pl_barnblitz_xray.jpg)

### `pl_swiftwater_final1` — Bumped Metal, Building Destruction & Damage Indicator
Indoor 3D bumped diamond-plate metal (`$bumpmap`), `$selfillum` console details, directional red damage arc, and `object_destroyed` killfeed (`Sentry Gun`).

![pl_swiftwater_final1 indoor comparison](comparisons/pl_swiftwater_indoor.jpg)

### `pl_swiftwater_final1` — Outdoor Displacements, Killstreaks & Payload
Sunlit `$ssbump` grass displacements, `cappoint_hologram` (`Additive` + `Mod2x`), payload cart, Demoman stickies HUD, and multi-row killstreak feed (`1 >`, `2 >`, `6 >`).

![pl_swiftwater_final1 outdoor comparison](comparisons/pl_swiftwater_outdoor.jpg)

### `koth_suijin` — Courtyard, Water, 3D Skybox & KOTH HUD
Cherry blossoms, ceramic roofs, koi pond cubemap-blended water, 16× 3D skybox mountains, Rocket Jumper POV, KOTH timers, and dying-pulse health cross.

![koth_suijin courtyard comparison](comparisons/koth_suijin_courtyard.jpg)

### `pl_barnblitz` — Third-Person Players, Cosmetics & Payload
GPU-skinned mercenaries, multi-bone `EF_BONEMERGE` cosmetics, payload cart, snow displacements, and killfeed.

![pl_barnblitz payload comparison](comparisons/pl_barnblitz_payload.jpg)

### `koth_suijin` — Spectated `OBS_MODE_IN_EYE` & Range Fog
Spectated POV viewmodel, glowing lanterns, health/ammo pickups, and Source PS2b squared range fog.

![koth_suijin spectate comparison](comparisons/koth_suijin_spectate.jpg)

---

## Known Parity Differences & Scope Limits

These differences are expected given `.dem` format limits and current viewer scope:

- **Weapon Cosmetics & Unusual Effects**: War Paints (synthesized directly from TF2's `scripts/protodefs/proto_defs.vpd` using per-item wear, seed, and team variables), Festivizer Christmas lights (`attached_models_festive`), Flamethrower pilot lights (`attached_models`), and Australium gold weapon skins (`is_australium_item`) are all rendered on both first-person viewmodels and third-person mercenaries. Cosmetic hat/weapon Unusual particle effects remain omitted.
- **`cl_interp`, `m_flSimulationTime` & Camera Parity**: `--cl-interp <sec>` reproduces Source's split clock (`C_BaseEntity::Interpolate`: un-delayed POV camera/HUD/viewmodel vs. remote players & projectiles interpolated by `TIME_TO_TICKS(cl_interp) + 1 + sim_lead`), `DT_Local::m_vecPunchAngle` recoil, exact `GetChaseCamViewOffset` (`72/45 HU`), and `m_bDuckJumpInterp` mid-air crouch-jump bone Z smoothing (`±20 HU` over `0.15 s`). Client-side transient FX (e.g., individual particle turbulence and gib/ragdoll physics) may still show minor per-frame variance.
- **Spy Cloak**: Cloaked (`TF_COND_STEALTHED`) Spies render through a dedicated Valve `VertexLitGeneric` cloak pass (`m_flInvisibility` refraction/Fresnel shimmer, team tint, bump-blended damage/bump flicker, and Dead Ringer flame/smoke hiding) for friendly, spectated, and fading enemy Spies, while fully cloaked enemy Spies are hidden in POV mode.
- **Combat Particles, Decals & Ragdolls**: `demforge-view` simulates 13 whitelisted TF2 PCF packs (explosions, flamethrowers, Phlogistinator, burning players, rocket trails, Dragon's Fury, crits, muzzle flashes, bullet tracers, Medigun beams, and teleporter rings), projects `CTETFBlood` splatters & `CTETFExplosion` scorch marks onto BSP surfaces, and settles non-gib `CTFRagdoll` corpses onto floors/slopes. Ambient map particles and hat Unusual particles are not simulated.
- **Facial Flexes & Lower LODs**: StudioMDL loads LOD 0 without facial flex morphs (`flexdesc`).
- **3D World Assets vs Custom HUDs**: Custom VGUI2 HUDs under `tf/custom/` are fully supported via `--hud auto` or `--hud <name>`, while 3D world/model rendering intentionally reads only BSP `LUMP_PAKFILE`, stock TF2/HL2 VPKs, and loose `tf/` / `tf/download/` assets.
