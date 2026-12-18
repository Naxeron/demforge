# demforge

From-scratch, zero-dependency Rust bitstream parser and highlight analyzer for live **Team Fortress 2** (`.dem`, demo protocol 3 / network protocol 24).

## Architecture

- [`src/bitreader.rs`](src/bitreader.rs) — Zero-copy, arbitrary-bit-offset LSB-first `BitReader` backed by a 16-byte tail-padded buffer (`PaddedBuf`) so 1..=56-bit reads compile to a single unaligned `u64` load + shift + mask, and bit-aligned/unaligned `sub_reader()` views allocate nothing.
- [`src/demo.rs`](src/demo.rs) — Zero-copy `HL2DEMO` container header & outer frame streamer (`dem_signon`, `dem_packet`, `dem_datatables`, `dem_stringtables`, `dem_usercmd`, `dem_consolecmd`, `dem_synctick`, `dem_stop`).
- [`src/netmsg.rs`](src/netmsg.rs) — Source Protocol 24 net-message framing (`net_*` / `svc_*`) with O(1) payload skipping in `--fast` mode.
- [`src/stringtable.rs`](src/stringtable.rs) — `dem_stringtables`, `svc_CreateStringTable`, and `svc_UpdateStringTable` with built-in pure-Rust **Snappy (`SNAP`)** and **LZSS** decompressors, TF2 `player_info_t` (`userinfo`), and `instancebaseline` extraction.
- [`src/gameevent.rs`](src/gameevent.rs) — `svc_GameEventList` schema decoder and integer-dispatched `svc_GameEvent` parser.
- [`src/datatable.rs`](src/datatable.rs) — `dem_datatables` parser, Valve-exact `SendTable` hierarchy flattener + pairwise `SPROP_CHANGES_OFTEN` sort, and **4-byte `FastProp`** L1-cache hot-array compilation that collapses untracked fixed-width props into a single `bit_pos += n`.
- [`src/entity.rs`](src/entity.rs) — Bit-exact `svc_PacketEntities` delta decoder tracking `CTFPlayer`, `CWeaponMedigun`, and `CTFProjectile_*` while skipping ~98% of untracked properties with zero heap allocations.
- [`src/analyzer.rs`](src/analyzer.rs) & [`src/export.rs`](src/export.rs) — Highlight detector (multi-kills, true airshots, mid-air headshots, entity-verified uber drops, aim flick headshots, long-range directs, market gardens), clip clustering, native TF2 `.vdm` auto-jump script generator, and JSON timeline exporter.

## Usage

```bash
cargo build --release

# Full spatial highlight scan (POV player only) across your TF2 demos folder
./target/release/demforge --pov ~/.local/share/Steam/steamapps/common/Team\ Fortress\ 2/tf/demos

# Ultra-fast event-only scan across a folder (skips PacketEntities)
./target/release/demforge --fast --bench /path/to/demos

# Export a JSON timeline and native TF2 .vdm auto-jump scripts
./target/release/demforge --pov --json timeline.json --vdm ./vdm_out /path/to/demos
```
