# `src/daemon/` — CCD1 Topology Orchestrator & Scalable `8.0 GiB` Large-Page Arena

Owns hardware initialization and asymmetric silicon partitioning for `libfpv-server`:
- Dynamic L3 cache group (`LastLevelCacheIndex` on Win32, `/sys/devices/system/cpu/cpu*/cache/index3/id` on Linux) + primary/SMT sibling discovery (`SetProcessDefaultCpuSets` on CCD0 for host game; `SetThreadSelectedCpuSets` + MMCSS `"Pro Audio"` on CCD1).
- Scalable non-pageable `2 MiB` Large/HugePage DDR5 arena (`8.0 GiB` primary on `>=64 GiB` hosts; automatic 3-tier fallback to `2 GiB` / `1 GiB` / `192 MiB` hot-core `VirtualLock` on 16–32 GB PCs).
- `2.0 GiB` in-memory `64 kHz` Instant Rewind (`F9`) snapshot ring + lossless `8 kHz` `.bbl` Blackbox flight recorder (`FpvBlackboxRing`) & `ws://localhost:5761` Betaflight Configurator bridge (`Core 15`).
