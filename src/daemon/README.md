# `src/daemon/` — CCD1 Topology Orchestrator & `4.0 GB` HugePage Arena

Owns hardware initialization and asymmetric silicon partitioning on the AMD Ryzen 9 9950X:
- Dynamic L3 cache group (`CCD1`) + primary/SMT sibling discovery (`sysfs` on Linux, `GetLogicalProcessorInformationEx` on Win32).
- `4,096 MB` non-paged `2 MB` Large/HugePage DDR5 arena (`VirtualAlloc(MEM_LARGE_PAGES) + VirtualLock` / `mmap(MAP_HUGETLB) + mlock`).
- `768 MB` in-memory `64 kHz` Instant Rewind (`F9`) snapshot ring + lossless `8 kHz` `.bbl` Blackbox flight recorder & `ws://localhost:5761` Betaflight Configurator bridge (`Core 15`).
