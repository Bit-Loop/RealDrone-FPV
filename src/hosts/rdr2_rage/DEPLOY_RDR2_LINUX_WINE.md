# Deploying `realdrone_rdr2.asi` on Manjaro Linux + Wine (*Red Dead Redemption 2* `1.0.1491.50`)

This guide builds and runs the **Stage 2 Split-Process Hybrid Stack**:
- **CCD1 (Native Linux ELF64 `libfpv-hetero-server`):** Runs 64 kHz AVX-512 BEMT, Betaflight `SimITL`, `32 kHz` Jolt CCD, `8-SM` Blackwell CUDA 13.4 Green Context LBM/RF, and raw `/dev/hidraw*` `1 kHz` EdgeTX USB radio on Linux CPUs `8-15,24-31` (`L3=1`).
- **CCD0 (Wine Win64 `RDR2.exe` + `realdrone_rdr2.asi`):** Runs *Red Dead Redemption 2* (`1.0.1491.50`, `kSettingAPI_Vulkan`, `2560x1440 @ 144 Hz`) pinned to Linux CPUs `0-7,16-23` (`L3=0`), sharing zero-copy physical DDR5 pages via `/dev/shm/realdrone_fpv_shm` <-> `Z:\dev\shm\realdrone_fpv_shm`.

> [!IMPORTANT]
> **Critical Ryzen 9 9950X Linux vs. Windows CPU Numbering Gotcha**
> Linux ACPI MADT lists all 16 primary threads first (`0-15`) and SMT siblings second (`16-31`).
> - **CCD0 (`L3=0`, RDR2 + Wine):** `0-7,16-23`
> - **CCD1 (`L3=1`, `libfpv-hetero-server`):** `8-15,24-31` (hard-realtime threads pin to primary cores `8, 9, 10` with SMT siblings `24, 25, 26` parked).
> Pinning Wine or the daemon to `16-31` on Linux would mix CCD0 SMT siblings with CCD1! Always verify with `lscpu -e=CPU,CORE,L3`.

---

## 1. Prerequisites on Manjaro Linux

Install the MinGW-w64 Win64 cross-compiler and Vulkan shader compiler (if not already installed):

```bash
sudo pacman -S --needed mingw-w64-gcc shaderc glslang vulkan-headers
```

Verify the verified target install (**READ-ONLY audit first**):
- Game executable: `/run/media/bitloop/DREAD/Red Dead Redemption 2/RDR2.exe`
- Expected PE identity: Version `1.0.1491.50`, `PE_timestamp = 0x65eec92e`, `SizeOfImage = 0x7397600`
- Graphics API in `Documents/Rockstar Games/Red Dead Redemption 2/Settings/system.xml`: `kSettingAPI_Vulkan` (`nvngx_dlss.dll` direct — **no** `sl.interposer.dll`).

---

## 2. Compile SPIR-V Shaders for the Post-TAA Vulkan Overlay

```bash
mkdir -p build/shaders
glslc -fshader-stage=vert shaders/fullscreen_tri.vert          -o build/shaders/fullscreen_tri.vert.spv
glslc -fshader-stage=frag shaders/rdr2_rotor_cone.frag         -o build/shaders/rdr2_rotor_cone.frag.spv
glslc -fshader-stage=frag shaders/rdr2_rf_postprocess.frag     -o build/shaders/rdr2_rf_postprocess.frag.spv
```

*(Alternatively, `glslangValidator -V <src> -o <out.spv>` produces equivalent SPIR-V.)*

---

## 3. Cross-Compile `realdrone_rdr2.asi` (Win64 PE DLL)

### Option A: Direct `x86_64-w64-mingw32-g++` Invocation

```bash
mkdir -p build/win64_rdr2

# 1. Build MinHook static objects
x86_64-w64-mingw32-gcc -O2 -Ithird_party/minhook/include -Ithird_party/minhook/src \
  -c third_party/minhook/src/buffer.c \
     third_party/minhook/src/hook.c \
     third_party/minhook/src/trampoline.c \
     third_party/minhook/src/hde/hde64.c
mv buffer.o hook.o trampoline.o hde64.o build/win64_rdr2/

# 2. Build realdrone_rdr2.asi (MIT OR GPL-3.0 client shim)
x86_64-w64-mingw32-g++ -std=c++20 -O2 -shared -Wall -Wextra \
  -DWIN32_LEAN_AND_MEAN -DNOMINMAX \
  -Iinclude \
  -Isrc/hosts/rdr2_rage \
  -Ithird_party/ScriptHookRDR2-SDK/inc \
  -Ithird_party/minhook/include \
  -Ithird_party/Vulkan-Headers/include \
  src/hosts/rdr2_rage/wine_shm_client.cpp \
  src/hosts/rdr2_rage/rdr2_world_streamer.cpp \
  src/hosts/rdr2_rage/rdr2_vulkan_hook.cpp \
  src/hosts/rdr2_rage/asi_main.cpp \
  build/win64_rdr2/buffer.o \
  build/win64_rdr2/hook.o \
  build/win64_rdr2/trampoline.o \
  build/win64_rdr2/hde64.o \
  third_party/ScriptHookRDR2-SDK/lib/ScriptHookRDR2.lib \
  -lvulkan-1 -static-libgcc -static-libstdc++ \
  -o build/win64_rdr2/realdrone_rdr2.asi
```

### Option B: CMake MinGW-w64 Toolchain (or Native MSVC)

Pass `-DCMAKE_SYSTEM_NAME=Windows -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++` (or build on Windows with MSVC 2022 `x64` toolchain) to compile the `realdrone_rdr2` ASI target.

---

## 4. Manual Deployment into the Game Directory

Copy these files manually into `/run/media/bitloop/DREAD/Red Dead Redemption 2/` (back up any existing ASI loader first):

1. `dinput8.dll` (ScriptHookRDR2 / Ultimate ASI Loader)
2. `ScriptHookRDR2.dll` (matching `1.0.1491.50` — AB ScriptHookRDR2 or ScriptHookRDR2 V2)
3. `build/win64_rdr2/realdrone_rdr2.asi`
4. `build/shaders/*.spv` into `<RDR2_DIR>/realdrone_shaders/`

Verify Wine exposes Linux `/dev/shm` at `Z:\dev\shm`:
```bash
ls -la /dev/shm/
```
Wine maps host `/` to `Z:\` by default (`dosdevices/z: -> /`), so `CreateFileW(L"Z:\\dev\\shm\\realdrone_fpv_shm", ...)` + `CreateFileMappingW` + `MapViewOfFile` maps the **exact same physical DDR5 pages** as Linux `shm_open("/realdrone_fpv_shm")` with zero kernel copy and zero socket latency.

---

## 5. Two-Terminal Launch Procedure (CCD1 Daemon + CCD0 Wine)

### Terminal 1 — Start Native Linux `libfpv-hetero-server` on CCD1 (`L3=1`)

```bash
# Optional one-time RT hugepage / memlock setup (recommended for 8 GiB non-pageable DDR5 arena):
# sudo ./scripts/configure_linux_rt_arena.sh --apply

# Discover CCD1 dynamically and launch daemon (CPUs 8-15,24-31 on 9950X):
CCD1_CPUS=$(for c in /sys/devices/system/cpu/cpu[0-9]*; do \
    [ "$(cat "$c/cache/index3/id" 2>/dev/null)" = "1" ] && basename "$c" | sed 's/cpu//'; \
  done | paste -sd,)
taskset -c "$CCD1_CPUS" ./build/libfpv-hetero-server --shm /dev/shm/realdrone_fpv_shm
```

Verify `/dev/shm/realdrone_fpv_shm` appears immediately and `libfpv_hetero_server` reports `8-SM Green Context` + `12 MiB` L2 pinning active.

### Terminal 2 — Launch *Red Dead Redemption 2* on CCD0 (`L3=0`) via Wine

```bash
CCD0_CPUS=$(for c in /sys/devices/system/cpu/cpu[0-9]*; do \
    [ "$(cat "$c/cache/index3/id" 2>/dev/null)" = "0" ] && basename "$c" | sed 's/cpu//'; \
  done | paste -sd,)

cd "/run/media/bitloop/DREAD/Red Dead Redemption 2"
WINEDLLOVERRIDES="dinput8=n,b" \
REALDRONE_SHM_PATH="Z:\\dev\\shm\\realdrone_fpv_shm" \
taskset -c "$CCD0_CPUS" wine RDR2.exe
```

*(For Steam/Proton, set Launch Options to: `WINEDLLOVERRIDES="dinput8=n,b" taskset -c 0-7,16-23 %command%`.)*

---

## 6. In-Game Hotkeys & Safety Cleanup

| Key | Action |
| :--- | :--- |
| **`F7`** | Launch / toggle FPV flight (anchors & freezes Arthur safely, engages `SET_FOCUS_POS_AND_VEL` dual-focus streaming & `START_SHAPE_TEST_CAPSULE` lookahead fan) |
| **`F8`** | Cycle post-TAA Vulkan overlay mode: **Analog 5.8 GHz NTSC** -> **HDZero 36-Slice** -> **Clean HD OSD** -> **Off** |
| **`F9`** | Trigger **F9 Instant Rewind** (rolls back 64 kHz physics/wake snapshot in DDR5 with zero loading screen) |
| **`R`** | Respawn quadcopter at Arthur's launch pad (clears blade damage & resets pose) |
| **`F`** | Pilot-return / recall to Arthur (invokes `CLEAR_HD_AREA` + `CLEAR_FOCUS` `0x86CCAF7CE493EFBE` + `SET_FOCUS_ENTITY` `0x955AEDD58F4BD309`, unfreezes ped) |

On normal exit, recall, or abnormal `DLL_PROCESS_DETACH`, `Rdr2WorldStreamer::ForceEmergencyCleanup()` unconditionally calls `CLEAR_FOCUS()` and restores Arthur's entity focus so RAGE world streaming never stalls.
