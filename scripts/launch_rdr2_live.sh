#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later OR MIT
# RealDrone-FPV (libfpv-hetero) — Unsandboxed Proton Experimental + CCD1 Split-Process Launcher
#
# Runs:
#   - CCD1 (L3=1): Native Linux libfpv-hetero-server (64 kHz AVX-512 BEMT + 8-SM RTX 5070 LBM/RF
#                  + 32 kHz Jolt CCD + Farassat 1A PipeWire audio + EdgeTX/Gamepad hot-plug)
#   - CCD0 (L3=0): Unsandboxed Proton Experimental (direct `proton run`, bypassing Steam's
#                  pressure-vessel/bwrap sandbox so /dev/shm/realdrone_fpv_shm maps zero-copy
#                  at Z:\dev\shm\realdrone_fpv_shm!)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RDR2_DIR="${RDR2_DIR:-/run/media/bitloop/DREAD/Red Dead Redemption 2}"
COMPAT_DATA="${STEAM_COMPAT_DATA_PATH:-$HOME/.local/share/Steam/steamapps/compatdata/2253794862}"
STEAM_ROOT="${STEAM_COMPAT_CLIENT_INSTALL_PATH:-$HOME/.local/share/Steam}"
PROTON_DIR="${PROTON_DIR:-$STEAM_ROOT/steamapps/common/Proton - Experimental}"
SHM_POSIX="${REALDRONE_SHM_POSIX:-/dev/shm/realdrone_fpv_shm}"
SHM_WINE="${REALDRONE_SHM_PATH:-Z:\\dev\\shm\\realdrone_fpv_shm}"
DAEMON_BIN="$REPO_ROOT/build/libfpv-hetero-server"

# Fallback to Proton 11.0 if Proton - Experimental is unavailable
if [[ ! -x "$PROTON_DIR/proton" ]]; then
  PROTON_DIR="$STEAM_ROOT/steamapps/common/Proton 11.0"
fi

if [[ ! -x "$DAEMON_BIN" ]]; then
  echo "[error] $DAEMON_BIN not found. Build first: cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j" >&2
  exit 1
fi
if [[ ! -f "$RDR2_DIR/Launcher.exe" ]]; then
  echo "[error] RDR2 Launcher.exe not found at: $RDR2_DIR/Launcher.exe (is DREAD mounted?)" >&2
  exit 1
fi
if [[ ! -x "$PROTON_DIR/proton" ]]; then
  echo "[error] Proton binary not found at: $PROTON_DIR/proton" >&2
  exit 1
fi

# Dynamically discover Ryzen Dual-CCD L3 domains (Linux ACPI MADT safe — never hardcodes CPU ranges!)
discover_l3_cpus() {
  local target_l3="$1"
  local list=""
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    if [[ -r "$c/online" ]] && [[ "$(cat "$c/online")" == "0" ]]; then
      continue
    fi
    local id_file="$c/cache/index3/id"
    if [[ -r "$id_file" ]] && [[ "$(cat "$id_file")" == "$target_l3" ]]; then
      local num="${c##*/cpu}"
      list="${list:+$list,}$num"
    fi
  done
  echo "$list"
}

CCD0_CPUS="$(discover_l3_cpus 0)"
CCD1_CPUS="$(discover_l3_cpus 1)"
echo "[RealDrone-FPV] Dual-CCD topology: CCD0(RDR2/Proton)=[$CCD0_CPUS] | CCD1(Daemon)=[$CCD1_CPUS]"
echo "[RealDrone-FPV] Proton (unsandboxed, no bwrap): $PROTON_DIR ($(cat "$PROTON_DIR/version" 2>/dev/null || echo unknown))"
echo "[RealDrone-FPV] Zero-copy SHM: $SHM_POSIX <-> $SHM_WINE"
echo "[RealDrone-FPV] Controls: F7=Launch FPV | F8=Analog/HDZero/Clean | F9=Rewind | R=Respawn | F=Recall"
echo "[RealDrone-FPV] Gamepad (Mode 2): L-Stick=Thr/Yaw | R-Stick=Pitch/Roll | A/Start=Arm | Y/LB=LEVEL/ACRO/3D | B=Rewind | X=Respawn"
echo "[RealDrone-FPV] Keyboard fallback: W/S=Thr | A/D=Yaw | Arrows=Pitch/Roll | Space=Arm | Tab=LEVEL/ACRO/3D"

DAEMON_PID=""
cleanup() {
  if [[ -n "$DAEMON_PID" ]] && kill -0 "$DAEMON_PID" 2>/dev/null; then
    echo "[RealDrone-FPV] Stopping libfpv-hetero-server (PID $DAEMON_PID)..."
    kill -TERM "$DAEMON_PID" 2>/dev/null || true
    wait "$DAEMON_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# 1. Start native Linux CCD1 daemon (pass extra daemon args via DAEMON_ARGS, e.g. --mode acro --outer-tier high256)
rm -f "$SHM_POSIX"
daemon_extra_args=()
if [[ -n "${DAEMON_ARGS:-}" ]]; then
  read -r -a daemon_extra_args <<< "$DAEMON_ARGS"
fi
if [[ -n "$CCD1_CPUS" ]]; then
  taskset -c "$CCD1_CPUS" "$DAEMON_BIN" --shm "$SHM_POSIX" "${daemon_extra_args[@]}" &
else
  "$DAEMON_BIN" --shm "$SHM_POSIX" "${daemon_extra_args[@]}" &
fi
DAEMON_PID=$!

for _ in $(seq 1 100); do
  if ! kill -0 "$DAEMON_PID" 2>/dev/null; then
    echo "[error] libfpv-hetero-server exited prematurely during startup" >&2
    exit 1
  fi
  [[ -s "$SHM_POSIX" ]] && break
  sleep 0.05
done
if [[ ! -s "$SHM_POSIX" ]]; then
  echo "[error] libfpv-hetero-server did not initialize $SHM_POSIX" >&2
  exit 1
fi

# 2. Launch RDR2 Launcher.exe via unsandboxed Proton on CCD0 (L3=0)
cd "$RDR2_DIR"
export STEAM_COMPAT_DATA_PATH="$COMPAT_DATA"
export STEAM_COMPAT_CLIENT_INSTALL_PATH="$STEAM_ROOT"
export PROTON_HIDE_NVIDIA_GPU=0
export PROTON_ENABLE_NVAPI=1
export WINEDLLOVERRIDES="dinput8=n,b"
export REALDRONE_SHM_PATH="$SHM_WINE"

if [[ -n "$CCD0_CPUS" ]]; then
  taskset -c "$CCD0_CPUS" "$PROTON_DIR/proton" run "$RDR2_DIR/Launcher.exe" \
    -vulkan -USEALLAVAILABLECORES -cpuLoadRebalancing -high -ignorepipelinecache
else
  "$PROTON_DIR/proton" run "$RDR2_DIR/Launcher.exe" \
    -vulkan -USEALLAVAILABLECORES -cpuLoadRebalancing -high -ignorepipelinecache
fi
