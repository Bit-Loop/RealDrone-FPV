#!/usr/bin/env bash
# ==============================================================================
# RealDrone-FPV — Heterogeneous Host Silicon & Memory Readiness Diagnostic
# ==============================================================================
# Audits Dual-CCD L3 cache groups, primary vs. SMT sibling logical IDs, Zen 5
# AVX-512 ISA extensions, 2 MiB HugePage / memlock limits (8.0 GiB primary arena
# on >=64 GiB hosts), and NVIDIA Blackwell (sm_120) CUDA readiness.
# ==============================================================================
set -euo pipefail

echo "======================================================================"
echo " RealDrone-FPV (libfpv-hetero) Hardware Topology Audit"
echo "======================================================================"

echo -e "\n[1] CPU Model & AVX-512 Capabilities:"
grep -m1 "model name" /proc/cpuinfo | sed 's/.*: /  Model       : /'
if grep -q "avx512f" /proc/cpuinfo; then
  echo -n "  AVX-512 ISA : "
  grep -m1 "^flags" /proc/cpuinfo | tr ' ' '\n' | grep "^avx512" | tr '\n' ' '
  echo ""
else
  echo "  AVX-512 ISA : NOT DETECTED (Will use 2x8 float AVX2 fallback)"
fi

echo -e "\n[2] L3 Cache Domains (CCD0 vs. CCD1) & Primary/SMT Pairing:"
for l3_id in 0 1; do
  primaries=()
  siblings=()
  for cpu_dir in /sys/devices/system/cpu/cpu[0-9]*; do
    [[ -f "$cpu_dir/cache/index3/id" ]] || continue
    cid="$(cat "$cpu_dir/cache/index3/id")"
    [[ "$cid" == "$l3_id" ]] || continue
    cpu_num="${cpu_dir##*/cpu}"
    sib_list="$(cat "$cpu_dir/topology/thread_siblings_list")"
    first_sib="${sib_list%%[,-]*}"
    if [[ "$cpu_num" == "$first_sib" ]]; then
      primaries+=("$cpu_num")
    else
      siblings+=("$cpu_num")
    fi
  done
  if ((${#primaries[@]} > 0)); then
    mapfile -t primaries < <(printf '%s\n' "${primaries[@]}" | sort -n)
  fi
  if ((${#siblings[@]} > 0)); then
    mapfile -t siblings < <(printf '%s\n' "${siblings[@]}" | sort -n)
  fi
  echo "  CCD${l3_id} (L3=${l3_id}) -> Primary Cores: [${primaries[*]:-none}] | SMT Siblings: [${siblings[*]:-none}]"
done

echo -e "\n[3] System RAM, 2 MiB HugePages & mlock Limits (Primary Target: 8,192 MiB Locked Arena on >=64 GiB Hosts):"
awk '/MemTotal|MemAvailable|HugePages_Total|HugePages_Free|Hugepagesize/ {printf "  %-18s %s %s\n", $1, $2, $3}' /proc/meminfo
echo "  ulimit -l (memlock): $(ulimit -l) KB (recommend >= 8388608 KB or 'unlimited' for full 8 GiB mlock)"

echo -e "\n[4] NVIDIA GPU & CUDA Toolkit (Target: sm_120 Blackwell, 8-SM Green Ctx + 30 MiB Persisting L2):"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,driver_version --format=csv,noheader | \
    awk -F', ' '{printf "  GPU         : %s (sm_%s)\n  VRAM        : %s total / %s free\n  Driver      : %s\n", $1, gensub(/\./,"","g",$2), $3, $4, $5}'
else
  echo "  nvidia-smi  : NOT FOUND"
fi

if [[ -x /opt/cuda/bin/nvcc ]]; then
  echo "  CUDA nvcc   : $(/opt/cuda/bin/nvcc --version | awk '/release/ {print $5, $6}')"
elif command -v nvcc >/dev/null 2>&1; then
  echo "  CUDA nvcc   : $(nvcc --version | awk '/release/ {print $5, $6}')"
else
  echo "  CUDA nvcc   : NOT IN PATH"
fi
echo "======================================================================"
