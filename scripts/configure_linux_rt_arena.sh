#!/usr/bin/env bash
# ==============================================================================
# RealDrone-FPV — Linux 8.0 GiB HugePage & RLIMIT_MEMLOCK Provisioning Helper
# ==============================================================================
# By default, Linux sets RLIMIT_MEMLOCK (`ulimit -l`) to 8,192 KB (8 MiB) and
# HugePages_Total to 0, causing an 8.0 GiB `mmap(MAP_HUGETLB)` or `mlock()`
# arena allocation to fall back to unlocked pages.
#
# Run without arguments to inspect required commands (safe dry-run).
# Pass `--apply` (requires sudo) to allocate 4,096 x 2 MiB = 8,192 MiB HugePages
# for the current boot and install `/etc/security/limits.d/99-realdrone-fpv.conf`.
# ==============================================================================
set -euo pipefail

TARGET_HUGEPAGES=4096          # 4096 * 2 MiB = 8,192 MiB (8.0 GiB on 96 GB DDR5 host)
TARGET_MEMLOCK_KB=12582912     # 12 GiB headroom for 8 GiB arena + CUDA pinned PCIe rings
LIMITS_FILE="/etc/security/limits.d/99-realdrone-fpv.conf"
USER_NAME="${SUDO_USER:-$USER}"

echo "Current HugePages_Total : $(awk '/HugePages_Total:/ {print $2}' /proc/meminfo)"
echo "Current HugePages_Free  : $(awk '/HugePages_Free:/  {print $2}' /proc/meminfo)"
echo "Current ulimit -l       : $(ulimit -l) KB"
echo ""

if [[ "${1:-}" != "--apply" ]]; then
  cat <<EOF
[Dry-Run Mode] To provision the 8.0 GiB (4,096 x 2 MiB) HugePage arena & memlock limits, run:
  sudo $0 --apply

What --apply configures:
  1. sysctl -w vm.nr_hugepages=${TARGET_HUGEPAGES}   (reserves 8,192 MiB of contiguous 2 MiB PMD pages)
  2. Writes ${LIMITS_FILE}:
       ${USER_NAME} soft memlock ${TARGET_MEMLOCK_KB}
       ${USER_NAME} hard memlock ${TARGET_MEMLOCK_KB}
       ${USER_NAME} -    rtprio  95
       ${USER_NAME} -    nice    -20
EOF
  exit 0
fi

if [[ "$EUID" -ne 0 ]]; then
  echo "Error: --apply must be run with sudo." >&2
  exit 1
fi

sysctl -w "vm.nr_hugepages=${TARGET_HUGEPAGES}"
cat > "${LIMITS_FILE}" <<EOF
# RealDrone-FPV (libfpv-hetero) realtime CCD1 & 8.0 GiB locked DDR5 arena limits
${USER_NAME} soft memlock ${TARGET_MEMLOCK_KB}
${USER_NAME} hard memlock ${TARGET_MEMLOCK_KB}
${USER_NAME} -    rtprio  95
${USER_NAME} -    nice    -20
EOF

echo "Configured ${TARGET_HUGEPAGES} x 2 MiB HugePages and wrote ${LIMITS_FILE} (re-login for PAM limits to apply)."
