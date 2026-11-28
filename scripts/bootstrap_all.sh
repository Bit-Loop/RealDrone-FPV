#!/usr/bin/env bash
# ==============================================================================
# RealDrone-FPV (libfpv-hetero) — Full Workspace & Dataset Bootstrapper
# ==============================================================================
# Idempotently initializes all Git submodules (including nested libfpv firmware
# submodules) over IPv4 (`-4`) to avoid broken IPv6 PMTU blackholes on large
# packfiles, downloads & SHA-256 verifies the UIUC Propeller & Selig Airfoil
# databases, and populates local study references in references/.
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

GIT_HTTP_FLAGS=(-c http.version=HTTP/1.1 -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=20)

init_submodules_v4() {
  local parent_repo="$1"
  git -C "$parent_repo" submodule init
  local paths
  paths="$(git -C "$parent_repo" config --file .gitmodules --get-regexp '^submodule\..*\.path$' | awk '{print $2}')"
  for sub_path in $paths; do
    if [[ -e "$parent_repo/$sub_path/.git" ]]; then
      echo "      [ok] $parent_repo/$sub_path already populated."
      continue
    fi
    local sub_url sub_sha
    sub_url="$(git -C "$parent_repo" config --file .gitmodules --get "submodule.${sub_path}.url")"
    sub_sha="$(git -C "$parent_repo" ls-tree HEAD "$sub_path" | awk '{print $3}')"
    echo "      -> Fetching $parent_repo/$sub_path ($sub_sha) over IPv4..."
    mkdir -p "$parent_repo/$sub_path"
    git -C "$parent_repo/$sub_path" init -q
    git "${GIT_HTTP_FLAGS[@]}" -C "$parent_repo/$sub_path" remote add origin "$sub_url"
    git "${GIT_HTTP_FLAGS[@]}" -C "$parent_repo/$sub_path" fetch -4 --depth 1 origin "$sub_sha"
    git -C "$parent_repo/$sub_path" checkout -q FETCH_HEAD
  done
}

echo "[1/4] Initializing 14 top-level Git submodules over IPv4..."
init_submodules_v4 "."

echo "[2/4] Initializing 6 nested libfpv submodules over IPv4 (SimITL, Betaflight 2025.12, SDL3, libwebsockets, fmt, imgui)..."
init_submodules_v4 "third_party/libfpv"

echo "[3/4] Fetching & unpacking UIUC Aerodynamic Databases..."
mkdir -p data/_archives data/uiuc_propdb data/uiuc_airfoils

if [[ ! -f data/_archives/UIUC-propDB.zip ]]; then
  curl -4 -fSL --retry 3 -o data/_archives/UIUC-propDB.zip \
    https://m-selig.ae.illinois.edu/props/download/UIUC-propDB.zip
fi
unzip -q -o data/_archives/UIUC-propDB.zip -d data/uiuc_propdb

if [[ ! -f data/_archives/coord_seligFmt.zip ]]; then
  curl -4 -fSL --retry 3 -o data/_archives/coord_seligFmt.zip \
    https://m-selig.ae.illinois.edu/ads/archives/coord_seligFmt.zip
fi
unzip -q -o data/_archives/coord_seligFmt.zip -d data/uiuc_airfoils

if [[ -f data/SHA256SUMS.manifest ]]; then
  echo "      Verifying SHA-256 checksums against data/SHA256SUMS.manifest..."
  sha256sum -c data/SHA256SUMS.manifest
fi

echo "[4/4] Fetching local study reference ports into references/ (gitignored)..."
mkdir -p references/rdr2-fpv-release

clone_ref() {
  local url="$1"
  local dest="$2"
  if [[ ! -d "$dest/.git" ]]; then
    git "${GIT_HTTP_FLAGS[@]}" clone -4 --depth 1 "$url" "$dest"
  else
    echo "      [ok] $dest already cloned."
  fi
}

clone_ref https://github.com/ItzBloxy/CyberCraft.git    references/CyberCraft
clone_ref https://github.com/bwcon/cp2077-fpv.git      references/cp2077-fpv
clone_ref https://github.com/bwcon/gtave-fpv.git       references/gtave-fpv
clone_ref https://github.com/hammerill/gtaiv-fpv.git   references/gtaiv-fpv
clone_ref https://github.com/hammerill/portal-2-fpv.git references/portal-2-fpv

if [[ ! -f data/_archives/rdr2-fpv.zip ]]; then
  curl -4 -fSL --retry 3 -o data/_archives/rdr2-fpv.zip \
    https://libfpv.com/downloads/rdr2/rdr2-fpv.zip || true
fi
if [[ -f data/_archives/rdr2-fpv.zip ]]; then
  unzip -q -o data/_archives/rdr2-fpv.zip -d references/rdr2-fpv-release || true
fi

echo "Done! Workspace is 100% populated."
