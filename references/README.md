# Local Reference Implementations (`references/`)

This directory holds untracked (`gitignored`) local checkouts of existing open-source `libfpv` game integrations for architectural study and hook verification:

- `cp2077-fpv/` — `bwcon/cp2077-fpv` (REDengine 4 RTTI & `DynamicEntitySystem` reference)
- `gtave-fpv/` — `bwcon/gtave-fpv` (RAGE DX12 reference)
- `gtaiv-fpv/` — `hammerill/gtaiv-fpv` (RAGE baseline reference)
- `portal-2-fpv/` — `hammerill/portal-2-fpv` (multi-threaded C ABI hook reference)
- `rdr2-fpv-release/` — Unpacked `rdr2-fpv.zip` distribution structure

Run `./scripts/bootstrap_all.sh` from the repository root to populate or update these directories.
