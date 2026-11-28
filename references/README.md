# Local Reference Implementations (`references/`)

This directory holds untracked (`gitignored`) local checkouts of open-source projects used for binary ABI auditing and hook study:

- `CyberCraft/` — `ItzBloxy/CyberCraft` (REDengine 4 `PhysX3_x64.dll` 3.4.2 ABI audit, `PxShape` slot-6 layout & `1,024 m` Scene 0 origin verification)
- `cp2077-fpv/` — `bwcon/cp2077-fpv` (REDengine 4 RTTI & `DynamicEntitySystem` baseline reference)
- `gtave-fpv/` — `bwcon/gtave-fpv` (RAGE DX12 reference)
- `gtaiv-fpv/` — `hammerill/gtaiv-fpv` (RAGE baseline reference)
- `portal-2-fpv/` — `hammerill/portal-2-fpv` (multi-threaded C ABI hook reference)
- `rdr2-fpv-release/` — Unpacked `rdr2-fpv.zip` distribution structure

Run `./scripts/bootstrap_all.sh` from the repository root to populate or refresh these directories.
