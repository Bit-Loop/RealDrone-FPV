# `src/hosts/rdr2_rage/` — *Red Dead Redemption 2* Host Shim (RAGE / Vulkan & DX12)

Runs on **CCD0** alongside *Red Dead Redemption 2*:
- Native `ScriptHookRDR2` `.asi` connected via locked DDR5 shared memory to `libfpv-hetero`.
- Anchors Arthur/John while holding secondary RAGE streaming focus (`SET_FOCUS_POS_AND_VEL`) on the quadcopter; maps NPC/lawmen gunfire hitscan into per-blade/frame structural damage.
- Streams RAGE static collision bounds, foliage canopy drag/twig-strike tags, dynamic trains/wagons, weather gusts, canyon thermals, and river/waterfall boundary velocities into CCD1 & the $256^3$ outer LBM grid.
- Writes RAGE **TAA Responsive Stencil** for "Props in View" ghosting immunity.
