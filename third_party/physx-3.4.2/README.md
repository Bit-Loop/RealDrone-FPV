# NVIDIA PhysX 3.4.2 Public Headers (Cyberpunk 2077 2.31 ABI-Aligned)

Extracted from [`NVIDIAGameWorks/PhysX-3.4`](https://github.com/NVIDIAGameWorks/PhysX-3.4) at commit `5e42a5f112351a223c19c17bb331e6c55037b8eb` ("PhysX 3.4, APEX 1.4 patch release @25354359"): `PhysX_3.4/Include` and `PxShared/include` only (`2.3 MiB`, excluding `2.77 GB` of legacy platform binaries). Licensed under **BSD-3-Clause**; see [`LICENSE.md`](LICENSE.md) and individual header notices.

## REDengine 4 (`PhysX3_x64.dll`) Vtable Alignment Note

*Cyberpunk 2077* (`PhysX3_x64.dll`, PE timestamp `0x64c978b4`, image size `0x281000`, FileVersion `"3.4.2.0"`) ships a modified 3.4.2 build whose `PxShape` interface has **38 virtual methods** rather than NVIDIA's public 37: slot 6 (immediately after `acquireReference()`) is `virtual PxU32 getReferenceCount() const = 0;`.

`PhysX_3.4/Include/PxShape.h` includes that single pure-virtual slot declaration (as audited by [`ItzBloxy/CyberCraft`](https://github.com/ItzBloxy/CyberCraft)) so every `PxShape` method from slot 6 onward (`getGeometryType`, `getGeometry`, `getLocalPose`, `getQueryFilterData`, `getMaterials`, `getFlags`) lands on the exact binary slot in `Cyberpunk2077.exe`. All other headers are unmodified. See [`docs/ABI_AUDIT_LOG.md`](../../docs/ABI_AUDIT_LOG.md) for the full vtable & RVA verification table.
