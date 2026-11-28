# `src/firmware_hil/` — Multi-Rate `SimITL` (Betaflight 2025.12), `QUICKSILVER` Shim & ELRS Gate (`Core 9`)

Isolated on Core 9 (SMT parked) behind the C11 `FpvFirmwareVTable`:
- **Primary Backend (`SimITL` / Betaflight 2025.12):** Patches `TASK_GYROPID_DESIRED_PERIOD` (`250` -> `125`) to support integer-exact `8,000 Hz` (`ICM-42688-P`, $D=8$, `125 µs`) and `3,200 Hz` (`BMI270`, $D=20$, alternating `312/313 µs` on `BF::micros_passed`) with bidirectional ESC eRPM telemetry (`useDshotTelemetry`) and lossless `8 kHz` `.bbl` output (`FpvBlackboxRing`).
- **Asynchronous ExpressLRS Gate (`125–1,000 Hz`):** Polls `SDL3` / `hidapi` at `1,000 Hz`, quantizes sticks to 11-bit CRSF steps (`172..1811`), and gates `SimITL`'s patched `rxRcFrameStatus` (`RX_FRAME_COMPLETE`, `RX_FRAME_PENDING`, `RX_FRAME_DROPPED`) + `bfb_rc_link_stats` with configurable crystal drift & jitter.
- **Stage 4 Optional Backend (`BossHobby/QUICKSILVER`):** Portable C11 `quicksilver_sitl_shim.c` replacing upstream POSIX-only `src/io/simulator.c` (`shm_open`), mapping all 12 AUX channels (`state.aux[0..11]`).
