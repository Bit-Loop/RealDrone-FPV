# `src/firmware_hil/` — Firmware-in-the-Loop & ExpressLRS Radio Bus (`Core 9`)

Isolated on Core 9 (SMT parked) to shield Core 8's branch predictor from branch-dense flight-controller firmware C code:
- Steps real **Betaflight 2025.12 (`SimITL`)** or **`BossHobby/QUICKSILVER` SITL** at `2 / 4 / 8 kHz` (`500 / 250 / 125 µs`) with quantized 11-bit DShot (`48–2047`) and bidirectional eRPM/EDT telemetry.
- Polls EdgeTX radios at `1,000 Hz` via `SDL3` / `hidapi` and latches discrete `125–1,000 Hz` ExpressLRS/CRSF packets (`150/250/333/500/F1000` Hz + packet-drop/jitter injection) to drive authentic firmware `rc_smoothing`.
