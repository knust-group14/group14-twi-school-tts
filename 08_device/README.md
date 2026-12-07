# Device folder (Raspberry Pi 5 reader)

Appendix B: Device Build and Field Test Guide (file 09) holds the device plan, the build method and forms A1 to A10.
This folder holds the files you use on the Pi.

| File | Purpose |
|---|---|
| `reader_app.py` | Offline reader: Next and Repeat buttons, plays one voice's Pi-generated clips, logs presses with the phase tag |
| `health_logger.py` | Temperature, throttle flags, load and memory, every few seconds, phase-tagged |
| `record_versions.py` | Board, OS, kernel, Python, packages, git commit and model SHA-256, phase-tagged (form A7) |
| `twi-reader.service` | Starts the reader at power-on |
| `templates/` | Forms A1 to A10 as CSV (A1 to A4 pre-filled) and the energy log |
| `../04_src/05_device_cost.py` | The measurement run: repeated runs per sentence, warm-up discarded |

Phase tags: `alpha` (bench, team only), `beta` (KNUST room, team only, with the room owner's written permission),
`measure` (frozen version). Only `measure` rows can reach results. Never edit, invent or top up a device log.
Never copy speaker recordings or listener data to the Pi.
