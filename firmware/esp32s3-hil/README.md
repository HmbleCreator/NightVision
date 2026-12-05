# NightVision ESP32-S3 Bare-Metal HIL Verification Firmware

Standalone `#![no_std] #![no_main]` verification firmware targeting **ESP32-S3** (`xtensa-esp32s3-none-elf`, 240 MHz Dual-Core LX7) via `esp-hal 1.2.3`.

## Executed Suites

1. **Test 1 — Rust `#![no_std]` Standalone Micro-Benchmarks & Self-Test**:
   - Exercises `nightvision-mcu` (`--no-default-features`) with zero heap allocation (`McuStreamingRowProcessor`, `LineBuffer3`, `DmaPingPongBuffer`, `AutoGatingLut`, `PhosphorLut`).
   - Measures exact Xtensa `CCOUNT` cycles/pixel across `160x120`, `320x240`, `600x400`, and `640x480` in `FullColor`, `P45 White Phosphor`, and `P43 Green Phosphor`.
2. **Test 2 — USB-UART Hardware-in-the-Loop (HIL) Real-Image Verification**:
   - **2A (Autonomous DRAM Frame Buffer)**: Transfers `160x120` real captures over UART (`921,600` baud) and measures end-to-end on-chip `probe_aec_from_rgb_bytes` + LUT build + 120-row ISP cycles on silicon.
   - **2B (Zero-Framebuffer Row Streaming)**: Streams full `600x400` dataset frames row-by-row through `McuStreamingRowProcessor<768>` (`8,248 B` static state) and verifies `MAE = 0.000000 ADU` (`MaxDiff = 0`) against host `nightvision-mcu`.
3. **Test 3 — Pure C99 (`-std=c99 -O3`) & C99↔Rust FFI Verification**:
   - Compiles `csrc/nightvision_c99_hil.c` against `../../include/nightvision.h` and `../../include/nightvision_tables.h` using `xtensa-esp32s3-elf-gcc`.
   - Benchmarks pure C99 DMA row processing and invokes Rust `#![no_std]` `nightvision_process_line_luma` across the C-FFI ABI with 0 byte mismatch.

## Build, Flash & Run

```bash
# Build bare-metal release binary (uses esp toolchain & xtensa-esp32s3-elf-gcc)
cd firmware/esp32s3-hil
cargo +esp build --release

# Flash to ESP32-S3 (adjust COM port if needed)
espflash flash --port COM3 target/xtensa-esp32s3-none-elf/release/nightvision-esp32s3-hil

# Run full hardware suite + USB-UART real-image parity checks from repo root
cd ../..
python python/scripts/esp32s3_hil.py --port COM3 --baud 921600
```
