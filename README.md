# 🌙 NightVision: Deterministic Computational ISP & Night Vision Engine

A physics-grounded, zero-allocation computational Image Signal Processor (ISP) and digital night vision engine engineered in **Rust** and **C99/C++17**, spanning high-throughput desktop multi-core processors and resource-constrained microcontrollers (`#![no_std]`).

[![Rust](https://img.shields.io/badge/rust-1.80%2B-orange.svg)](https://www.rust-lang.org)
[![C99/C++17](https://img.shields.io/badge/C%2FC%2B%2B-C99%20%7C%20C%2B%2B17-blue.svg)](include/nightvision.h)
[![License](https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-blue.svg)](LICENSE)
[![Benchmarks](https://img.shields.io/badge/docs-Architecture%20%26%20Benchmarks-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)

---

## 🎯 Dual-Engine Architecture

`NightVision` is architected around two synchronized backends sharing deterministic noise physics and bidirectional tone models:

1. **`nightvision-core` (Desktop & Edge SoC Engine)**:
   - Multi-threaded planar $Y, C_b, C_r$ zero-allocation ISP processor (`PlanarIspProcessor`).
   - Physics-gated $3\times3$ guided filter ($r=1$) and continuous $1.25\times$ pre-tone detail injection.
   - Sustains **360.5 to 438.7 FPS** ($2.28\text{ ms}$ to $2.77\text{ ms}$) on 600×400 low-light frames.

2. **`nightvision-mcu` (Embedded Fixed-Point Streaming Engine)**:
   - Zero-heap **1.9 KB 3-line circular buffer (`LineBuffer3<640>` = 1,928 B; 7.2–8.1 KB complete streaming processor state**, zero heap).
   - `#![no_std]` streaming engine utilizing division-free fixed-point arithmetic (`RECIP_Q16`, `RECIP_Q24_TABLE`, bit-shifts `>> 2`, `>> 3`) and precomputed 8-bit Flash tables.
   - **Real 240 MHz ESP32-S3 Silicon (single-core)**: **49.5 FPS** (`160×120` QQVGA Rust `P45`/`P43`), **19.6 FPS** (`320×240` QVGA pure C99 DMA+P45), and **3.96 FPS** (`600×400` streaming, `252.5 ms` in `P45`/`P43`; `3.13 FPS` / `319.1 ms` in `FullColor`).
   - **Host x86 CPU (`nightvision-mcu` fixed-point reference)**: **166.0 to 232.9 FPS** ($4.29\text{ ms}$ to $6.02\text{ ms}$) on `600×400` low-light frames.

3. **C99/C++17 Firmware API & Tables (`include/nightvision.h`, `include/nightvision_tables.h`)**:
   - Zero-SRAM Flash lookup tables (**3.50 KB Flash / `.rodata`**, 0 bytes SRAM) for STM32H7, ESP32-S3, RP2040, and RISC-V targets.
   - Single-cycle unsharp mask macro: `#define NIGHTVISION_UNSHARP_MASK_1_25X(orig, blur)` with safe intermediate integer casting and saturation clamping.

For complete mathematical derivations, memory footprint calculations, and empirical benchmark matrices across extreme low light and photodiode saturation, see the technical whitepaper:
👉 **[docs/ARCHITECTURE_AND_BENCHMARKS.md](docs/ARCHITECTURE_AND_BENCHMARKS.md)**

---

## 🏛️ System Architecture

```
NightVision/
├── Cargo.toml                         # Cargo workspace configuration
├── CMakeLists.txt                     # C/C++ interface & CMake export
├── include/                           # C/C++ embedded public headers
│   ├── nightvision.h                  # C-API engine definitions & line processors
│   └── nightvision_tables.h           # Static .rodata Flash lookup tables (3.50 KB)
├── docs/
│   └── ARCHITECTURE_AND_BENCHMARKS.md # Unified technical whitepaper & benchmark suite
├── assets/
│   └── benchmarks/                    # 5-panel panoramic comparison strips
├── crates/
│   ├── nightvision-core/              # Zero-allocation planar ISP and physics engine
│   ├── nightvision-mcu/               # #![no_std] fixed-point 3-line streaming engine
│   ├── nightvision-cli/               # CLI batch processor, benchmark harness, and header exporter
│   └── nightvision-gui/               # Real-time native desktop viewer (egui / eframe)
├── firmware/
│   └── esp32s3-hil/                   # Bare-metal ESP32-S3 (#![no_std] Rust + C99) HIL firmware
└── python/scripts/
    └── esp32s3_hil.py                 # USB-UART real-image parity & cycle benchmark runner
```

---

## 🔬 Core Algorithms

### 1. Physics-Based CMOS Noise Simulation (`sensor.rs`)
Models physical photon starvation across natural lighting environments:
* **Overcast Night** ($0.0001\,\text{lux}$): Extreme photon starvation ($< 0.1\,e^-/\text{pixel}$).
* **Clear Starlight** ($0.001\,\text{lux}$): Heavy Poisson shot noise + Gaussian read noise.
* **Quarter Moon** ($0.01\,\text{lux}$): Deep shadow noise regime.
* **Twilight** ($1.0\,\text{lux}$): Low-light transition.

$$\text{Total Electrons} = \text{Poisson}(\eta \cdot \bar{N}_{\text{photons}}) + \text{Poisson}(I_{\text{dark}} \cdot t_{\text{exp}}) + \mathcal{N}(0, \sigma_{\text{read}}^2)$$

### 2. Motion-Compensated Temporal SNR Accumulation (`temporal.rs`)
Photon flux is accumulated across consecutive frames to boost Signal-to-Noise Ratio:
$$\Delta \text{SNR} = 10 \log_{10}(K) \quad (+12\,\text{dB for } K=16)$$
To prevent motion ghosting, a per-pixel motion metric $D_t(x, y) = |I_t - \bar{I}_{t-1}|$ dynamically shifts pixel blending from high accumulation ($\alpha_{\text{static}} = 0.92$) down to instant response ($\alpha_{\text{motion}} = 0.08$) in moving regions, protected by morphological dilation.

### 3. Edge-Preserving Guided Denoising (`spatial.rs`)
Implements an $O(1)$ box-filtered **Guided Image Filter** (He et al.) that smooths flat sensor noise regions while locking onto high-frequency gradients (silhouettes, text, edges). YCbCr separation applies aggressive chroma despeckling while preserving luma resolution.

### 4. Retinex & CLAHE Local Contrast (`enhancement.rs`)
* **Multi-Scale Retinex with Color Restoration (MSRCR)** decomposes illuminance and reflectance across Gaussian scales ($\sigma \in \{15, 80, 200\}$).
* **CLAHE** partitions luminance into contextual tiles, clipping histograms at strict thresholds to prevent noise explosion in pitch-black tiles, with bilinear interpolation eliminating tile seams.
* **Digital Auto-Gating**: Detects high-luminance flares and applies instant local tone compression ($I / (1 + 0.4I)$) protecting the observer's night-adapted eyes.

### 5. Tactical Phosphor Modes (`modes.rs`)
* **Full-Color DNV**: Full natural RGB color with white balance color constancy.
* **Tactical White Phosphor (P45)**: Cool silver-white phosphor preferred by modern special operations for maximum visual acuity.
* **Tactical Green Phosphor (P43)**: Classic military Gen 3 green peak ($545\,\text{nm}$) with phosphor persistence.
* **High-Contrast Recon**: Edge-boosted amber phosphor for reading text and identifying targets.
* **Thermal Fusion**: Ironbow pseudo-thermal colormap fused with optical outlines.

---

## 🚀 Quickstart Guide

### Prerequisites
* **Rust**: `1.80+` (`cargo` and `rustc`)
* **uv**: Modern fast Python package manager

### 1. Run the End-to-End Demonstration
Simulates raw CMOS capture in starlight and quarter-moon, runs temporal accumulation, renders all tactical modes, and generates side-by-side comparison images:

```bash
cargo run --release --example demo -- --resolution 640x480 --frames 12
```

The output images will be stored in `output/demo/`:
* `00_reference_ground_truth.png`
* `01_starlight_raw_cmos_single.png` (raw CMOS static noise)
* `02_starlight_enhanced_full_color.png` (enhanced full-color night vision)
* `03_starlight_white_phosphor.png` (tactical P45 white phosphor)
* `03_starlight_green_phosphor.png` (tactical P43 green phosphor)
* `04_starlight_side_by_side_comparison.png` (multi-view composite)

### 2. Run Pipeline Benchmarks
Measures processing latency and sustained frame rates across VGA, HD 720p, and Full HD 1080p:

```bash
cargo run --release -p nightvision-cli -- benchmark --iterations 20
```

### 3. Launch the Interactive GUI Viewer
Launches the native desktop dashboard with real-time sliders for Lux, Exposure, Temporal depth, Denoise radius, and live mode switching:

```bash
cargo run --release -p nightvision-gui
```

### 4. Python Analytics & Metrics (Managed via `uv`)
Calculate quantitative PSNR and SSIM between ground truth and enhanced frames:

```bash
cd python
uv run scripts/evaluate.py ../output/demo/00_reference_ground_truth.png ../output/demo/02_quarter_moon_enhanced_full_color.png
```

Generate the publication-ready SNR vs. Lux enhancement curve:

```bash
uv run scripts/benchmark_curves.py
```

---

## 📊 Empirical Benchmarks & Visual Verification

### 1. Extreme Low-Light Benchmark Suite (6 Scenes from LOL Dataset)

Evaluated across real-world photon-starved captures (`600x400` native resolution) comparing the multi-threaded Desktop FPU engine (`nightvision-core`) against the **Host x86 CPU (`nightvision-mcu` fixed-point reference)** *(see Section 4 below for live 240 MHz ESP32-S3 silicon measurements)*:

| Scene ID | Raw Luma (Mean) | Raw Range | Desktop FPU (FPS / ms) | MCU Ref (Host x86 FPS / ms) | Desktop Lap. Var | MCU Lap. Var | Parity PSNR (dB) (MCU vs. Desktop) | Parity SSIM | AEC Regime |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.png` | 14.1 | 0..36 | **375.1 FPS (2.67 ms)** | **226.2 FPS (4.42 ms)** | 1765.7 | **1817.7** | **33.21 dB** | **0.9894** | `LowLight` (+2.8 EV) |
| `100.png` | 9.1 | 0..60 | **438.7 FPS (2.28 ms)** | **218.0 FPS (4.59 ms)** | 2672.5 | **2505.7** | **31.42 dB** | **0.9878** | `LowLight` (+3.5 EV) |
| `114.png` | 5.3 | 0..65 | **360.5 FPS (2.77 ms)** | **224.8 FPS (4.45 ms)** | 4180.1 | **5352.7** | **30.33 dB** | **0.9672** | `UltraDark` (+4.3 EV) |
| `115.png` | 10.2 | 0..227 | **412.3 FPS (2.43 ms)** | **232.9 FPS (4.29 ms)** | 2352.3 | **2403.2** | **31.83 dB** | **0.9907** | `LowLight` (+3.3 EV) |
| `117.png` | 6.0 | 0..53 | **362.0 FPS (2.76 ms)** | **166.0 FPS (6.02 ms)** | 3783.9 | **4554.1** | **31.74 dB** | **0.9725** | `UltraDark` (+4.1 EV) |
| `121.png` | 5.0 | 0..92 | **369.3 FPS (2.71 ms)** | **221.3 FPS (4.52 ms)** | 4492.4 | **5348.6** | **30.55 dB** | **0.9711** | `UltraDark` (+4.3 EV) |

Each panorama displays 5 synchronized panels from left to right:
`[1. Raw Low-Light Input | 2. Desktop Color | 3. MCU Color | 4. Desktop White Phosphor | 5. MCU White Phosphor]`

#### Plush Toys (`10.png`)
![Scene 10 Comparison](assets/benchmarks/10_comparison.png)

#### Warm Shelving (`117.png`)
![Scene 117 Comparison](assets/benchmarks/117_comparison.png)

#### Deep Shadow Starvation (`121.png`)
![Scene 121 Comparison](assets/benchmarks/121_comparison.png)

---

### 2. High-Exposure & Mixed-Illumination Suite (5 Scenes)

Evaluated across extreme photodiode well saturation ($255\text{ ADU}$), localized glare flare, daylight window blowout, and real-world screen capture (`nightvision-core` vs **Host x86 CPU `nightvision-mcu` reference**):

| Image File | Optical Regime | Native Resolution | Raw Luma [Range] | Desktop FPU (FPS / ms) | MCU Ref (Host x86 FPS / ms) | Desk / MCU Lap. Var | Parity PSNR / SSIM (MCU vs. Desktop) | AEC Regime & Rec. EV |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `High10.jpeg` | 100% Saturation Ceiling | 960×1280 | 255.0 [255..255] | **41.5 FPS (24.1 ms)** | **34.1 FPS (29.3 ms)** | 0.0 / 0.0 | **100.0 dB / 1.0000** | `FullSaturation` (-7.0 EV) |
| `Room_Window_Overexposed.jpg` | Severe Window Flare & Washout | 768×1024 | 251.2 [181..255] | **65.0 FPS (15.4 ms)** | **49.2 FPS (20.3 ms)** | 987.6 / 1008.7 | **33.53 dB / 0.9959** | `FullSaturation` (-6.7 EV) |
| `High_Glare_Bloom.png` | Diffuse Outdoor Glare | 640×480 | 214.4 [65..255] | **97.5 FPS (10.3 ms)** | **118.2 FPS (8.5 ms)** | 4444.6 / 4444.6 | **16.94 dB / 0.9918** | `HighExposure` (-1.0 EV) |
| `High_Overexposed_Toys.png`| Direct Spotlight Wash | 600×400 | 224.8 [80..255] | **169.3 FPS (5.9 ms)** | **144.6 FPS (6.9 ms)** | 36671.4 / 36671.4 | **17.76 dB / 0.9855** | `FullSaturation` (-5.7 EV) |
| `VivoBook_Screen.jpg` | Mixed Screen & Dark Keyboard | 768×1024 | 64.8 [0..254] | **63.2 FPS (15.8 ms)** | **54.2 FPS (18.5 ms)** | 2504.4 / 1819.7 | **28.39 dB / 0.9931** | `NormalDaylight` (+0.7 EV) |

#### Severe Backlit Window Flare & Foreground Washout (`Room_Window_Overexposed.jpg`)
*Recovers washed-out foreground from 91.6% saturation using min-RGB dark channel guidance and full-range dehaze ($\gamma=3.2$), expanding dynamic range by 3.2x (floor dropped 181 → 18 ADU) and boosting edge acuity by 56x (Laplacian Var 17.7 → 1008.7) with authentic pastel highlight roll-off in P43 Green Phosphor.*
![Room Window Overexposed Comparison](assets/benchmarks/Room_Window_Overexposed_comparison.png)

#### Real-World Screen & Keyboard Capture (`VivoBook_Screen.jpg`)
*Lifts dark keyboard shadows while preserving bright text on the emissive screen (+88.5% edge definition).*
![VivoBook Screen Comparison](assets/benchmarks/VivoBook_Screen_comparison.png)

#### Spotlight Wash Recovery (`High_Overexposed_Toys.png`)
*Concave power shoulder ($x_{\text{knee}} = 140\text{ ADU}, \gamma = 2.2$) recovers plush embroidery (+305% Desktop Lap. Var).*
![High Overexposed Toys Comparison](assets/benchmarks/High_Overexposed_Toys_comparison.png)

#### Diffuse Outdoor Glare Recovery (`High_Glare_Bloom.png`)
![High Glare Bloom Comparison](assets/benchmarks/High_Glare_Bloom_comparison.png)

---

### 3. Production Architecture Decision & Highlight Recovery Scorecard

Following empirical benchmarking across physical, spatial, and generative highlight synthesis pipelines on extreme overexposure ($27.3\%\text{--}86.3\%$ clipped pixels), NightVision ships **pure Stage 1 Physical ISP paired with Hardware Auto-Exposure Control (AEC)**. All generative and spatial hallucination heuristics are permanently dropped.

| Approach Tested | Visual Outcome on Blown Portrait & Window | Real-Time / Production Fit | Verdict |
| :--- | :--- | :--- | :--- |
| **Stage 1 Physical ISP** (`isp.rs` + `mcu_pipeline.rs`: glare floor inversion + 55/45 power LUT) | Deep crisp blacks, intact vibrant cyan doorframe ($B-R = 216.2\text{ ADU}$), clean warm midtones, zero moats/stripes, clean window dehaze | $< 2.0\text{ ms}$ Desktop / $\sim 17\text{--}21\text{ ms}$ Host MCU Ref, $0.059\text{ ADU}$ parity, 29/29 host tests green | **SHIP (Primary Production Engine)** |
| **Hardware AEC Telemetry** (`fast_aec_probe` + `AecSensorCommand`) | Prevents highlights from hitting $255\text{ ADU}$ on frame $N+1$ (converges in 3–4 frames with target headroom $\ge 12\text{ ADU}$) | $0.47\text{--}0.59\text{ ms}$ at stride 8, zero runtime allocations, embedded-ready | **SHIP (Live Real-Time Streams)** |
| **Spatial Chroma Heuristics** (1-Jet, PatchMatch, Push-Pull Chroma, Scanline EMA) | Metallic craters, grey bleached moats, cyan doorframe wiped to concrete grey ($0.38\times$ bleed), or horizontal scanline stripes across face | Inconsistent across diverse scenes, breaks generality | **DROPPED** |
| **SD 1.5 + LCM-LoRA Inpainting** (OpenVINO Iris Xe GPU) | Recovered facial structure in tight crops, but full-frame latent downsampling ($64 \times 85$) melted tooth edges and created glowing face cutout seams and fake wall shelves | $23\text{--}49\text{ s}$ latency, $\sim 4\text{ GB}$ weights, heavy dependencies | **DROPPED** |
| **ONNX Face Restorers** (`GFPGAN v1.4`, `CodeFormer w=0.5 / 0.8`) | Bit-exact outside face ($0.00\text{ ADU}$ diff) and fast non-face bypass ($41.8\text{ ms}$), but left $253\text{ ADU}$ cheek visually untouched while adding faint teal tooth tint / nose speck | $1.8\text{--}3.0\text{ s}$ latency, $\sim 710\text{ MB}$ weights, redundant | **DROPPED** |

#### Key Takeaway on 0.0-Bit Information Recovery
When a photodiode is triple-clipped at $255\text{ ADU}$ in linear capture ($0.0\text{ bits}$ of residual gradient information), the true physical solution in real-time camera systems is **closed-loop Hardware AEC** (backing down sensor integration time or analog gain within 3–4 frames) rather than generative hallucination. Stage 1 restores all unclipped and glare-veiled scene energy with $100\%$ mathematical monotonicity and zero artifacts, while AEC eliminates subsequent blowout at the sensor hardware interface.

---

### 4. Real MCU Hardware Verification — ESP32-S3 Silicon (240 MHz)

Verified on physical **ESP32-S3** silicon (`QFN56` rev `v0.2`, Dual-Core Xtensa LX7 @ **240 MHz**, `16 MB` Quad Flash, `8 MB` PSRAM) via [firmware/esp32s3-hil](firmware/esp32s3-hil/README.md) and [python/scripts/esp32s3_hil.py](python/scripts/esp32s3_hil.py).

- **Single-Core Headroom & HIL Scope**: All silicon FPS measurements below are strictly **single-core** on Core 0, leaving **Core 1** free for flight control, telemetry/comms, or parallel row dispatch. **Suite 2B** validates on-chip streaming compute over **UART HIL (`921.6k` baud)** prior to direct **DVP/CSI camera sensor DMA hookup**.
- **Flashed Binary Size (`espflash`)**: **134,608 bytes** (`131.5 KiB`, **0.82%** of `16 MB` Flash), including `esp-hal 1.2.3`, `#![no_std]` `nightvision-mcu`, `libm`, and compiled C99 objects (`xtensa-esp32s3-elf-gcc 15.2.0 -std=c99 -O3`).
- **Core Streaming Memory (`size_of` on target)**: **1.9 KB 3-line circular buffer** (`LineBuffer3<320>` = **968 B**, `LineBuffer3<640>` = **1,928 B**), `DmaPingPongBuffer<640>` = **1,281 B**, and **7.2–8.1 KB complete streaming processor state** (`McuStreamingRowProcessor<640>` = **7,352 B**, `McuStreamingRowProcessor<768>` = **8,248 B**, zero heap).

#### Suite 1 & Suite 3: Standalone `#![no_std]` Rust & C99 Hardware Benchmarks (`240 MHz`, Single-Core `CCOUNT`)

| Execution Path | Checks | Resolution | Cycles / Row | Latency / Frame | FPS (Single-Core) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Rust `#![no_std]`** (`FullColor`) | 5/5 | 160×120 (QQVGA) | 51,392 | 25.70 ms | **38.9 FPS** | Division-free Q24 chroma scaling |
| **Rust `#![no_std]`** (`P45` / `P43`) | 5/5 | 160×120 (QQVGA) | 40,334 | 20.17 ms | **49.5 FPS** | `RECIP_Q16` 3×3 spatial denoise |
| **Rust `#![no_std]`** (`P45` / `P43`) | 5/5 | 320×240 (QVGA) | 80,738 | 80.74 ms | **12.3 FPS** | `252.3 cyc/px`, 0 heap alloc |
| **Rust `#![no_std]`** (`P45` / `P43`) | 5/5 | 640×480 (VGA) | 161,539 | 323.08 ms | **3.0 FPS** | 7.2 KB static row state |
| **Pure C99** (`-std=c99 -O3` DMA+P45) | 6/6 | 320×240 (QVGA) | 50,856 | 50.86 ms | **19.6 FPS** | `include/nightvision_tables.h` (`3,584 B`) |
| **Pure C99** (`-std=c99 -O3` DMA+P45) | 6/6 | 640×480 (VGA) | 99,750 | 199.50 ms | **5.0 FPS** | Single-cycle `1.25x` USM + LUT |
| **C99 ↔ Rust FFI** (`nightvision_process_line_luma`) | 6/6 | 320×240 (QVGA) | 66,046 | 66.05 ms | **15.1 FPS** | **0 byte mismatch** vs C99 reference |

#### Suite 2: USB-UART Real-Image Hardware-in-the-Loop (`COM3` @ `921,600` baud)

- **Autonomous On-Chip `160×120` Frame Execution (`AEC` + `LUT` Build + 120 Rows in Silicon DRAM)**:
  - `114.png` crop (`LowLight`, `P45_White`, `mean = 3.18 ADU`): AEC `180,555 cyc`, LUT `250,148 cyc`, ISP `4,857,882 cyc` → **`22.06 ms` (`45.3 FPS`)**.
  - `High_Overexposed_Toys.png` crop (`FullSaturation`, `FullColor`, `mean = 226.70 ADU`): AEC `172,341 cyc`, LUT `670,782 cyc`, ISP `6,438,677 cyc` → **`30.34 ms` (`33.0 FPS`)** — a **6.1× hardware speedup** over per-pixel `powf()` (`184.6 ms` / `5.4 FPS`) via fixed-point Q15/Q16 LUTs.
- **Zero-Framebuffer Streaming Parity at Full `600×400` Native Resolution (`8,248 B` Static State, UART HIL prior to DVP/CSI DMA)**:

| Real Scene (`600×400`) | Tactical Mode | ESP32-S3 Compute Time | Single-Core FPS | Total `CCOUNT` Cycles | Parity vs Host `nightvision-mcu` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `10.png` (Plush Toys, Low-Light) | `FullColor` | **319.08 ms** | **3.13 FPS** | 76,578,441 | **MAE = 0.000000 ADU** (MaxDiff = 0) |
| `114.png` (Metal Container, Ultra-Dark) | `P45_White` | **252.49 ms** | **3.96 FPS** | 60,598,588 | **MAE = 0.000000 ADU** (MaxDiff = 0) |
| `121.png` (Starlight Fridge, Ultra-Dark) | `P43_Green` | **252.52 ms** | **3.96 FPS** | 60,604,794 | **MAE = 0.000000 ADU** (MaxDiff = 0) |
| `High_Overexposed_Toys.png` (Spotlight) | `FullColor` | **337.30 ms** | **2.96 FPS** | 80,953,008 | **MAE = 0.000000 ADU** (MaxDiff = 0) |

##### LOL Dataset Benchmark — Live ESP32-S3 HIL (`240 MHz`, `MAE = 0.0000 ADU`)
![ESP32-S3 HIL P45 White Phosphor Comparison](assets/benchmarks/esp32s3_hil_114_p45_white.png)
![ESP32-S3 HIL P43 Green Phosphor Comparison](assets/benchmarks/esp32s3_hil_121_p43_green.png)
![ESP32-S3 HIL Full-Color Comparison](assets/benchmarks/esp32s3_hil_10_fullcolor.png)

---

## License

NightVision is dual-licensed:

- **Non-Commercial / Open-Source Use:** Licensed under the **GNU AGPLv3** (see [LICENSE](LICENSE)). Free for personal, academic, research, and open-source evaluation.
- **Commercial & OEM Use:** Integrating `nightvision-core`, `nightvision-mcu`, or the C99/C++17 firmware headers into proprietary products, commercial UAVs, or closed-source systems requires a commercial license.

For commercial licensing, OEM HAL integration, or custom sensor tuning, contact **contact@thesenthil.com**.


