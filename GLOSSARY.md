# NightVision Domain Context

Computational imaging and digital night vision pipeline transforming extreme low-light CMOS sensor inputs into high-fidelity tactical and natural full-color output in real time.

## Language

**Frame Processor**:
A stateful computational engine that processes consecutive raw sensor frames through temporal accumulation, spatial denoising, and tone mapping to produce enhanced night vision frames.
_Avoid_: Pipeline, filter chain, handler, service

**Raw Sensor Frame**:
An unenhanced image matrix of raw digital numbers captured directly from an image sensor under low photon flux, characterized by Poisson shot noise, Gaussian read noise, and dark current.
_Avoid_: Input image, raw buffer, capture

**Enhanced Frame**:
A processed frame where photon noise has been suppressed, shadow reflectance recovered, and dynamic range tonemapped for human observation or downstream machine vision.
_Avoid_: Output image, filtered buffer, result

**Tactical Display Mode**:
The spectral and contrast rendering target applied to enhanced luminance, such as P45 White Phosphor, P43 Green Phosphor, or Full-Color digital night vision.
_Avoid_: Color scheme, theme, filter mode, LUT mode

**Digital Auto-Gating**:
Instantaneous software-driven highlight compression that prevents observer blinding and dynamic range clipping during sudden bright optical flares (headlights, muzzle flashes).
_Avoid_: Flare guard, highlight limiter, clamp

**Temporal Accumulator**:
The recursive stateful module that integrates photon flux across consecutive temporal frames while adapting blending weights to prevent motion ghosting.
_Avoid_: History buffer, frame blender, averager

**Image Signal Processor (ISP)**:
The deep computational engine that transforms raw sensor frames through color space conversion, edge-preserving denoising, illumination recovery, and tone mapping using pre-allocated planar scratch buffers.
_Avoid_: Filter pipeline, image processor, graphics engine

**Veiling Glare Floor Inversion**:
Normalization of raw sensor channels by subtracting the optical flare pedestal ($I_{\text{glare}}$) and scaling across the residual physical headroom $[0, 255 - I_{\text{glare}}]$ to recover true scene contrast without hue distortion.
_Avoid_: Dehaze hack, floor clamp, black level subtraction

**Hardware Auto-Exposure Control (AEC)**:
Closed-loop feedback mechanism operating at the camera sensor hardware interface, calculating shutter integration time scaling and analog gain reduction from frame telemetry (`fast_aec_probe`) to eliminate photodiode saturation within 3–4 frames.
_Avoid_: Auto-gain, exposure algorithm, software AEC

**AEC Sensor Command (`AecSensorCommand`)**:
Low-latency, ABI-stable instruction packet containing target electronic shutter scaling and analog gain delta (dB) transmitted over I2C/SPI to the CMOS sensor register bank.
_Avoid_: Sensor packet, exposure message, control payload

**Desktop-to-MCU Parity (MAE)**:
Empirical measure of algorithmic fidelity between the multi-core floating-point desktop engine and the resource-constrained `#![no_std]` microcontroller streaming pipeline. In NightVision, MAE is verified at $0.059\text{ ADU}$ ($< 0.10\text{ ADU}$ ceiling) across 786,432 pixels.
_Avoid_: Precision difference, error rate, approximation delta

**0.0-Bit Information Highlight Regime**:
Physical state where sensor photodiodes are triple-clipped at $255\text{ ADU}$ across all color channels, retaining zero gradient information. Under NightVision architecture, such pixels are preserved cleanly without hallucinating synthetic textures.
_Avoid_: Blown area, white cutout, hole


