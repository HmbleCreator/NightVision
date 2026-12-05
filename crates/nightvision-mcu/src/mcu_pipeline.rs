//! Single-Pass Streaming MCU ISP Engine.
//!
//! Fuses Temporal Accumulation, Deterministic Edge-Preserving Spatial Denoising,
//! Auto-Gating, and Phosphor Rendering into a single-pass streaming architecture.
//!
//! Core streaming primitives (`McuStreamingRowProcessor`, `process_mcu_filtered_row`,
//! `render_mcu_rgb_pixel`, `probe_aec_from_rgb_bytes`) are 100% `#![no_std]` with zero heap allocation.

use crate::deterministic_filter::{filter_line_deterministic_slice, integer_unsharp_mask};
use crate::fixed_math::{abs_diff_u8, ema_blend_motion_u8, ema_blend_static_u8};
use crate::line_buffer::LineBuffer3;
use crate::lut::{f32_powf, f32_round, AutoGatingLut, DeterministicNoiseLut, PhosphorLut};
#[cfg(feature = "std")]
use image::{ImageBuffer, RgbImage};
#[cfg(feature = "std")]
pub use nightvision_core::{DisplayMode, ExposureMeteringReport, FrameProcessor};

/// Bare-metal `#![no_std]` mirror of tactical display rendering modes.
#[cfg(not(feature = "std"))]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayMode {
    FullColor = 0,
    TacticalWhitePhosphor = 1,
    TacticalGreenPhosphor = 2,
    HighContrastRecon = 3,
    ThermalFusion = 4,
}

/// Smooth C1-continuous chroma roll-off in Q8 fixed-point without branch jumps.
/// - Below 16 ADU: scales smoothly from 0 to 256 to suppress dark noise chrominance.
/// - Between 16 and 235 ADU: strict 256 (1.0x), 100% full rich color preserved (e.g. blue doorframe).
/// - Above 235 ADU: smooth Hermite cubic smoothstep roll-off from 256 down to 0 at 255 ADU (neutral white).
#[inline(always)]
pub fn compute_chroma_atten_q8(raw_u8: u8) -> u32 {
    if raw_u8 < 16 {
        (raw_u8 as u32) * 16
    } else if raw_u8 > 235 {
        let t_q8 = (((raw_u8 as u32 - 235) * 256) / 20).min(256);
        let s_q8 = (t_q8 * t_q8 * (768 - 2 * t_q8)) >> 16;
        256 - s_q8.min(256)
    } else {
        256
    }
}

/// Precomputed scene-level tone and glare floor inversion parameters.
///
/// For High-Exposure / Full-Saturation regimes, precomputes fixed-point LUTs once per frame:
/// - `d_lut_q16`: channel glare-floor normalization `((c - glare_sub).max(0) / denom)` in Q16
/// - `pow_lut_q16`: per-channel power curve `d^gamma` in Q16 (eliminating 3 `powf` calls/pixel)
/// - `y_scale_lut_q15`: piecewise-linear `y^(gamma - 1)` luma scaling in Q15 (eliminating `powf` & division/pixel)
#[derive(Debug, Clone, Copy)]
pub struct McuSceneToneParams {
    pub is_high_exposure: bool,
    pub glare_sub: f32,
    pub denom: f32,
    pub gamma: f32,
    pub d_lut_q16: [u16; 256],
    pub pow_lut_q16: [u16; 256],
    pub y_scale_lut_q15: [u16; 257],
}

impl Default for McuSceneToneParams {
    fn default() -> Self {
        Self {
            is_high_exposure: false,
            glare_sub: 0.0,
            denom: 255.0,
            gamma: 1.0,
            d_lut_q16: [0u16; 256],
            pow_lut_q16: [0u16; 256],
            y_scale_lut_q15: [32768u16; 257],
        }
    }
}

impl McuSceneToneParams {
    /// Derives glare floor subtraction and adaptive highlight curve parameters from scene statistics,
    /// populating precomputed integer LUTs when `is_high_exposure` is active.
    pub fn from_scene_stats(mean: f32, p2: f32, p95: f32, sat_ratio: f32) -> Self {
        let is_high_exposure = mean > 170.0 || p95 > 225.0 || sat_ratio > 0.08;
        let t_s = ((mean - 145.0) / 30.0).clamp(0.0, 1.0);
        let s = t_s * t_s * (3.0 - 2.0 * t_s);
        let glare_sub = (0.65 * p2 * s).clamp(0.0, 32.0);
        let denom = (255.0 - glare_sub).max(1e-4);

        let gamma_factor = ((mean - 140.0) / 75.0).clamp(0.0, 1.0);
        let gamma = 1.0 + 0.55 * gamma_factor;

        let mut d_lut_q16 = [0u16; 256];
        let mut pow_lut_q16 = [0u16; 256];
        let mut y_scale_lut_q15 = [32768u16; 257];

        if is_high_exposure {
            for i in 0..256 {
                let d_norm = (((i as f32) - glare_sub).max(0.0) / denom).clamp(0.0, 1.0);
                d_lut_q16[i] = f32_round(d_norm * 65535.0).clamp(0.0, 65535.0) as u16;
                pow_lut_q16[i] = f32_round(f32_powf(d_norm, gamma) * 65535.0).clamp(0.0, 65535.0) as u16;
            }
            let exp_m1 = (gamma - 1.0).max(0.0);
            for k in 1..=256 {
                let y_norm = (k as f32) / 256.0;
                y_scale_lut_q15[k] = f32_round(f32_powf(y_norm, exp_m1) * 32768.0).clamp(0.0, 32768.0) as u16;
            }
            y_scale_lut_q15[0] = y_scale_lut_q15[1];
        }

        Self {
            is_high_exposure,
            glare_sub,
            denom,
            gamma,
            d_lut_q16,
            pow_lut_q16,
            y_scale_lut_q15,
        }
    }
}

/// Compile-time Q24 reciprocal lookup table for `((tm << 8) / d)` where `d in 1..=255`.
/// Eliminates hardware/software integer division from FullColor pixel rendering with 0 ADU error.
const fn build_recip_q24() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut d = 1usize;
    while d < 256 {
        table[d] = ((1u32 << 24) + (d as u32) - 1) / (d as u32);
        d += 1;
    }
    table[0] = table[1];
    table
}

static RECIP_Q24_TABLE: [u32; 256] = build_recip_q24();

/// Unified, 100% monotonic pixel rendering shared between bare-metal `#![no_std]` and desktop MCU builds.
/// Zero floating-point arithmetic or hardware division inside the pixel loop across all exposure regimes.
#[inline(always)]
pub fn render_mcu_rgb_pixel(
    p: [u8; 3],
    raw_u8: u8,
    tone_mapped: u8,
    params: &McuSceneToneParams,
    display_mode: DisplayMode,
    phosphor_lut: &PhosphorLut,
) -> [u8; 3] {
    if params.is_high_exposure {
        let ri = p[0] as usize;
        let gi = p[1] as usize;
        let bi = p[2] as usize;

        let r_d = params.d_lut_q16[ri] as u32;
        let g_d = params.d_lut_q16[gi] as u32;
        let b_d = params.d_lut_q16[bi] as u32;

        let y_q16 = (19595 * r_d + 38470 * g_d + 7471 * b_d) >> 16;
        let idx = (y_q16 >> 8).min(255) as usize;
        let frac = y_q16 & 255;
        let s0 = params.y_scale_lut_q15[idx] as i32;
        let s1 = params.y_scale_lut_q15[idx + 1] as i32;
        let sc_q15 = (s0 + (((s1 - s0) * (frac as i32)) >> 8)) as u32;

        let r_out_q16 = (36045 * (params.pow_lut_q16[ri] as u32) + 29491 * ((r_d * sc_q15) >> 15)) >> 16;
        let g_out_q16 = (36045 * (params.pow_lut_q16[gi] as u32) + 29491 * ((g_d * sc_q15) >> 15)) >> 16;
        let b_out_q16 = (36045 * (params.pow_lut_q16[bi] as u32) + 29491 * ((b_d * sc_q15) >> 15)) >> 16;

        match display_mode {
            DisplayMode::FullColor => [
                (((r_out_q16 * 255 + 32768) >> 16).min(255)) as u8,
                (((g_out_q16 * 255 + 32768) >> 16).min(255)) as u8,
                (((b_out_q16 * 255 + 32768) >> 16).min(255)) as u8,
            ],
            _ => {
                let comp_q16 = (19595 * r_out_q16 + 38470 * g_out_q16 + 7471 * b_out_q16) >> 16;
                let tm = (((comp_q16 * 255 + 32768) >> 16).min(255)) as u8;
                phosphor_lut.map_rgb(tm)
            }
        }
    } else if display_mode == DisplayMode::FullColor {
        let true_y = ((((p[0] as u32) * 77 + (p[1] as u32) * 150 + (p[2] as u32) * 29) >> 8).max(1)) as usize;
        let tm = tone_mapped as u32;
        let ratio_q8 = (tm * RECIP_Q24_TABLE[true_y]) >> 16;

        let r_col = ((p[0] as u32 * ratio_q8) >> 8).min(255);
        let g_col = ((p[1] as u32 * ratio_q8) >> 8).min(255);
        let b_col = ((p[2] as u32 * ratio_q8) >> 8).min(255);

        let chroma_atten_q8 = compute_chroma_atten_q8(raw_u8);
        [
            (((r_col * chroma_atten_q8 + tm * (256 - chroma_atten_q8)) >> 8).min(255)) as u8,
            (((g_col * chroma_atten_q8 + tm * (256 - chroma_atten_q8)) >> 8).min(255)) as u8,
            (((b_col * chroma_atten_q8 + tm * (256 - chroma_atten_q8)) >> 8).min(255)) as u8,
        ]
    } else {
        phosphor_lut.map_rgb(tone_mapped)
    }
}

/// Executes deterministic spatial filtering, unsharp contrast injection, LUT mapping,
/// and chromatic rendering for a single row (`width` pixels) with zero heap allocations.
pub fn process_mcu_filtered_row(
    top: &[u8],
    mid: &[u8],
    bot: &[u8],
    scratch_row: &mut [u8],
    orig_rgb_row: &[u8],
    out_rgb_row: &mut [u8],
    params: &McuSceneToneParams,
    config: &McuEngineConfig,
) {
    let w = mid.len();
    if top.len() < w || bot.len() < w || scratch_row.len() < w || orig_rgb_row.len() < w * 3 || out_rgb_row.len() < w * 3 {
        return;
    }

    filter_line_deterministic_slice(top, mid, bot, scratch_row, &config.noise_lut);

    let mid = &mid[..w];
    let scratch = &scratch_row[..w];
    for (((&m_val, &f_val), orig_px), out_px) in mid
        .iter()
        .zip(scratch.iter())
        .zip(orig_rgb_row[..w * 3].chunks_exact(3))
        .zip(out_rgb_row[..w * 3].chunks_exact_mut(3))
    {
        let contrast_val = if params.is_high_exposure {
            m_val
        } else if config.enable_unsharp_boost {
            integer_unsharp_mask(m_val, f_val, 1)
        } else {
            f_val
        };

        let tone_mapped = config.autogating_lut.lookup(contrast_val);
        let rgb = render_mcu_rgb_pixel(
            [orig_px[0], orig_px[1], orig_px[2]],
            m_val,
            tone_mapped,
            params,
            config.display_mode,
            &config.phosphor_lut,
        );
        out_px[0] = rgb[0];
        out_px[1] = rgb[1];
        out_px[2] = rgb[2];
    }
}

/// Fast `#![no_std]` Auto-Exposure Control (AEC) probe on raw interleaved RGB8 bytes.
/// Returns `(mean_luma, p2_luma, p95_luma, saturated_fraction)`.
pub fn probe_aec_from_rgb_bytes(rgb: &[u8], width: usize, height: usize) -> (f32, f32, f32, f32) {
    let n = width * height;
    if n == 0 || rgb.len() < n * 3 {
        return (16.0, 0.0, 64.0, 0.0);
    }

    let mut sample_sum = 0u64;
    let mut hist = [0u16; 256];
    let mut sat_samples = 0u32;
    let sample_target = 2048.min(n);
    let stride = ((n / sample_target) | 1).max(1);
    let mut idx = 17usize;
    let mut samples = 0u64;

    for _ in 0..sample_target {
        let i = idx % n;
        let base = i * 3;
        let y_val = (((rgb[base] as u32) * 77 + (rgb[base + 1] as u32) * 150 + (rgb[base + 2] as u32) * 29) >> 8) as usize;
        sample_sum += y_val as u64;
        hist[y_val.min(255)] += 1;
        if y_val >= 250 {
            sat_samples += 1;
        }
        samples += 1;
        idx = (idx + stride).wrapping_add(7);
    }

    let mean = (sample_sum as f32) / (samples as f32).max(1.0);
    let sat_ratio = (sat_samples as f32) / (samples as f32).max(1.0);

    let target_p2 = (samples as f32 * 0.02) as u16;
    let target_p95 = (samples as f32 * 0.95) as u16;
    let mut cum = 0u16;
    let mut p2_bin = 0usize;
    let mut p95_bin = 255usize;
    let mut found_p2 = false;
    for (bin, &count) in hist.iter().enumerate() {
        cum += count;
        if !found_p2 && cum >= target_p2 {
            p2_bin = bin;
            found_p2 = true;
        }
        if cum >= target_p95 {
            p95_bin = bin;
            break;
        }
    }

    (mean, p2_bin as f32, (p95_bin as f32).min(255.0), sat_ratio)
}

/// Complete configuration for the MCU Streaming NightVision Engine.
#[derive(Debug, Clone)]
pub struct McuEngineConfig {
    pub autogating_lut: AutoGatingLut,
    pub noise_lut: DeterministicNoiseLut,
    pub phosphor_lut: PhosphorLut,
    pub display_mode: DisplayMode,
    /// Motion threshold in ADU (typically 12 to 24 on 0..255 scale)
    pub motion_threshold_adu: u8,
    /// Enable local contrast boost via integer unsharp mask
    pub enable_unsharp_boost: bool,
    /// Enable adaptive shadow-knee expansion for ultra-dark scenes (< 8.0 ADU)
    pub enable_adaptive_knee: bool,
}

impl Default for McuEngineConfig {
    fn default() -> Self {
        Self {
            autogating_lut: AutoGatingLut::new(2.8, 0.60, 0.88),
            noise_lut: DeterministicNoiseLut::new(0.85, 2.1, 2.5),
            phosphor_lut: PhosphorLut::p45_white(),
            display_mode: DisplayMode::TacticalWhitePhosphor,
            motion_threshold_adu: 16,
            enable_unsharp_boost: true,
            enable_adaptive_knee: true,
        }
    }
}

impl McuEngineConfig {
    /// Update configuration with specified tactical display mode and appropriate LUT.
    pub fn with_mode(mut self, mode: DisplayMode) -> Self {
        self.display_mode = mode;
        self.phosphor_lut = match mode {
            DisplayMode::TacticalGreenPhosphor => PhosphorLut::p43_green(),
            DisplayMode::TacticalWhitePhosphor => PhosphorLut::p45_white(),
            DisplayMode::HighContrastRecon => PhosphorLut::recon_amber(),
            _ => PhosphorLut::p45_white(),
        };
        self
    }
}

/// Zero-heap bare-metal streaming NightVision row processor (`#![no_std]` compatible).
///
/// Holds only a 3-line circular luma window (`LineBuffer3<MAX_WIDTH>`), 1 scratch row,
/// and 1 delayed RGB row (~6.6 KB SRAM for up to `MAX_WIDTH = 768`), allowing microcontrollers
/// without PSRAM framebuffers to process arbitrary image heights row-by-row over DMA or UART.
pub struct McuStreamingRowProcessor<const MAX_WIDTH: usize> {
    pub config: McuEngineConfig,
    line_buffer: LineBuffer3<MAX_WIDTH>,
    scratch_row: [u8; MAX_WIDTH],
    prev_rgb_row: [[u8; 3]; MAX_WIDTH],
    active_width: usize,
    rows_pushed: usize,
    pub smoothed_luma: f32,
    pub applied_knee_luma: f32,
    pub last_p2_luma: f32,
    pub last_p95_luma: f32,
    pub last_sat_ratio: f32,
    pub scene_params: McuSceneToneParams,
}

impl<const MAX_WIDTH: usize> McuStreamingRowProcessor<MAX_WIDTH> {
    pub fn new(config: McuEngineConfig, active_width: usize) -> Self {
        let clamped_w = active_width.min(MAX_WIDTH);
        Self {
            config,
            line_buffer: LineBuffer3::new(),
            scratch_row: [0u8; MAX_WIDTH],
            prev_rgb_row: [[0u8; 3]; MAX_WIDTH],
            active_width: clamped_w,
            rows_pushed: 0,
            smoothed_luma: 16.0,
            applied_knee_luma: 16.0,
            last_p2_luma: 0.0,
            last_p95_luma: 64.0,
            last_sat_ratio: 0.0,
            scene_params: McuSceneToneParams::default(),
        }
    }

    /// Resets row ring cursors for the next streaming frame while preserving temporal EMA state.
    pub fn begin_frame(&mut self, active_width: usize) {
        self.active_width = active_width.min(MAX_WIDTH);
        self.line_buffer.reset();
        self.rows_pushed = 0;
    }

    /// Resets all temporal and AEC state to cold start.
    pub fn reset(&mut self) {
        self.line_buffer.reset();
        self.scratch_row.fill(0);
        self.prev_rgb_row.fill([0u8; 3]);
        self.rows_pushed = 0;
        self.smoothed_luma = 16.0;
        self.applied_knee_luma = 16.0;
        self.last_p2_luma = 0.0;
        self.last_p95_luma = 64.0;
        self.last_sat_ratio = 0.0;
        self.scene_params = McuSceneToneParams::default();
    }

    /// Switches tactical display phosphor mode dynamically without reallocation.
    pub fn set_display_mode(&mut self, mode: DisplayMode) {
        self.config.display_mode = mode;
        self.config.phosphor_lut = match mode {
            DisplayMode::TacticalGreenPhosphor => PhosphorLut::p43_green(),
            DisplayMode::TacticalWhitePhosphor => PhosphorLut::p45_white(),
            DisplayMode::HighContrastRecon => PhosphorLut::recon_amber(),
            _ => PhosphorLut::p45_white(),
        };
    }

    /// Updates adaptive bidirectional LUT and glare floor parameters from AEC telemetry.
    pub fn configure_scene(
        &mut self,
        mean_luma: f32,
        p2_luma: f32,
        p95_luma: f32,
        sat_ratio: f32,
        frame_count: usize,
    ) {
        self.last_p2_luma = p2_luma;
        self.last_p95_luma = p95_luma;
        self.last_sat_ratio = sat_ratio;

        if self.config.enable_adaptive_knee {
            let smoothed = if frame_count == 0 {
                mean_luma
            } else {
                (mean_luma + 15.0 * self.smoothed_luma) / 16.0
            };
            self.smoothed_luma = smoothed;

            if frame_count == 0 || (smoothed - self.applied_knee_luma).abs() >= 0.5 {
                self.applied_knee_luma = smoothed;
                self.config.autogating_lut = AutoGatingLut::new_bidirectional(
                    2.8,
                    0.60,
                    0.88,
                    smoothed,
                    p95_luma,
                    sat_ratio,
                );
            }
        }

        self.scene_params = McuSceneToneParams::from_scene_stats(
            self.applied_knee_luma,
            p2_luma,
            p95_luma,
            sat_ratio,
        );
    }

    /// Pushes one incoming RGB8 row (`active_width * 3` bytes) into the circular line buffer
    /// and optional caller-owned temporal history row (`active_width` bytes).
    ///
    /// Returns `true` when an output RGB8 row for `y - 1` has been written to `out_rgb_row`.
    pub fn push_rgb_row(
        &mut self,
        rgb_row: &[u8],
        temporal_row: Option<&mut [u8]>,
        out_rgb_row: &mut [u8],
    ) -> bool {
        let w = self.active_width;
        if w == 0 || rgb_row.len() < w * 3 || out_rgb_row.len() < w * 3 {
            return false;
        }

        let motion_thresh = self.config.motion_threshold_adu;

        if let Some(temp_buf) = temporal_row {
            for ((px, old_acc), dst) in rgb_row[..w * 3]
                .chunks_exact(3)
                .zip(temp_buf[..w].iter_mut())
                .zip(self.scratch_row[..w].iter_mut())
            {
                let eff_y = (((px[0] as u32) * 77 + (px[1] as u32) * 150 + (px[2] as u32) * 29) >> 8) as u8;
                let diff = abs_diff_u8(eff_y, *old_acc);
                let new_acc = if diff < motion_thresh {
                    ema_blend_static_u8(eff_y, *old_acc)
                } else {
                    ema_blend_motion_u8(eff_y, *old_acc)
                };
                *old_acc = new_acc;
                *dst = new_acc;
            }
        } else {
            for (px, dst) in rgb_row[..w * 3]
                .chunks_exact(3)
                .zip(self.scratch_row[..w].iter_mut())
            {
                *dst = (((px[0] as u32) * 77 + (px[1] as u32) * 150 + (px[2] as u32) * 29) >> 8) as u8;
            }
        }

        self.line_buffer.push_line(&self.scratch_row[..w]);
        self.rows_pushed += 1;

        let emitted = if self.line_buffer.is_ready() {
            let (top, mid, bot) = self.line_buffer.get_window();
            let top_slice = if self.rows_pushed == 2 {
                &mid[..w]
            } else {
                &top[..w]
            };
            process_mcu_filtered_row(
                top_slice,
                &mid[..w],
                &bot[..w],
                &mut self.scratch_row[..w],
                &self.prev_rgb_row[..w].as_flattened(),
                &mut out_rgb_row[..w * 3],
                &self.scene_params,
                &self.config,
            );
            true
        } else {
            false
        };

        self.prev_rgb_row[..w].as_flattened_mut().copy_from_slice(&rgb_row[..w * 3]);
        emitted
    }

    /// Emits the final buffered bottom row (`y = H - 1`) after all rows have been pushed.
    pub fn finish_last_row(&mut self, out_rgb_row: &mut [u8]) -> bool {
        let w = self.active_width;
        if w == 0 || self.rows_pushed == 0 || out_rgb_row.len() < w * 3 {
            return false;
        }

        let (_, mid, bot) = self.line_buffer.get_window();
        let (top_slice, center_slice) = if self.rows_pushed == 1 {
            // Single-row image: newest row was just written into `bot`
            (&bot[..w], &bot[..w])
        } else {
            (&mid[..w], &bot[..w])
        };

        process_mcu_filtered_row(
            top_slice,
            center_slice,
            center_slice,
            &mut self.scratch_row[..w],
            self.prev_rgb_row[..w].as_flattened(),
            &mut out_rgb_row[..w * 3],
            &self.scene_params,
            &self.config,
        );
        true
    }

    /// Convenience helper processing a contiguous in-memory RGB8 frame buffer on bare-metal targets.
    pub fn process_rgb_buffer(
        &mut self,
        in_rgb: &[u8],
        out_rgb: &mut [u8],
        width: usize,
        height: usize,
        mut temporal_buf: Option<&mut [u8]>,
        frame_count: usize,
    ) {
        let w = width.min(MAX_WIDTH);
        if w == 0 || height == 0 || in_rgb.len() < w * height * 3 || out_rgb.len() < w * height * 3 {
            return;
        }

        let (mean, p2, p95, sat) = probe_aec_from_rgb_bytes(in_rgb, w, height);
        self.configure_scene(mean, p2, p95, sat, frame_count);
        self.begin_frame(w);

        let stride = w * 3;
        for y in 0..height {
            let in_row = &in_rgb[y * stride..(y + 1) * stride];
            let temp_slice = match temporal_buf.as_deref_mut() {
                Some(buf) if frame_count > 0 && buf.len() >= (y + 1) * w => {
                    Some(&mut buf[y * w..(y + 1) * w])
                }
                Some(buf) if buf.len() >= (y + 1) * w => {
                    for x in 0..w {
                        let b = x * 3;
                        buf[y * w + x] = (((in_row[b] as u32) * 77
                            + (in_row[b + 1] as u32) * 150
                            + (in_row[b + 2] as u32) * 29)
                            >> 8) as u8;
                    }
                    None
                }
                _ => None,
            };

            if y >= 1 {
                let out_row = &mut out_rgb[(y - 1) * stride..y * stride];
                self.push_rgb_row(in_row, temp_slice, out_row);
            } else {
                // Row 0 never emits an output row yet; safe to pass row 0 scratch (overwritten on y == 1 or finish_last_row)
                self.push_rgb_row(in_row, temp_slice, &mut out_rgb[..stride]);
            }
        }

        let last_out = &mut out_rgb[(height - 1) * stride..height * stride];
        self.finish_last_row(last_out);
    }
}

/// Real-Time MCU NightVision Engine with row-by-row streaming (`std` / host & PSRAM targets).
#[cfg(feature = "std")]
pub struct McuNightVisionEngine<const WIDTH: usize, const HEIGHT: usize> {
    pub config: McuEngineConfig,
    /// Circular 3-line spatial buffer (< 2KB SRAM)
    line_buffer: LineBuffer3<WIDTH>,
    /// Single 8-bit rolling temporal luma buffer (e.g. in internal SRAM or ESP32-S3 PSRAM)
    temporal_luma_buffer: Vec<u8>,
    /// Pre-allocated scratch row for spatial filter output
    scratch_row: [u8; WIDTH],
    frame_count: usize,
    smoothed_luma: f32,
    applied_knee_luma: f32,
    pub last_p2_luma: f32,
    pub last_exposure_report: ExposureMeteringReport,
}

#[cfg(feature = "std")]
impl<const WIDTH: usize, const HEIGHT: usize> McuNightVisionEngine<WIDTH, HEIGHT> {
    pub fn new(config: McuEngineConfig) -> Self {
        Self {
            config,
            line_buffer: LineBuffer3::new(),
            temporal_luma_buffer: vec![0u8; WIDTH * HEIGHT],
            scratch_row: [0u8; WIDTH],
            frame_count: 0,
            smoothed_luma: 16.0,
            applied_knee_luma: 16.0,
            last_p2_luma: 0.0,
            last_exposure_report: ExposureMeteringReport::default(),
        }
    }

    /// Reset engine internal state.
    pub fn reset(&mut self) {
        self.line_buffer.reset();
        self.temporal_luma_buffer.fill(0);
        self.frame_count = 0;
        self.smoothed_luma = 16.0;
        self.applied_knee_luma = 16.0;
        self.last_p2_luma = 0.0;
        self.last_exposure_report = ExposureMeteringReport::default();
    }

    /// Returns the latest exposure metering report.
    pub fn exposure_report(&self) -> ExposureMeteringReport {
        self.last_exposure_report
    }

    /// Process a complete video frame using the MCU streaming line-buffered pipeline.
    pub fn process_frame_streaming(&mut self, input_frame: &RgbImage) -> RgbImage {
        let mut output_frame = ImageBuffer::new(WIDTH as u32, HEIGHT as u32);
        self.line_buffer.reset();

        if self.config.enable_adaptive_knee && (WIDTH * HEIGHT) > 0 {
            let (current_mean, p2_luma, p95_luma, sat_ratio) =
                probe_aec_from_rgb_bytes(input_frame.as_raw(), WIDTH, HEIGHT);
            self.last_p2_luma = p2_luma;
            self.last_exposure_report = ExposureMeteringReport::compute(current_mean, p95_luma, sat_ratio);

            let smoothed = if self.frame_count == 0 {
                current_mean
            } else {
                (current_mean + 15.0 * self.smoothed_luma) / 16.0
            };
            self.smoothed_luma = smoothed;

            if self.frame_count == 0 || (smoothed - self.applied_knee_luma).abs() >= 0.5 {
                self.applied_knee_luma = smoothed;
                self.config.autogating_lut = AutoGatingLut::new_bidirectional(
                    2.8,
                    0.60,
                    0.88,
                    smoothed,
                    p95_luma,
                    sat_ratio,
                );
            }
        }

        let motion_thresh = self.config.motion_threshold_adu;
        let scene_params = McuSceneToneParams::from_scene_stats(
            self.applied_knee_luma,
            self.last_p2_luma,
            self.last_exposure_report.p95_luma,
            self.last_exposure_report.saturated_pixel_fraction,
        );

        let in_raw = input_frame.as_raw();
        let out_raw = output_frame.as_mut();
        let stride = WIDTH * 3;

        for y in 0..HEIGHT {
            let mut temporal_line = [0u8; WIDTH];
            for x in 0..WIDTH {
                let p_base = y * stride + x * 3;
                let eff_y = (((in_raw[p_base] as u32) * 77
                    + (in_raw[p_base + 1] as u32) * 150
                    + (in_raw[p_base + 2] as u32) * 29)
                    >> 8) as u8;

                let buf_idx = y * WIDTH + x;
                let old_acc = self.temporal_luma_buffer[buf_idx];

                let new_acc = if self.frame_count == 0 {
                    eff_y
                } else {
                    let diff = abs_diff_u8(eff_y, old_acc);
                    if diff < motion_thresh {
                        ema_blend_static_u8(eff_y, old_acc)
                    } else {
                        ema_blend_motion_u8(eff_y, old_acc)
                    }
                };

                self.temporal_luma_buffer[buf_idx] = new_acc;
                temporal_line[x] = new_acc;
            }

            self.line_buffer.push_line(&temporal_line);

            if self.line_buffer.is_ready() && y >= 1 {
                let (top, mid, bot) = self.line_buffer.get_window();
                let top_slice = if y == 1 { mid } else { top };
                let out_y = y - 1;
                process_mcu_filtered_row(
                    top_slice,
                    mid,
                    bot,
                    &mut self.scratch_row,
                    &in_raw[out_y * stride..(out_y + 1) * stride],
                    &mut out_raw[out_y * stride..(out_y + 1) * stride],
                    &scene_params,
                    &self.config,
                );
            }
        }

        if HEIGHT > 0 {
            let last_y = HEIGHT - 1;
            let (_, mid, bot) = self.line_buffer.get_window();
            let (top_slice, center_slice) = if HEIGHT == 1 {
                (bot, bot)
            } else {
                (mid, bot)
            };
            process_mcu_filtered_row(
                top_slice,
                center_slice,
                center_slice,
                &mut self.scratch_row,
                &in_raw[last_y * stride..(last_y + 1) * stride],
                &mut out_raw[last_y * stride..(last_y + 1) * stride],
                &scene_params,
                &self.config,
            );
        }

        self.frame_count += 1;
        output_frame
    }
}

#[cfg(feature = "std")]
impl<const WIDTH: usize, const HEIGHT: usize> FrameProcessor for McuNightVisionEngine<WIDTH, HEIGHT> {
    fn process_frame_into(&mut self, input: &RgbImage, output: &mut RgbImage) {
        let (w, h) = input.dimensions();
        if (w as usize) != WIDTH || (h as usize) != HEIGHT {
            return;
        }
        if output.dimensions() != (w, h) {
            *output = ImageBuffer::new(w, h);
        }
        let enhanced = self.process_frame_streaming(input);
        output.copy_from_slice(enhanced.as_raw());
    }

    fn process_frame(&mut self, input: &RgbImage) -> RgbImage {
        self.process_frame_streaming(input)
    }

    fn reset(&mut self) {
        self.reset();
    }

    fn set_display_mode(&mut self, mode: DisplayMode) {
        self.config.display_mode = mode;
        self.config.phosphor_lut = match mode {
            DisplayMode::TacticalGreenPhosphor => PhosphorLut::p43_green(),
            DisplayMode::TacticalWhitePhosphor => PhosphorLut::p45_white(),
            DisplayMode::HighContrastRecon => PhosphorLut::recon_amber(),
            _ => PhosphorLut::p45_white(),
        };
    }

    fn display_mode(&self) -> DisplayMode {
        self.config.display_mode
    }

    fn backend_name(&self) -> &'static str {
        "MCU Fixed-Point Streaming (Static Memory Buffer)"
    }

    fn exposure_report(&self) -> Option<ExposureMeteringReport> {
        Some(self.last_exposure_report)
    }
}

/// Dynamic resolution adapter for MCU streaming night vision engine.
///
/// Implements FrameProcessor for any runtime resolution (VGA, 720p, etc.)
/// using a minimal 3-line sliding window and integer bit-shifts.
#[cfg(feature = "std")]
pub struct McuDynamicProcessor {
    pub config: McuEngineConfig,
    temporal_luma_buffer: Vec<u8>,
    line_buffer: Vec<u8>,
    scratch_row: Vec<u8>,
    width: usize,
    height: usize,
    frame_count: usize,
    smoothed_luma: f32,
    applied_knee_luma: f32,
    pub last_p2_luma: f32,
    pub last_exposure_report: ExposureMeteringReport,
}

#[cfg(feature = "std")]
impl McuDynamicProcessor {
    pub fn new(config: McuEngineConfig) -> Self {
        Self {
            config,
            temporal_luma_buffer: Vec::new(),
            line_buffer: Vec::new(),
            scratch_row: Vec::new(),
            width: 0,
            height: 0,
            frame_count: 0,
            smoothed_luma: 16.0,
            applied_knee_luma: 16.0,
            last_p2_luma: 0.0,
            last_exposure_report: ExposureMeteringReport::default(),
        }
    }

    pub fn reset(&mut self) {
        self.temporal_luma_buffer.fill(0);
        self.line_buffer.fill(0);
        self.scratch_row.fill(0);
        self.frame_count = 0;
        self.smoothed_luma = 16.0;
        self.applied_knee_luma = 16.0;
        self.last_p2_luma = 0.0;
        self.last_exposure_report = ExposureMeteringReport::default();
    }

    /// Process a frame into a newly allocated RgbImage.
    pub fn process_frame(&mut self, input: &RgbImage) -> RgbImage {
        let mut out = ImageBuffer::new(input.width(), input.height());
        self.process_frame_into(input, &mut out);
        out
    }

    /// Returns the latest exposure metering report.
    pub fn exposure_report(&self) -> ExposureMeteringReport {
        self.last_exposure_report
    }
}

#[cfg(feature = "std")]
impl FrameProcessor for McuDynamicProcessor {
    fn process_frame_into(&mut self, input: &RgbImage, output: &mut RgbImage) {
        let (w_u32, h_u32) = input.dimensions();
        let (w, h) = (w_u32 as usize, h_u32 as usize);

        if self.width != w || self.height != h {
            self.width = w;
            self.height = h;
            self.temporal_luma_buffer = vec![0u8; w * h];
            self.line_buffer = vec![0u8; w * 3];
            self.scratch_row = vec![0u8; w];
            self.frame_count = 0;
            self.smoothed_luma = 16.0;
            self.applied_knee_luma = 16.0;
            self.last_p2_luma = 0.0;
            self.last_exposure_report = ExposureMeteringReport::default();
        }

        if output.dimensions() != (w_u32, h_u32) {
            *output = ImageBuffer::new(w_u32, h_u32);
        }

        if self.config.enable_adaptive_knee && (w * h) > 0 {
            let (current_mean, p2_luma, p95_luma, sat_ratio) =
                probe_aec_from_rgb_bytes(input.as_raw(), w, h);
            self.last_p2_luma = p2_luma;
            self.last_exposure_report = ExposureMeteringReport::compute(current_mean, p95_luma, sat_ratio);

            let smoothed = if self.frame_count == 0 {
                current_mean
            } else {
                (current_mean + 15.0 * self.smoothed_luma) / 16.0
            };
            self.smoothed_luma = smoothed;

            if self.frame_count == 0 || (smoothed - self.applied_knee_luma).abs() >= 0.5 {
                self.applied_knee_luma = smoothed;
                self.config.autogating_lut = AutoGatingLut::new_bidirectional(
                    2.8,
                    0.60,
                    0.88,
                    smoothed,
                    p95_luma,
                    sat_ratio,
                );
            }
        }

        let motion_thresh = self.config.motion_threshold_adu;
        let scene_params = McuSceneToneParams::from_scene_stats(
            self.applied_knee_luma,
            self.last_p2_luma,
            self.last_exposure_report.p95_luma,
            self.last_exposure_report.saturated_pixel_fraction,
        );

        let in_raw = input.as_raw();
        let out_raw = output.as_mut();
        let stride = w * 3;
        let mut cur_line_idx = 0usize;
        let mut lines_pushed = 0usize;

        for y in 0..h {
            let line_offset = cur_line_idx * w;
            for x in 0..w {
                let p_base = y * stride + x * 3;
                let eff_y = (((in_raw[p_base] as u32) * 77
                    + (in_raw[p_base + 1] as u32) * 150
                    + (in_raw[p_base + 2] as u32) * 29)
                    >> 8) as u8;

                let buf_idx = y * w + x;
                let old_acc = self.temporal_luma_buffer[buf_idx];

                let new_acc = if self.frame_count == 0 {
                    eff_y
                } else {
                    let diff = abs_diff_u8(eff_y, old_acc);
                    if diff < motion_thresh {
                        ema_blend_static_u8(eff_y, old_acc)
                    } else {
                        ema_blend_motion_u8(eff_y, old_acc)
                    }
                };

                self.temporal_luma_buffer[buf_idx] = new_acc;
                self.line_buffer[line_offset + x] = new_acc;
            }

            cur_line_idx = (cur_line_idx + 1) % 3;
            lines_pushed += 1;

            if lines_pushed >= 2 && y >= 1 {
                let top_idx = cur_line_idx * w;
                let mid_idx = ((cur_line_idx + 1) % 3) * w;
                let bot_idx = ((cur_line_idx + 2) % 3) * w;

                let top_src = if y == 1 {
                    &self.line_buffer[mid_idx..mid_idx + w]
                } else {
                    &self.line_buffer[top_idx..top_idx + w]
                };
                let mid = &self.line_buffer[mid_idx..mid_idx + w];
                let bot = &self.line_buffer[bot_idx..bot_idx + w];

                let out_y = y - 1;
                process_mcu_filtered_row(
                    top_src,
                    mid,
                    bot,
                    &mut self.scratch_row,
                    &in_raw[out_y * stride..(out_y + 1) * stride],
                    &mut out_raw[out_y * stride..(out_y + 1) * stride],
                    &scene_params,
                    &self.config,
                );
            }
        }

        if h > 0 {
            let last_y = h - 1;
            let mid_idx = ((cur_line_idx + 1) % 3) * w;
            let bot_idx = ((cur_line_idx + 2) % 3) * w;

            let (top_src, center_src) = if h == 1 {
                (&self.line_buffer[bot_idx..bot_idx + w], &self.line_buffer[bot_idx..bot_idx + w])
            } else {
                (&self.line_buffer[mid_idx..mid_idx + w], &self.line_buffer[bot_idx..bot_idx + w])
            };

            process_mcu_filtered_row(
                top_src,
                center_src,
                center_src,
                &mut self.scratch_row,
                &in_raw[last_y * stride..(last_y + 1) * stride],
                &mut out_raw[last_y * stride..(last_y + 1) * stride],
                &scene_params,
                &self.config,
            );
        }

        self.frame_count += 1;
    }

    fn reset(&mut self) {
        self.reset();
    }

    fn set_display_mode(&mut self, mode: DisplayMode) {
        self.config.display_mode = mode;
        self.config.phosphor_lut = match mode {
            DisplayMode::TacticalGreenPhosphor => PhosphorLut::p43_green(),
            DisplayMode::TacticalWhitePhosphor => PhosphorLut::p45_white(),
            DisplayMode::HighContrastRecon => PhosphorLut::recon_amber(),
            _ => PhosphorLut::p45_white(),
        };
    }

    fn display_mode(&self) -> DisplayMode {
        self.config.display_mode
    }

    fn backend_name(&self) -> &'static str {
        "MCU Fixed-Point Streaming (Dynamic Adapter)"
    }

    fn exposure_report(&self) -> Option<ExposureMeteringReport> {
        Some(self.last_exposure_report)
    }
}
