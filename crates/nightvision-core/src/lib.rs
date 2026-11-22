//! NightVision: Next-Generation Digital Computational Night Vision Engine in Rust.
//!
//! Solves the fundamental limits of analog vacuum-tube night vision and thermal cameras:
//! 1. Prohibitive Cost -> Runs on commodity CMOS sensors.
//! 2. Fragile Hardware & Flare Damage -> Solid state with digital auto-gating.
//! 3. Monochrome Quality -> Full-Color Night Vision with tactical phosphor options.
//! 4. Thermal Limitations -> High-resolution optical transmission through glass with fine text/details.
//! 5. Digital Sensor Noise -> Physics-based CMOS modeling, motion-compensated temporal SNR accumulation,
//!    edge-preserving guided denoising, Retinex reflectance recovery, and CLAHE.
//! 6. Extreme Overexposure & Glare Flare -> Optical veiling glare floor inversion, anchored 55/45 power shoulder
//!    LUT, and closed-loop Hardware Auto-Exposure Control (AEC) telemetry.

pub mod enhancement;
pub mod fusion;
pub mod highlight_recovery;
pub mod optical_bloom;
pub mod soft_knee;
pub mod isp;
pub mod metrics;
pub mod modes;
pub mod pipeline;
pub mod processor;
pub mod sensor;
pub mod spatial;
pub mod temporal;

pub use enhancement::{apply_clahe, apply_exposure_and_autogating, apply_retinex, EnhancementConfig};
pub use fusion::fuse_exposure_bracket;
pub use highlight_recovery::{recover_highlights_planar, HighlightAlgorithm, HighlightConfig, HighlightScratch};
pub use isp::ImageSignalProcessor;
pub use metrics::{calculate_psnr, calculate_snr_db, calculate_ssim};
pub use modes::{render_mode, DisplayMode};
pub use optical_bloom::{inject_optical_bloom_planar, BloomConfig, BloomScratch};
pub use pipeline::{NightVisionPipeline, PipelineConfig, StageBreakdown};
pub use processor::FrameProcessor;
#[cfg(feature = "synthetic-sim")]
pub use sensor::CmosSensorSimulator;
pub use sensor::{
    AecSensorCommand, CmosSensorConfig, ExposureMeteringReport, LuxLevel, SceneLightingRegime,
    SensorSimulationStats,
};
pub use soft_knee::{filmic_tonemap, highlight_desaturate, FilmicConfig};
pub use spatial::{denoise_image, SpatialDenoiseConfig};
pub use temporal::{AdaptiveTemporalAccumulator, TemporalConfig};

#[cfg(any(test, feature = "synthetic-sim"))]
use image::{ImageBuffer, Rgb, RgbImage};

/// Generates a synthetic test chart containing fine resolution bars, text patterns,
/// and color checker blocks for ground-truth benchmarking without external assets.
#[cfg(any(test, feature = "synthetic-sim"))]
pub fn generate_synthetic_test_scene(width: u32, height: u32) -> RgbImage {
    let mut img = ImageBuffer::new(width, height);

    // Color checker palette (Macbeth-like reference patches)
    let palette: [[u8; 3]; 12] = [
        [115, 82, 68],    // dark skin
        [194, 150, 130],  // light skin
        [98, 122, 157],   // blue sky
        [87, 108, 67],    // foliage
        [133, 128, 177],  // blue flower
        [103, 189, 170],  // bluish green
        [214, 126, 44],   // orange
        [80, 91, 166],    // purplish blue
        [193, 90, 99],    // moderate red
        [94, 60, 108],    // purple
        [157, 188, 64],   // yellow green
        [224, 163, 46],   // orange yellow
    ];

    for y in 0..height {
        for x in 0..width {
            let pixel = if y < height / 2 && x < width / 2 {
                let cell_x = (x / (width / 8)).min(3) as usize;
                let cell_y = (y / (height / 6)).min(2) as usize;
                let idx = (cell_y * 4 + cell_x) % palette.len();
                palette[idx]
            } else if y < height / 2 && x >= width / 2 {
                let freq = ((x - width / 2) as f32 / 8.0).sin();
                let v = if freq > 0.0 { 220 } else { 35 };
                [v, v, v]
            } else if y >= height / 2 && x < width / 2 {
                let grad = ((x as f32 / (width as f32 / 2.0)) * 220.0) as u8;
                [grad, (grad / 2), (220 - grad)]
            } else {
                let rel_x = x - width / 2;
                let rel_y = y - height / 2;
                if (rel_x % 40 > 10 && rel_x % 40 < 30) && (rel_y % 50 > 15 && rel_y % 50 < 40) {
                    [235, 195, 120]
                } else {
                    [45, 45, 55]
                }
            };

            let mut final_pixel = pixel;

            // High-contrast simulated text strip across the center
            if y >= height / 2 - 15 && y <= height / 2 + 15 {
                let char_pattern = (x / 12) % 2 == 0 && (y % 6 > 1);
                if char_pattern {
                    final_pixel = [250, 250, 250]; // White text
                } else {
                    final_pixel = [15, 15, 15]; // Black background behind text
                }
            }

            img.put_pixel(x, y, Rgb(final_pixel));
        }
    }

    img
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipeline_smoke() {
        let test_scene = generate_synthetic_test_scene(160, 120);
        let simulator = CmosSensorSimulator::new(CmosSensorConfig::default());
        let (noisy_frame, stats) = simulator.simulate_low_light(&test_scene, LuxLevel::Starlight, None);

        assert_eq!(noisy_frame.dimensions(), (160, 120));
        assert!(stats.digital_gain_applied > 1.0);

        let mut pipeline = NightVisionPipeline::new(PipelineConfig::default());
        let enhanced = pipeline.process_frame(&noisy_frame);
        assert_eq!(enhanced.dimensions(), (160, 120));

        let psnr_noisy = calculate_psnr(&test_scene, &noisy_frame);
        let psnr_enhanced = calculate_psnr(&test_scene, &enhanced);
        println!("PSNR Noisy: {:.2} dB, Enhanced: {:.2} dB", psnr_noisy, psnr_enhanced);
    }

    #[test]
    fn test_desktop_frame_processor_seam() {
        let test_scene = generate_synthetic_test_scene(160, 120);
        let mut processor = NightVisionPipeline::new(PipelineConfig::default());

        assert_eq!(processor.backend_name(), "Desktop SOTA Physics Engine (Physics-Gated Planar FPU)");

        processor.set_display_mode(DisplayMode::TacticalGreenPhosphor);
        assert_eq!(processor.display_mode(), DisplayMode::TacticalGreenPhosphor);

        let mut out_frame = image::RgbImage::new(160, 120);
        processor.process_frame_into(&test_scene, &mut out_frame);
        assert_eq!(out_frame.dimensions(), (160, 120));

        let out_alloc = processor.process_frame(&test_scene);
        assert_eq!(out_alloc.dimensions(), (160, 120));

        processor.reset();
    }

    #[test]
    fn test_isp_planar_zero_alloc_seam() {
        let test_scene = generate_synthetic_test_scene(160, 120);
        let mut isp = ImageSignalProcessor::new(PipelineConfig::fast_realtime());

        assert_eq!(isp.backend_name(), "Desktop Deep ISP (Physics-Gated Planar FPU)");

        isp.set_display_mode(DisplayMode::TacticalWhitePhosphor);
        assert_eq!(isp.display_mode(), DisplayMode::TacticalWhitePhosphor);

        let mut out_frame = image::RgbImage::new(160, 120);
        isp.process_frame_into(&test_scene, &mut out_frame);
        assert_eq!(out_frame.dimensions(), (160, 120));

        let out_alloc = isp.process_frame(&test_scene);
        assert_eq!(out_alloc.dimensions(), (160, 120));
        isp.reset();
    }

    #[test]
    fn test_bidirectional_hdr_and_exposure_telemetry() {
        let mut isp = ImageSignalProcessor::new(PipelineConfig::default());
        isp.set_display_mode(DisplayMode::FullColor);

        // 1. Test extreme overexposure / photodiode saturation (Y = 255)
        let mut sat_frame = ImageBuffer::new(64, 64);
        for p in sat_frame.pixels_mut() {
            *p = Rgb([255, 255, 255]);
        }
        let out_sat = isp.process_frame(&sat_frame);
        let rep = isp.exposure_report();
        assert_eq!(rep.regime, SceneLightingRegime::FullSaturation);
        assert!(rep.saturated_pixel_fraction > 0.90);
        assert!(rep.recommended_ev_shift < -3.0);

        // Verify Dual Chroma Gate: saturated highlight must be pure neutral without color fringing
        let sample = out_sat.get_pixel(32, 32);
        assert_eq!(sample[0], sample[1]);
        assert_eq!(sample[1], sample[2]);
        assert!(sample[0] >= 250); // Saturated specular highlight preserved at clean crisp white

        // 2. Test ultra-dark scene (Y < 8.0 ADU)
        isp.reset();
        let mut dark_frame = ImageBuffer::new(64, 64);
        for p in dark_frame.pixels_mut() {
            *p = Rgb([4, 4, 4]);
        }
        let out_dark = isp.process_frame(&dark_frame);
        let rep_dark = isp.exposure_report();
        assert_eq!(rep_dark.regime, SceneLightingRegime::UltraDark);
        assert!(rep_dark.recommended_ev_shift > 3.0);
        assert!(out_dark.get_pixel(32, 32)[0] > 4); // Lifted by Hermite shadow knee
    }
}
