//! Deterministic Physics-Based Edge-Preserving Spatial Filter for MCUs.
//!
//! Replaces runtime variance calculations and floating-point divisions with
//! physical Poisson-Gaussian noise thresholding and bit-shifting math.

use crate::fixed_math::abs_diff_u8;
use crate::lut::DeterministicNoiseLut;

/// Compile-time Q16 reciprocal table for exact integer division by neighbor count `1..=9`.
/// Guarantees `((sum as u32 * RECIP_Q16[c]) >> 16) == (sum / c)` bit-for-bit with zero CPU division.
const RECIP_Q16: [u32; 10] = [0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282];

/// Filters a row using 3x3 local neighborhood and deterministic noise thresholding.
///
/// Preserves sharp edges (text, silhouettes) while aggressively smoothing flat sensor static.
pub fn filter_line_deterministic_slice(
    top: &[u8],
    mid: &[u8],
    bot: &[u8],
    out: &mut [u8],
    noise_lut: &DeterministicNoiseLut,
) {
    let width = mid.len();
    if width < 3 || top.len() < width || bot.len() < width || out.len() < width {
        return;
    }

    let top = &top[..width];
    let mid = &mid[..width];
    let bot = &bot[..width];
    let out = &mut out[..width];

    out[0] = mid[0];
    out[width - 1] = mid[width - 1];

    // Window iteration eliminates per-pixel array bounds checks in release builds on MCUs.
    for (((t_win, m_win), b_win), out_px) in top
        .windows(3)
        .zip(mid.windows(3))
        .zip(bot.windows(3))
        .zip(out[1..width - 1].iter_mut())
    {
        let center = m_win[1];
        let threshold = noise_lut.noise_threshold(center);

        let mut sum = center as u16;
        let mut count = 1usize;

        let t0 = t_win[0];
        let t1 = t_win[1];
        let t2 = t_win[2];
        let m0 = m_win[0];
        let m2 = m_win[2];
        let b0 = b_win[0];
        let b1 = b_win[1];
        let b2 = b_win[2];

        if abs_diff_u8(t0, center) < threshold { sum += t0 as u16; count += 1; }
        if abs_diff_u8(t1, center) < threshold { sum += t1 as u16; count += 1; }
        if abs_diff_u8(t2, center) < threshold { sum += t2 as u16; count += 1; }
        if abs_diff_u8(m0, center) < threshold { sum += m0 as u16; count += 1; }
        if abs_diff_u8(m2, center) < threshold { sum += m2 as u16; count += 1; }
        if abs_diff_u8(b0, center) < threshold { sum += b0 as u16; count += 1; }
        if abs_diff_u8(b1, center) < threshold { sum += b1 as u16; count += 1; }
        if abs_diff_u8(b2, center) < threshold { sum += b2 as u16; count += 1; }

        *out_px = (((sum as u32) * RECIP_Q16[count]) >> 16) as u8;
    }
}

/// Fixed-width const generic variant of deterministic row filter.
#[inline(always)]
pub fn filter_line_deterministic<const WIDTH: usize>(
    top: &[u8; WIDTH],
    mid: &[u8; WIDTH],
    bot: &[u8; WIDTH],
    out: &mut [u8; WIDTH],
    noise_lut: &DeterministicNoiseLut,
) {
    filter_line_deterministic_slice(top, mid, bot, out, noise_lut);
}

/// Lightweight single-scale integer unsharp mask for local contrast enhancement.
/// Matches the continuous 1.25x high-frequency detail injection law of the Desktop ISP:
///   Y_sharp = orig + 1.25 * (orig - blur) = orig + detail + (detail >> 2)
/// Replaces heavy multi-scale Retinex with 2 bit-shifts and additions per pixel (1 clock cycle).
#[inline(always)]
pub fn integer_unsharp_mask(original: u8, blurred: u8, boost_shift: u8) -> u8 {
    let orig = original as i16;
    let blur = blurred as i16;
    let detail = orig - blur;

    // Fixed-point unsharp detail amplification:
    // When boost_shift == 1: 1.25x boost (detail + (detail >> 2)), matching Desktop FPU acuity.
    // When boost_shift == 2: 2.25x boost for high-exposure glare recovery: (orig + (detail << 1) + (detail >> 2)).
    // When boost_shift == 0: 2.0x boost (detail << 1).
    // Otherwise fallback to classic attenuation: (detail >> boost_shift).
    let boosted = if boost_shift == 1 {
        orig + detail + (detail >> 2)
    } else if boost_shift == 2 {
        orig + (detail << 1) + (detail >> 2)
    } else if boost_shift == 0 {
        orig + (detail << 1)
    } else {
        orig + (detail >> boost_shift)
    };
    boosted.clamp(0, 255) as u8
}

