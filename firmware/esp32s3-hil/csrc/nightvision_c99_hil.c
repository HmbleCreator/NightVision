// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Senthil-Commercial
// Pure C99 (-std=c99 -O3) Bare-Metal Verification & Benchmark Suite for ESP32-S3.

#include "nightvision.h"
#include "nightvision_tables.h"

typedef struct {
    uint32_t tests_passed;
    uint32_t tests_total;
    uint32_t qvga_row_cycles_c99;
    uint32_t vga_row_cycles_c99;
    uint32_t qvga_row_cycles_ffi;
    uint32_t vga_row_cycles_ffi;
    uint32_t ffi_parity_mismatches;
    uint32_t version_ok;
    uint32_t isqrt_parity_ok;
    uint32_t unsharp_parity_ok;
    uint32_t lut_monotone_ok;
    uint32_t phosphor_lut_ok;
    uint32_t flash_tables_bytes;
    uint8_t  sample_out[8];
    uint8_t  sample_p45_rgb[3];
    uint8_t  sample_p43_rgb[3];
} nightvision_c99_report_t;

static inline uint32_t read_xtensa_ccount(void) {
    uint32_t ccount;
    __asm__ volatile("rsr %0, ccount" : "=a"(ccount));
    return ccount;
}

static inline uint8_t c99_abs_diff_u8(uint8_t a, uint8_t b) {
    return (a > b) ? (uint8_t)(a - b) : (uint8_t)(b - a);
}

static void c99_filter_and_lut_line(
    const uint8_t* top,
    const uint8_t* mid,
    const uint8_t* bot,
    uint8_t* out,
    uint32_t width,
    const uint8_t* noise_lut,
    const uint8_t* gating_lut
) {
    if (width < 3U) {
        return;
    }

    out[0] = gating_lut[mid[0]];
    for (uint32_t x = 1U; x < width - 1U; x++) {
        uint8_t center = mid[x];
        uint8_t threshold = noise_lut[center];
        uint16_t sum = center;
        uint16_t count = 1U;

        const uint8_t n0 = top[x - 1U];
        const uint8_t n1 = top[x];
        const uint8_t n2 = top[x + 1U];
        const uint8_t n3 = mid[x - 1U];
        const uint8_t n4 = mid[x + 1U];
        const uint8_t n5 = bot[x - 1U];
        const uint8_t n6 = bot[x];
        const uint8_t n7 = bot[x + 1U];

        if (c99_abs_diff_u8(n0, center) < threshold) { sum += n0; count++; }
        if (c99_abs_diff_u8(n1, center) < threshold) { sum += n1; count++; }
        if (c99_abs_diff_u8(n2, center) < threshold) { sum += n2; count++; }
        if (c99_abs_diff_u8(n3, center) < threshold) { sum += n3; count++; }
        if (c99_abs_diff_u8(n4, center) < threshold) { sum += n4; count++; }
        if (c99_abs_diff_u8(n5, center) < threshold) { sum += n5; count++; }
        if (c99_abs_diff_u8(n6, center) < threshold) { sum += n6; count++; }
        if (c99_abs_diff_u8(n7, center) < threshold) { sum += n7; count++; }

        uint8_t denoised = (uint8_t)(sum / count);
        out[x] = gating_lut[denoised];
    }
    out[width - 1U] = gating_lut[mid[width - 1U]];
}

/* Full C99 bare-metal streaming row pass matching Architecture Section 7.3 + P45 phosphor RGB */
static void c99_full_dma_line_p45(
    const uint8_t* top,
    const uint8_t* mid,
    const uint8_t* bot,
    uint8_t* out_rgb,
    uint32_t width
) {
    if (width < 3U) {
        return;
    }

    for (uint32_t x = 0U; x < width; x++) {
        uint8_t center = mid[x];
        uint8_t denoised = center;
        if (x > 0U && x + 1U < width) {
            uint8_t threshold = NIGHTVISION_NOISE_LUT[center];
            uint16_t sum = center;
            uint16_t count = 1U;
            uint8_t n;

            n = top[x - 1U]; if (c99_abs_diff_u8(n, center) < threshold) { sum += n; count++; }
            n = top[x];      if (c99_abs_diff_u8(n, center) < threshold) { sum += n; count++; }
            n = top[x + 1U]; if (c99_abs_diff_u8(n, center) < threshold) { sum += n; count++; }
            n = mid[x - 1U]; if (c99_abs_diff_u8(n, center) < threshold) { sum += n; count++; }
            n = mid[x + 1U]; if (c99_abs_diff_u8(n, center) < threshold) { sum += n; count++; }
            n = bot[x - 1U]; if (c99_abs_diff_u8(n, center) < threshold) { sum += n; count++; }
            n = bot[x];      if (c99_abs_diff_u8(n, center) < threshold) { sum += n; count++; }
            n = bot[x + 1U]; if (c99_abs_diff_u8(n, center) < threshold) { sum += n; count++; }

            denoised = (uint8_t)(sum / count);
        }

        uint8_t sharpened = NIGHTVISION_UNSHARP_MASK_1_25X(center, denoised);
        uint8_t luma_out = NIGHTVISION_LUT_LOW_LIGHT[sharpened];

        out_rgb[x * 3U + 0U] = NIGHTVISION_P45_WHITE_R[luma_out];
        out_rgb[x * 3U + 1U] = NIGHTVISION_P45_WHITE_G[luma_out];
        out_rgb[x * 3U + 2U] = NIGHTVISION_P45_WHITE_B[luma_out];
    }
}

void nightvision_c99_selftest_and_bench(nightvision_c99_report_t* rpt) {
    if (!rpt) {
        return;
    }

    static uint8_t s_top[640];
    static uint8_t s_mid[640];
    static uint8_t s_bot[640];
    static uint8_t s_out_c99[640];
    static uint8_t s_out_ffi[640];
    static uint8_t s_out_rgb[640 * 3];

    uint32_t passed = 0U;
    const uint32_t total = 6U;

    /* 1. Verify Flash LUT invariants:
     *    - NIGHTVISION_NOISE_LUT & NIGHTVISION_LUT_HIGH_EXPOSURE: strict monotonicity across [0..255]
     *    - NIGHTVISION_LUT_ULTRA_DARK & NIGHTVISION_LUT_LOW_LIGHT: monotone shadow/midtone boost up to
     *      autogate threshold (224 ADU), followed by Digital Auto-Gating highlight roll-off at [225..255] */
    uint32_t mono_ok = 1U;
    for (uint32_t i = 0U; i < 255U; i++) {
        if (NIGHTVISION_NOISE_LUT[i + 1U] < NIGHTVISION_NOISE_LUT[i]) mono_ok = 0U;
        if (NIGHTVISION_LUT_HIGH_EXPOSURE[i + 1U] < NIGHTVISION_LUT_HIGH_EXPOSURE[i]) mono_ok = 0U;
        if (i < 224U) {
            if (NIGHTVISION_LUT_ULTRA_DARK[i + 1U] < NIGHTVISION_LUT_ULTRA_DARK[i]) mono_ok = 0U;
            if (NIGHTVISION_LUT_LOW_LIGHT[i + 1U] < NIGHTVISION_LUT_LOW_LIGHT[i]) mono_ok = 0U;
        }
    }
    if (NIGHTVISION_LUT_ULTRA_DARK[255] >= NIGHTVISION_LUT_ULTRA_DARK[224] ||
        NIGHTVISION_LUT_LOW_LIGHT[255] >= NIGHTVISION_LUT_LOW_LIGHT[224] ||
        NIGHTVISION_CHROMA_GATE[0] != 0U || NIGHTVISION_CHROMA_GATE[128] < 250U) {
        mono_ok = 0U;
    }
    rpt->lut_monotone_ok = mono_ok;
    if (mono_ok) passed++;

    /* 2. Verify Tactical Phosphor Peak Invariants */
    uint32_t ph_ok = 1U;
    if (NIGHTVISION_P45_WHITE_R[255] != 255U || NIGHTVISION_P45_WHITE_G[255] != 255U || NIGHTVISION_P45_WHITE_B[255] != 255U) {
        ph_ok = 0U;
    }
    if (NIGHTVISION_P43_GREEN_G[255] != 255U || NIGHTVISION_P43_GREEN_R[255] != 210U) {
        ph_ok = 0U;
    }
    if (NIGHTVISION_RECON_AMBER_R[255] != 255U || NIGHTVISION_RECON_AMBER_G[128] >= NIGHTVISION_RECON_AMBER_R[128]) {
        ph_ok = 0U;
    }
    rpt->phosphor_lut_ok = ph_ok;
    if (ph_ok) passed++;

    /* 3. Verify integer sqrt & single-cycle unsharp mask macros */
    uint32_t sq_ok = (nightvision_isqrt_u32(0U) == 0U &&
                      nightvision_isqrt_u32(1U) == 1U &&
                      nightvision_isqrt_u32(144U) == 12U &&
                      nightvision_isqrt_u32(10000U) == 100U &&
                      nightvision_isqrt_u32(65535U) == 255U) ? 1U : 0U;
    rpt->isqrt_parity_ok = sq_ok;
    if (sq_ok) passed++;

    uint32_t usm_ok = (NIGHTVISION_UNSHARP_MASK_1_25X(40, 20) == 65U &&
                       NIGHTVISION_UNSHARP_MASK_2_25X(40, 20) == 85U &&
                       NIGHTVISION_UNSHARP_MASK_1_25X(250, 100) == 255U &&
                       NIGHTVISION_UNSHARP_MASK_1_25X(5, 50) == 0U) ? 1U : 0U;
    rpt->unsharp_parity_ok = usm_ok;
    if (usm_ok) passed++;

    /* 4. Populate synthetic noisy starlight rows + optical edge step for realistic noise gate coverage */
    for (uint32_t x = 0U; x < 640U; x++) {
        uint8_t base = (x >= 240U && x < 420U) ? 58U : 12U;
        s_top[x] = (uint8_t)(base + ((x * 5U + 1U) & 7U));
        s_mid[x] = (uint8_t)(base + ((x * 3U + 2U) & 7U));
        s_bot[x] = (uint8_t)(base + ((x * 7U + 3U) & 7U));
    }

    /* 5. Verify C99 <-> Rust #![no_std] FFI ABI seam & bit-exact output parity */
    const char* ver = nightvision_version();
    uint32_t ver_ok = (ver != (const char*)0 && ver[0] == 'N' && ver[1] == 'i') ? 1U : 0U;
    rpt->version_ok = ver_ok;

    c99_filter_and_lut_line(s_top, s_mid, s_bot, s_out_c99, 640U, NIGHTVISION_NOISE_LUT, NIGHTVISION_LUT_LOW_LIGHT);
    int32_t rc = nightvision_process_line_luma(s_top, s_mid, s_bot, s_out_ffi, 640U, NIGHTVISION_NOISE_LUT, NIGHTVISION_LUT_LOW_LIGHT);

    uint32_t mismatches = (rc == 0 && ver_ok) ? 0U : 1U;
    for (uint32_t x = 0U; x < 640U; x++) {
        if (s_out_c99[x] != s_out_ffi[x]) {
            mismatches++;
        }
    }
    rpt->ffi_parity_mismatches = mismatches;
    if (mismatches == 0U) passed++;

    /* 6. Benchmark pure C99 DMA line + P45 pipeline & C99->Rust FFI across QVGA (320) and VGA (640) */
    c99_full_dma_line_p45(s_top, s_mid, s_bot, s_out_rgb, 640U);

    const uint32_t iters = 32U;
    uint32_t t0 = read_xtensa_ccount();
    for (uint32_t i = 0U; i < iters; i++) {
        c99_full_dma_line_p45(s_top, s_mid, s_bot, s_out_rgb, 320U);
    }
    uint32_t t1 = read_xtensa_ccount();
    rpt->qvga_row_cycles_c99 = (t1 - t0) / iters;

    t0 = read_xtensa_ccount();
    for (uint32_t i = 0U; i < iters; i++) {
        c99_full_dma_line_p45(s_top, s_mid, s_bot, s_out_rgb, 640U);
    }
    t1 = read_xtensa_ccount();
    rpt->vga_row_cycles_c99 = (t1 - t0) / iters;

    t0 = read_xtensa_ccount();
    for (uint32_t i = 0U; i < iters; i++) {
        nightvision_process_line_luma(s_top, s_mid, s_bot, s_out_ffi, 320U, NIGHTVISION_NOISE_LUT, NIGHTVISION_LUT_LOW_LIGHT);
    }
    t1 = read_xtensa_ccount();
    rpt->qvga_row_cycles_ffi = (t1 - t0) / iters;

    t0 = read_xtensa_ccount();
    for (uint32_t i = 0U; i < iters; i++) {
        nightvision_process_line_luma(s_top, s_mid, s_bot, s_out_ffi, 640U, NIGHTVISION_NOISE_LUT, NIGHTVISION_LUT_LOW_LIGHT);
    }
    t1 = read_xtensa_ccount();
    rpt->vga_row_cycles_ffi = (t1 - t0) / iters;

    rpt->flash_tables_bytes = (uint32_t)(
        sizeof(NIGHTVISION_NOISE_LUT) +
        sizeof(NIGHTVISION_LUT_ULTRA_DARK) +
        sizeof(NIGHTVISION_LUT_LOW_LIGHT) +
        sizeof(NIGHTVISION_LUT_HIGH_EXPOSURE) +
        sizeof(NIGHTVISION_CHROMA_GATE) +
        sizeof(NIGHTVISION_P45_WHITE_R) + sizeof(NIGHTVISION_P45_WHITE_G) + sizeof(NIGHTVISION_P45_WHITE_B) +
        sizeof(NIGHTVISION_P43_GREEN_R) + sizeof(NIGHTVISION_P43_GREEN_G) + sizeof(NIGHTVISION_P43_GREEN_B) +
        sizeof(NIGHTVISION_RECON_AMBER_R) + sizeof(NIGHTVISION_RECON_AMBER_G) + sizeof(NIGHTVISION_RECON_AMBER_B)
    );

    if (rpt->qvga_row_cycles_c99 > 0U && rpt->vga_row_cycles_c99 > 0U) {
        passed++;
    }

    for (uint32_t i = 0U; i < 8U; i++) {
        rpt->sample_out[i] = s_out_ffi[238U + i];
    }
    uint8_t luma_mid = s_out_ffi[242U];
    rpt->sample_p45_rgb[0] = NIGHTVISION_P45_WHITE_R[luma_mid];
    rpt->sample_p45_rgb[1] = NIGHTVISION_P45_WHITE_G[luma_mid];
    rpt->sample_p45_rgb[2] = NIGHTVISION_P45_WHITE_B[luma_mid];
    rpt->sample_p43_rgb[0] = NIGHTVISION_P43_GREEN_R[luma_mid];
    rpt->sample_p43_rgb[1] = NIGHTVISION_P43_GREEN_G[luma_mid];
    rpt->sample_p43_rgb[2] = NIGHTVISION_P43_GREEN_B[luma_mid];

    rpt->tests_passed = passed;
    rpt->tests_total = total;
}
