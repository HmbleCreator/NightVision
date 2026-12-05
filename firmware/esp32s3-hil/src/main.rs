#![no_std]
#![no_main]
#![allow(static_mut_refs)]

use core::fmt::Write as FmtWrite;
use core::mem::size_of;

use esp_backtrace as _;
use esp_hal::{
    clock::CpuClock,
    main,
    time::{Duration, Instant},
    uart::{Config as UartConfig, Uart},
    xtensa_lx::timer::get_cycle_count,
    Blocking,
};
use nightvision_mcu::{
    abs_diff_u8, ema_blend_motion_u8, ema_blend_static_u8,
    filter_line_deterministic, integer_unsharp_mask, isqrt_u32,
    probe_aec_from_rgb_bytes, AutoGatingLut, DeterministicNoiseLut, DisplayMode,
    DmaPingPongBuffer, LineBuffer3, McuEngineConfig, McuStreamingRowProcessor, PhosphorLut,
};

esp_bootloader_esp_idf::esp_app_desc!();

const CPU_HZ: u32 = 240_000_000;
const MAX_STREAM_WIDTH: usize = 768;
const MAX_INMEM_W: usize = 160;
const MAX_INMEM_H: usize = 120;
const MAX_INMEM_PIXELS: usize = MAX_INMEM_W * MAX_INMEM_H;
const MAX_INMEM_BYTES: usize = MAX_INMEM_PIXELS * 3;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct NightVisionC99Report {
    tests_passed: u32,
    tests_total: u32,
    qvga_row_cycles_c99: u32,
    vga_row_cycles_c99: u32,
    qvga_row_cycles_ffi: u32,
    vga_row_cycles_ffi: u32,
    ffi_parity_mismatches: u32,
    version_ok: u32,
    isqrt_parity_ok: u32,
    unsharp_parity_ok: u32,
    lut_monotone_ok: u32,
    phosphor_lut_ok: u32,
    flash_tables_bytes: u32,
    sample_out: [u8; 8],
    sample_p45_rgb: [u8; 3],
    sample_p43_rgb: [u8; 3],
}

extern "C" {
    fn nightvision_c99_selftest_and_bench(rpt: *mut NightVisionC99Report);
}

// Static `.bss` zero-initialized working memory (0 stack bloat, 0 heap allocation)
static mut INMEM_IN_BUF: [u8; MAX_INMEM_BYTES] = [0u8; MAX_INMEM_BYTES];
static mut INMEM_OUT_BUF: [u8; MAX_INMEM_BYTES] = [0u8; MAX_INMEM_BYTES];
static mut INMEM_TEMP_LUMA: [u8; MAX_INMEM_PIXELS] = [0u8; MAX_INMEM_PIXELS];
static mut RX_ROW_BUF: [u8; MAX_STREAM_WIDTH * 3] = [0u8; MAX_STREAM_WIDTH * 3];
static mut TX_ROW_BUF: [u8; MAX_STREAM_WIDTH * 3] = [0u8; MAX_STREAM_WIDTH * 3];

struct UartWriter<'a, 'd>(&'a mut Uart<'d, Blocking>);

impl<'a, 'd> FmtWrite for UartWriter<'a, 'd> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        uart_write_all(self.0, s.as_bytes());
        Ok(())
    }
}

fn uart_write_all(uart: &mut Uart<'_, Blocking>, mut data: &[u8]) {
    while !data.is_empty() {
        match uart.write(data) {
            Ok(n) if n > 0 => data = &data[n..],
            Ok(_) => {}
            Err(_) => break,
        }
    }
}

fn uart_read_exact(uart: &mut Uart<'_, Blocking>, buf: &mut [u8]) {
    let mut offset = 0usize;
    while offset < buf.len() {
        match uart.read(&mut buf[offset..]) {
            Ok(n) if n > 0 => offset += n,
            _ => {}
        }
    }
}

fn fnv1a_32(data: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn parse_mode(m: u8) -> DisplayMode {
    match m {
        0 => DisplayMode::FullColor,
        1 => DisplayMode::TacticalWhitePhosphor,
        2 => DisplayMode::TacticalGreenPhosphor,
        3 => DisplayMode::HighContrastRecon,
        4 => DisplayMode::ThermalFusion,
        _ => DisplayMode::TacticalWhitePhosphor,
    }
}

fn cycles_to_fps_x10(row_cycles: u32, height: u32) -> (u32, u32) {
    let frame_cycles = (row_cycles as u64) * (height as u64);
    let us_frame = ((frame_cycles * 1_000_000) / (CPU_HZ as u64)).max(1) as u32;
    let fps_x10 = (10_000_000u64 / (us_frame as u64)) as u32;
    (us_frame, fps_x10)
}

fn run_rust_standalone_suite(uart: &mut Uart<'_, Blocking>, proc: &mut McuStreamingRowProcessor<MAX_STREAM_WIDTH>) {
    let mut w = UartWriter(uart);
    let _ = writeln!(w, "\r\n================================================================================");
    let _ = writeln!(w, "  NIGHTVISION MCU BARE-METAL BENCHMARK -- ESP32-S3 (Xtensa LX7 @ 240 MHz)");
    let _ = writeln!(w, "================================================================================");
    let _ = writeln!(w, "[TEST 1] Rust #![no_std] Zero-Heap Engine Verification");

    // 1. Static SRAM Footprint Audit
    let lb_qvga = size_of::<LineBuffer3<320>>();
    let lb_vga = size_of::<LineBuffer3<640>>();
    let dma_vga = size_of::<DmaPingPongBuffer<640>>();
    let proc_vga = size_of::<McuStreamingRowProcessor<640>>();
    let proc_768 = size_of::<McuStreamingRowProcessor<MAX_STREAM_WIDTH>>();
    let _ = writeln!(
        w,
        "  SRAM Structs : LineBuffer3<320>={} B | LineBuffer3<640>={} B | DmaPingPong<640>={} B | RowProc<640>={} B | RowProc<768>={} B",
        lb_qvga, lb_vga, dma_vga, proc_vga, proc_768
    );

    // 2. Fixed-point & DMA Self-Tests on Silicon
    let mut rust_passed = 0u32;
    let rust_total = 5u32;

    if isqrt_u32(0) == 0 && isqrt_u32(144) == 12 && isqrt_u32(10000) == 100 && abs_diff_u8(150, 50) == 100
        && ema_blend_static_u8(100, 20) == 30
        && ema_blend_motion_u8(100, 20) == 80
    {
        rust_passed += 1;
    }

    let mut dma = DmaPingPongBuffer::<64>::new();
    dma.dma_rx_buffer_mut().fill(42);
    dma.swap_banks();
    let ok_a = dma.processing_buffer()[0] == 42;
    dma.dma_rx_buffer_mut().fill(99);
    dma.swap_banks();
    let ok_b = dma.processing_buffer()[0] == 99;
    if ok_a && ok_b {
        rust_passed += 1;
    }

    let lut_dark = AutoGatingLut::new_bidirectional(2.8, 0.60, 0.88, 5.0, 30.0, 0.0);
    let lut_norm = AutoGatingLut::new_bidirectional(1.5, 0.80, 0.88, 80.0, 160.0, 0.0);
    let lut_high = AutoGatingLut::new_bidirectional(1.0, 1.00, 0.88, 220.0, 250.0, 0.25);
    if lut_dark.lookup(10) > lut_norm.lookup(10) && lut_high.lookup(255) == 255 && lut_high.lookup(200) < 255 {
        rust_passed += 1;
    }

    // Phosphor highlight convergence invariants
    let p45 = PhosphorLut::p45_white();
    let p43 = PhosphorLut::p43_green();
    if p45.map_rgb(255) == [255, 255, 255] && p43.map_rgb(255) == [210, 255, 220] {
        rust_passed += 1;
    }

    // 3x3 deterministic line filter + integer unsharp sanity
    let top_l = [10u8; 64];
    let mid_l = [12u8; 64];
    let bot_l = [11u8; 64];
    let mut out_l = [0u8; 64];
    let noise_lut = DeterministicNoiseLut::new(0.85, 2.1, 2.5);
    filter_line_deterministic(&top_l, &mid_l, &bot_l, &mut out_l, &noise_lut);
    let usm = integer_unsharp_mask(40, 20, 1);
    if out_l[32] == 11 && usm == 65 {
        rust_passed += 1;
    }

    let _ = writeln!(w, "  Unit Checks  : {}/{} PASSED", rust_passed, rust_total);

    // 3. Hardware Cycle-Counter (CCOUNT) Benchmarks across Resolutions & Modes
    let rx_slice = unsafe { &mut RX_ROW_BUF };
    let tx_slice = unsafe { &mut TX_ROW_BUF };
    for x in 0..640 {
        let base = if x >= 200 && x < 420 { 16u8 } else { 6u8 };
        let b = x * 3;
        rx_slice[b] = base.wrapping_add(((x * 3) & 3) as u8);
        rx_slice[b + 1] = base.wrapping_add(((x * 5) & 3) as u8);
        rx_slice[b + 2] = base.wrapping_add(((x * 7) & 3) as u8);
    }

    let configs: [(usize, usize, &str); 4] = [
        (160, 120, "160x120 (QQVGA)"),
        (320, 240, "320x240 (QVGA) "),
        (600, 400, "600x400 (LOL)  "),
        (640, 480, "640x480 (VGA)  "),
    ];

    let modes: [(DisplayMode, &str); 3] = [
        (DisplayMode::FullColor, "FullColor"),
        (DisplayMode::TacticalWhitePhosphor, "P45_White"),
        (DisplayMode::TacticalGreenPhosphor, "P43_Green"),
    ];

    for &(mode, mode_name) in &modes {
        proc.reset();
        proc.set_display_mode(mode);
        proc.configure_scene(11.0, 2.0, 24.0, 0.0, 0);

        for &(width, height, label) in &configs {
            proc.begin_frame(width);
            // Warm up circular ring buffer with 4 rows
            for _ in 0..4 {
                proc.push_rgb_row(&rx_slice[..width * 3], None, &mut tx_slice[..width * 3]);
            }

            let iters: u32 = 16;
            let c0 = get_cycle_count();
            for _ in 0..iters {
                proc.push_rgb_row(&rx_slice[..width * 3], None, &mut tx_slice[..width * 3]);
            }
            let c1 = get_cycle_count();
            let row_cycles = c1.wrapping_sub(c0) / iters;
            let cyc_per_px_x10 = (row_cycles * 10) / (width as u32);
            let (us_frame, fps_x10) = cycles_to_fps_x10(row_cycles, height as u32);

            let _ = writeln!(
                w,
                "  [Rust Bench] {} | {:9} | {:6} cyc/row ({}.{} cyc/px) | {:5} us/frame ({}.{} FPS)",
                label,
                mode_name,
                row_cycles,
                cyc_per_px_x10 / 10,
                cyc_per_px_x10 % 10,
                us_frame,
                fps_x10 / 10,
                fps_x10 % 10
            );
        }
    }
    let _ = w.0.flush();
}

fn run_c99_suite(uart: &mut Uart<'_, Blocking>) {
    let mut rpt = NightVisionC99Report::default();
    unsafe {
        nightvision_c99_selftest_and_bench(&mut rpt);
    }

    let (c99_qvga_us, c99_qvga_fps10) = cycles_to_fps_x10(rpt.qvga_row_cycles_c99, 240);
    let (c99_vga_us, c99_vga_fps10) = cycles_to_fps_x10(rpt.vga_row_cycles_c99, 480);
    let (ffi_qvga_us, ffi_qvga_fps10) = cycles_to_fps_x10(rpt.qvga_row_cycles_ffi, 240);
    let (ffi_vga_us, ffi_vga_fps10) = cycles_to_fps_x10(rpt.vga_row_cycles_ffi, 480);

    let mut w = UartWriter(uart);
    let _ = writeln!(w, "--------------------------------------------------------------------------------");
    let _ = writeln!(w, "[TEST 3] Pure C99 (-std=c99 -O3) & C99<->Rust FFI Verification");
    let _ = writeln!(
        w,
        "  C99 Checks   : {}/{} PASSED | Flash LUTs={} B | FFI Version={} | isqrt={} | USM={} | LUT Mono={} | Phosphor={} | FFI Mismatches={}",
        rpt.tests_passed,
        rpt.tests_total,
        rpt.flash_tables_bytes,
        rpt.version_ok,
        rpt.isqrt_parity_ok,
        rpt.unsharp_parity_ok,
        rpt.lut_monotone_ok,
        rpt.phosphor_lut_ok,
        rpt.ffi_parity_mismatches
    );
    let _ = writeln!(
        w,
        "  C99 DMA+P45  : 320x240={} cyc/row ({} us, {}.{} FPS) | 640x480={} cyc/row ({} us, {}.{} FPS)",
        rpt.qvga_row_cycles_c99,
        c99_qvga_us,
        c99_qvga_fps10 / 10,
        c99_qvga_fps10 % 10,
        rpt.vga_row_cycles_c99,
        c99_vga_us,
        c99_vga_fps10 / 10,
        c99_vga_fps10 % 10
    );
    let _ = writeln!(
        w,
        "  C99->Rust FFI: 320x240={} cyc/row ({} us, {}.{} FPS) | 640x480={} cyc/row ({} us, {}.{} FPS)",
        rpt.qvga_row_cycles_ffi,
        ffi_qvga_us,
        ffi_qvga_fps10 / 10,
        ffi_qvga_fps10 % 10,
        rpt.vga_row_cycles_ffi,
        ffi_vga_us,
        ffi_vga_fps10 / 10,
        ffi_vga_fps10 % 10
    );
    let _ = writeln!(
        w,
        "  Sample Pixels: out[238..246]={:?} | P45 RGB={:?} | P43 RGB={:?}",
        rpt.sample_out, rpt.sample_p45_rgb, rpt.sample_p43_rgb
    );
    let _ = writeln!(w, "================================================================================");
    let _ = writeln!(w, "READY_HIL");
    let _ = w.0.flush();
}

#[main]
fn main() -> ! {
    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let peripherals = esp_hal::init(config);

    let mut uart = Uart::new(peripherals.UART0, UartConfig::default().with_baudrate(115_200))
        .unwrap()
        .with_tx(peripherals.GPIO43)
        .with_rx(peripherals.GPIO44);

    let mut row_proc: McuStreamingRowProcessor<MAX_STREAM_WIDTH> =
        McuStreamingRowProcessor::new(McuEngineConfig::default(), MAX_STREAM_WIDTH);

    run_rust_standalone_suite(&mut uart, &mut row_proc);
    run_c99_suite(&mut uart);

    // Interactive Binary + ASCII HIL Server Loop (Test 2)
    let mut active_stream_w: usize = 0;

    loop {
        let mut sync = [0u8; 1];
        uart_read_exact(&mut uart, &mut sync);
        if sync[0] != 0xA5 {
            continue;
        }
        uart_read_exact(&mut uart, &mut sync);
        if sync[0] != 0x5A {
            continue;
        }
        let mut cmd_buf = [0u8; 1];
        uart_read_exact(&mut uart, &mut cmd_buf);
        let cmd = cmd_buf[0];

        match cmd {
            // CMD_PING: Echo device identification banner
            0x01 => {
                let id = b"NV_ESP32S3_240M";
                let hdr = [0xAA, 0x01, id.len() as u8];
                uart_write_all(&mut uart, &hdr);
                uart_write_all(&mut uart, id);
                let _ = uart.flush();
            }

            // CMD_SET_BAUD: Switch UART0 baudrate on the fly
            0x02 => {
                let mut baud_bytes = [0u8; 4];
                uart_read_exact(&mut uart, &mut baud_bytes);
                let new_baud = u32::from_le_bytes(baud_bytes);
                uart_write_all(&mut uart, &[0xAA, 0x02]);
                let _ = uart.flush();
                let wait = Instant::now();
                while wait.elapsed() < Duration::from_millis(10) {}
                let _ = uart.apply_config(&UartConfig::default().with_baudrate(new_baud));
            }

            // CMD_RUN_SELF_TESTS: Re-run Test 1 + Test 3 ASCII benchmark suites
            0x03 => {
                run_rust_standalone_suite(&mut uart, &mut row_proc);
                run_c99_suite(&mut uart);
            }

            // CMD_INMEM_FRAME: End-to-end on-chip frame test (AEC + LUT + rows, up to 160x120)
            0x04 => {
                let mut hdr = [0u8; 14];
                uart_read_exact(&mut uart, &mut hdr);
                let w = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let h = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                let mode = parse_mode(hdr[4]);
                let enable_unsharp = hdr[5] != 0;
                let use_temporal = hdr[6] != 0;
                let frame_count = u16::from_le_bytes([hdr[8], hdr[9]]) as usize;
                let expected_hash = u32::from_le_bytes([hdr[10], hdr[11], hdr[12], hdr[13]]);

                let byte_len = w.saturating_mul(h).saturating_mul(3);
                if w == 0 || h == 0 || byte_len > MAX_INMEM_BYTES {
                    uart_write_all(&mut uart, &[0xEE, 0x04, 0, 0, 0, 0]);
                    let _ = uart.flush();
                    continue;
                }

                let in_buf = unsafe { &mut INMEM_IN_BUF[..byte_len] };
                let out_buf = unsafe { &mut INMEM_OUT_BUF[..byte_len] };
                let temp_buf = unsafe { &mut INMEM_TEMP_LUMA[..w * h] };

                uart_read_exact(&mut uart, in_buf);
                let actual_hash = fnv1a_32(in_buf);
                if actual_hash != expected_hash {
                    uart_write_all(&mut uart, &[0xEE, 0x04]);
                    uart_write_all(&mut uart, &actual_hash.to_le_bytes());
                    let _ = uart.flush();
                    continue;
                }

                row_proc.config.enable_unsharp_boost = enable_unsharp;
                row_proc.set_display_mode(mode);

                let t_start = Instant::now();
                let c0 = get_cycle_count();
                let (mean, p2, p95, sat) = probe_aec_from_rgb_bytes(in_buf, w, h);
                let c1 = get_cycle_count();

                row_proc.configure_scene(mean, p2, p95, sat, frame_count);
                let c2 = get_cycle_count();

                row_proc.begin_frame(w);
                let stride = w * 3;
                for y in 0..h {
                    let in_row = &in_buf[y * stride..(y + 1) * stride];
                    let temp_slice = if use_temporal {
                        if frame_count == 0 {
                            for x in 0..w {
                                let b = x * 3;
                                temp_buf[y * w + x] = (((in_row[b] as u32) * 77
                                    + (in_row[b + 1] as u32) * 150
                                    + (in_row[b + 2] as u32) * 29)
                                    >> 8) as u8;
                            }
                            None
                        } else {
                            Some(&mut temp_buf[y * w..(y + 1) * w])
                        }
                    } else {
                        None
                    };

                    if y >= 1 {
                        let out_row = &mut out_buf[(y - 1) * stride..y * stride];
                        row_proc.push_rgb_row(in_row, temp_slice, out_row);
                    } else {
                        row_proc.push_rgb_row(in_row, temp_slice, &mut out_buf[..stride]);
                    }
                }
                row_proc.finish_last_row(&mut out_buf[(h - 1) * stride..h * stride]);
                let c3 = get_cycle_count();
                let total_us = t_start.elapsed().as_micros() as u32;

                let aec_cycles = c1.wrapping_sub(c0);
                let lut_cycles = c2.wrapping_sub(c1);
                let proc_cycles = c3.wrapping_sub(c2);
                let out_hash = fnv1a_32(out_buf);

                uart_write_all(&mut uart, &[0xAA, 0x04]);
                uart_write_all(&mut uart, &aec_cycles.to_le_bytes());
                uart_write_all(&mut uart, &lut_cycles.to_le_bytes());
                uart_write_all(&mut uart, &proc_cycles.to_le_bytes());
                uart_write_all(&mut uart, &total_us.to_le_bytes());
                uart_write_all(&mut uart, &mean.to_le_bytes());
                uart_write_all(&mut uart, &p2.to_le_bytes());
                uart_write_all(&mut uart, &p95.to_le_bytes());
                uart_write_all(&mut uart, &sat.to_le_bytes());
                uart_write_all(&mut uart, &out_hash.to_le_bytes());
                uart_write_all(&mut uart, out_buf);
                let _ = uart.flush();
            }

            // CMD_STREAM_BEGIN: Zero-framebuffer row streaming up to width 768
            0x05 => {
                let mut hdr = [0u8; 21];
                uart_read_exact(&mut uart, &mut hdr);
                let w = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let mode = parse_mode(hdr[2]);
                let enable_unsharp = hdr[3] != 0;
                let mean = f32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
                let p2 = f32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
                let p95 = f32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
                let sat = f32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
                let frame_count = hdr[20] as usize;

                if w == 0 || w > MAX_STREAM_WIDTH {
                    uart_write_all(&mut uart, &[0xEE, 0x05]);
                    let _ = uart.flush();
                    continue;
                }

                active_stream_w = w;
                row_proc.config.enable_unsharp_boost = enable_unsharp;
                row_proc.set_display_mode(mode);

                let c0 = get_cycle_count();
                row_proc.configure_scene(mean, p2, p95, sat, frame_count);
                row_proc.begin_frame(w);
                let c1 = get_cycle_count();
                let lut_cycles = c1.wrapping_sub(c0);

                uart_write_all(&mut uart, &[0xAA, 0x05]);
                uart_write_all(&mut uart, &lut_cycles.to_le_bytes());
                let _ = uart.flush();
            }

            // CMD_STREAM_ROW: Receive 1 RGB8 row, run ISP, emit delayed row (y-1)
            0x06 => {
                let row_bytes = active_stream_w * 3;
                if active_stream_w == 0 || row_bytes > MAX_STREAM_WIDTH * 3 {
                    uart_write_all(&mut uart, &[0xEE, 0x06]);
                    let _ = uart.flush();
                    continue;
                }

                let rx_row = unsafe { &mut RX_ROW_BUF[..row_bytes] };
                let tx_row = unsafe { &mut TX_ROW_BUF[..row_bytes] };
                uart_read_exact(&mut uart, rx_row);

                let c0 = get_cycle_count();
                let emitted = row_proc.push_rgb_row(rx_row, None, tx_row);
                let c1 = get_cycle_count();
                let row_cycles = c1.wrapping_sub(c0);

                uart_write_all(&mut uart, &[0xAA, 0x06, if emitted { 1 } else { 0 }]);
                uart_write_all(&mut uart, &row_cycles.to_le_bytes());
                if emitted {
                    uart_write_all(&mut uart, tx_row);
                }
                let _ = uart.flush();
            }

            // CMD_STREAM_FINISH: Flush final row (H-1)
            0x07 => {
                let row_bytes = active_stream_w * 3;
                let tx_row = unsafe { &mut TX_ROW_BUF[..row_bytes] };

                let c0 = get_cycle_count();
                let emitted = row_proc.finish_last_row(tx_row);
                let c1 = get_cycle_count();
                let row_cycles = c1.wrapping_sub(c0);

                uart_write_all(&mut uart, &[0xAA, 0x07, if emitted { 1 } else { 0 }]);
                uart_write_all(&mut uart, &row_cycles.to_le_bytes());
                if emitted {
                    uart_write_all(&mut uart, tx_row);
                }
                let _ = uart.flush();
            }

            _ => {
                uart_write_all(&mut uart, &[0xEE, cmd]);
                let _ = uart.flush();
            }
        }
    }
}
