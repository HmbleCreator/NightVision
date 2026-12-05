use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let c_src = manifest_dir.join("csrc").join("nightvision_c99_hil.c");
    let include_dir = manifest_dir.join("..").join("..").join("include");

    println!("cargo:rerun-if-changed={}", c_src.display());
    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("nightvision.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("nightvision_tables.h").display()
    );

    // Resolve xtensa-esp32s3-elf-gcc & ar either from PATH or standard rustup esp toolchain location
    let (gcc_bin, ar_bin) = resolve_xtensa_gcc_tools();

    let obj_path = out_dir.join("nightvision_c99_hil.o");
    let lib_path = out_dir.join("libnightvision_c99_hil.a");

    let gcc_status = Command::new(&gcc_bin)
        .args([
            "-std=c99",
            "-O3",
            "-ffreestanding",
            "-fno-builtin",
            "-ffunction-sections",
            "-fdata-sections",
            "-mlongcalls",
            "-mtext-section-literals",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
        ])
        .arg(&include_dir)
        .arg("-c")
        .arg(&c_src)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .expect("Failed to invoke xtensa-esp32s3-elf-gcc");

    assert!(
        gcc_status.success(),
        "xtensa-esp32s3-elf-gcc failed to compile {}",
        c_src.display()
    );

    let ar_status = Command::new(&ar_bin)
        .args(["crs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("Failed to invoke xtensa-esp32s3-elf-ar");

    assert!(ar_status.success(), "xtensa-esp32s3-elf-ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=nightvision_c99_hil");
}

fn resolve_xtensa_gcc_tools() -> (String, String) {
    if let Ok(home) = env::var("USERPROFILE") {
        let bin_dir = PathBuf::from(home)
            .join(".rustup")
            .join("toolchains")
            .join("esp")
            .join("xtensa-esp-elf")
            .join("bin");
        let gcc = bin_dir.join("xtensa-esp32s3-elf-gcc.exe");
        let ar = bin_dir.join("xtensa-esp32s3-elf-ar.exe");
        if gcc.exists() && ar.exists() {
            return (
                gcc.to_string_lossy().into_owned(),
                ar.to_string_lossy().into_owned(),
            );
        }
    }
    (
        "xtensa-esp32s3-elf-gcc".to_string(),
        "xtensa-esp32s3-elf-ar".to_string(),
    )
}
