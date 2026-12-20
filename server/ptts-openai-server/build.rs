// `src/mp3.rs` links the system's libmp3lame, which needs LAME 3.99 or later. Debian's
// libmp3lame-dev installs it where the linker already looks. Homebrew does not: ask pkg-config,
// and failing that (pkg-config missing from the PATH a build runs with, an editor's for one, or
// a LAME built without its `lame.pc`) look in Homebrew's prefixes.
const HOMEBREW_LIBS: [&str; 2] = ["/opt/homebrew/lib", "/usr/local/lib"];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    // So a `brew install lame` after a failed build is picked up without a `cargo clean`. Only
    // folders that exist: Cargo reruns the script on every build for a path that does not.
    for dir in HOMEBREW_LIBS.into_iter().filter(|dir| std::path::Path::new(dir).is_dir()) {
        println!("cargo:rerun-if-changed={dir}");
    }
    for dir in pkg_config_dirs().unwrap_or_else(homebrew_dirs) {
        println!("cargo:rustc-link-search=native={dir}");
    }
    if std::env::var_os("CARGO_FEATURE_SIGPROF").is_some() {
        sigprof_bridge();
    }
}

/// Compiles the profiler for the `sigprof` feature. Its C sources live in `tools/sigprof/`,
/// which is not part of the repository.
fn sigprof_bridge() {
    let dir = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../tools/sigprof");
    let bridge = dir.join("sigprof_bridge.c");
    println!("cargo:rerun-if-changed={}", bridge.display());
    println!("cargo:rerun-if-changed={}", dir.join("sigprof_sampler.c").display());
    assert!(bridge.is_file(), "the sigprof feature needs the local file {}", bridge.display());

    let target = std::env::var("TARGET").unwrap();
    let host = std::env::var("HOST").unwrap_or_default();
    let zig_target = match target.as_str() {
        t if t == host => None,
        "armv7-unknown-linux-musleabihf" => Some("arm-linux-musleabihf"),
        other => panic!("sigprof: no zig target for {other}"),
    };

    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let obj = out_dir.join("sigprof_bridge.o");
    let mut cc = std::process::Command::new("zig");
    cc.args(["cc", "-O2", "-Wall", "-Wextra", "-Dmain=sigprof_sampler_standalone_main"]);
    if let Some(t) = zig_target {
        cc.args(["-target", t]);
    }
    let status = cc.arg("-c").arg(&bridge).arg("-o").arg(&obj).status().expect("cannot run zig");
    assert!(status.success(), "zig cc failed");
    let lib = out_dir.join("libsigprof_bridge.a");
    let status = std::process::Command::new("ar").arg("rcs").arg(&lib).arg(&obj).status();
    assert!(status.expect("cannot run ar").success(), "ar failed");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=sigprof_bridge");
}

fn pkg_config_dirs() -> Option<Vec<String>> {
    let out =
        std::process::Command::new("pkg-config").args(["--libs-only-L", "lame"]).output().ok()?;
    let flags = String::from_utf8(out.stdout).ok().filter(|_| out.status.success())?;
    Some(flags.split_whitespace().filter_map(|f| f.strip_prefix("-L")).map(String::from).collect())
}

fn homebrew_dirs() -> Vec<String> {
    HOMEBREW_LIBS
        .into_iter()
        .filter(|dir| std::path::Path::new(dir).join("libmp3lame.dylib").exists())
        .map(String::from)
        .collect()
}
