fn main() {
    const SYSTEM_ZSTD_OVERRIDE: &str = "ZSTD_SYS_USE_PKG_CONFIG";
    const BUNDLED_ZSTD_ROOT: &str = "DEP_ZSTD_ROOT";

    println!("cargo:rerun-if-env-changed={SYSTEM_ZSTD_OVERRIDE}");
    if std::env::var_os(SYSTEM_ZSTD_OVERRIDE).is_some() {
        panic!(
            "{SYSTEM_ZSTD_OVERRIDE} is unsupported: V0 artifact builds must use the exactly pinned bundled zstd implementation"
        );
    }

    // The exactly pinned zstd-sys build script emits `root` only after it has
    // compiled its bundled C sources; its pkg-config branch emits no root.
    // The direct zstd-sys dependency makes that `links` metadata available to
    // this package build script even though Rust code calls only `zstd`.
    let _bundled_root = std::env::var_os(BUNDLED_ZSTD_ROOT).unwrap_or_else(|| {
        panic!(
            "{BUNDLED_ZSTD_ROOT} is missing: V0 artifact builds do not support a system zstd library"
        )
    });
    // Do not inspect a platform-specific archive filename here: the emitted
    // library name/layout differs on Windows, while `root` already proves that
    // this exact zstd-sys release took its bundled-source branch.
}
