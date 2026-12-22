use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders/");
    println!("cargo:rustc-check-cfg=cfg(has_system_lzma)");

    if env::var_os("CARGO_FEATURE_VIEWER").is_none() {
        return;
    }

    // Prefer native system liblzma (xz-utils) when available (~6x faster per core than pure-Rust lzma-rs).
    let has_liblzma = Command::new("pkg-config")
        .args(["--exists", "liblzma"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
        || std::path::Path::new("/usr/lib64/liblzma.so").exists()
        || std::path::Path::new("/usr/lib/liblzma.so").exists()
        || std::path::Path::new("/usr/lib/x86_64-linux-gnu/liblzma.so").exists();
    if has_liblzma {
        println!("cargo:rustc-cfg=has_system_lzma");
        println!("cargo:rustc-link-lib=lzma");
    }

    let has_spirv_opt = Command::new("spirv-opt")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let compile = |src: &str, out_name: &str, define: Option<&str>| {
        let spv_out = out_dir.join(out_name);
        let spv_str = spv_out.to_str().unwrap();
        let mut cmd = Command::new("glslangValidator");
        cmd.args(["-V", "--target-env", "vulkan1.3"]);
        if let Some(def) = define {
            cmd.arg(def);
        }
        let status = cmd
            .args([src, "-o", spv_str])
            .status()
            .expect("failed to execute glslangValidator (is glslang installed?)");
        assert!(
            status.success(),
            "glslangValidator failed on {src} ({define:?})"
        );
        if has_spirv_opt {
            let opt_status = Command::new("spirv-opt")
                .args(["-O", spv_str, "-o", spv_str])
                .status()
                .expect("failed to execute spirv-opt");
            assert!(opt_status.success(), "spirv-opt -O failed on {out_name}");
        }
    };

    let shaders = [
        "shaders/world.vert",
        "shaders/world_static.vert",
        "shaders/world.frag",
        "shaders/sky_bg.vert",
        "shaders/sky.frag",
        "shaders/model.vert",
        "shaders/model.frag",
        "shaders/shadow.vert",
        "shaders/fx.vert",
        "shaders/fx.frag",
        "shaders/entity.vert",
        "shaders/entity.frag",
        "shaders/hud.vert",
        "shaders/hud.frag",
        "shaders/post.vert",
        "shaders/bloom_extract.comp",
        "shaders/exposure.comp",
        "shaders/composite.frag",
        "shaders/egui.vert",
        "shaders/egui.frag",
        "shaders/vgui.vert",
        "shaders/vgui.frag",
        "shaders/glow_mask.vert",
        "shaders/glow_mask.frag",
        "shaders/glow_tile.vert",
        "shaders/glow_composite.frag",
    ];

    for src in shaders {
        println!("cargo:rerun-if-changed={src}");
        let file_name = PathBuf::from(src)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        compile(src, &format!("{file_name}.spv"), None);
    }

    // Specialized dead-branch-free & Early-Z fragment variants for world & models!
    for (src, out_name, def) in [
        ("shaders/world.frag", "world_opaque.frag.spv", "-DOPAQUE_ONLY"),
        ("shaders/world.frag", "world_nocull.frag.spv", "-DWORLD_NOCULL"),
        ("shaders/model.frag", "model_opaque.frag.spv", "-DOPAQUE_ONLY"),
        ("shaders/model.frag", "model_nocull.frag.spv", "-DMODEL_NOCULL"),
        ("shaders/model.frag", "model_cloak.frag.spv", "-DMODEL_CLOAK"),
        ("shaders/bloom_blur.comp", "bloom_blur_h.comp.spv", "-DBLUR_H"),
        ("shaders/bloom_blur.comp", "bloom_blur_v.comp.spv", "-DBLUR_V"),
    ] {
        compile(src, out_name, Some(def));
    }
}
