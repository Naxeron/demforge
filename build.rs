use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders/");

    if env::var_os("CARGO_FEATURE_VIEWER").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let shaders = [
        "shaders/world.vert",
        "shaders/world.frag",
        "shaders/sky.vert",
        "shaders/sky_bg.vert",
        "shaders/sky.frag",
        "shaders/model.vert",
        "shaders/model.frag",
        "shaders/fx.vert",
        "shaders/fx.frag",
        "shaders/entity.vert",
        "shaders/entity.frag",
        "shaders/hud.vert",
        "shaders/hud.frag",
        "shaders/post.vert",
        "shaders/bloom.frag",
        "shaders/composite.frag",
        "shaders/egui.vert",
        "shaders/egui.frag",
    ];

    for src in shaders {
        println!("cargo:rerun-if-changed={src}");
        let file_name = PathBuf::from(src)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        let spv_out = out_dir.join(format!("{file_name}.spv"));
        let status = Command::new("glslangValidator")
            .args([
                "-V",
                "--target-env",
                "vulkan1.3",
                src,
                "-o",
                spv_out.to_str().unwrap(),
            ])
            .status()
            .expect("failed to execute glslangValidator (is glslang installed?)");
        assert!(status.success(), "glslangValidator failed on {src}");
    }
}
