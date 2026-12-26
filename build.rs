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
    let compile = |src: &str, out_name: &str, defines: &[&str]| {
        let spv_out = out_dir.join(out_name);
        let spv_str = spv_out.to_str().unwrap();
        let mut cmd = Command::new("glslangValidator");
        cmd.args(["-V", "--target-env", "vulkan1.3"]);
        for &def in defines {
            cmd.arg(def);
        }
        let status = cmd
            .args([src, "-o", spv_str])
            .status()
            .expect("failed to execute glslangValidator (is glslang installed?)");
        assert!(
            status.success(),
            "glslangValidator failed on {src} ({defines:?})"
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
        "shaders/composite_custom.frag",
        "shaders/gtao.comp",
        "shaders/rt_skin.comp",
        "shaders/rt_ao_gi.comp",
        "shaders/rt_pathtrace.comp",
        "shaders/pt_blit.frag",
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
        compile(src, &format!("{file_name}.spv"), &[]);
    }

    // Specialized dead-branch-free, Early-Z, & STYLE_CUSTOM variants (Vanilla SPIR-V stays 100% untouched!)
    let variants: &[(&str, &str, &[&str])] = &[
        ("shaders/world.frag", "world_opaque.frag.spv", &["-DOPAQUE_ONLY"]),
        ("shaders/world.frag", "world_brush_fast.frag.spv", &["-DOPAQUE_ONLY", "-DWORLD_BRUSH_FAST"]),
        ("shaders/world.frag", "world_nocull.frag.spv", &["-DWORLD_NOCULL"]),
        ("shaders/model.frag", "model_opaque.frag.spv", &["-DOPAQUE_ONLY"]),
        ("shaders/model.frag", "model_fast_opaque.frag.spv", &["-DOPAQUE_ONLY", "-DMODEL_FAST"]),
        ("shaders/model.frag", "model_vm_fast.frag.spv", &["-DOPAQUE_ONLY", "-DMODEL_FAST", "-DNO_PLAYER_SHADOWS"]),
        ("shaders/model.frag", "model_portrait_fast.frag.spv", &["-DOPAQUE_ONLY", "-DMODEL_FAST", "-DNO_PLAYER_SHADOWS", "-DMODEL_PORTRAIT"]),
        ("shaders/model.frag", "model_nocull.frag.spv", &["-DMODEL_NOCULL"]),
        ("shaders/model.frag", "model_cloak.frag.spv", &["-DMODEL_CLOAK"]),
        ("shaders/bloom_blur.comp", "bloom_blur_h.comp.spv", &["-DBLUR_H"]),
        ("shaders/bloom_blur.comp", "bloom_blur_v.comp.spv", &["-DBLUR_V"]),
        // Custom / Upgraded style variants
        ("shaders/world.frag", "world_custom_opaque.frag.spv", &["-DOPAQUE_ONLY", "-DSTYLE_CUSTOM"]),
        ("shaders/world.frag", "world_custom_brush_fast.frag.spv", &["-DOPAQUE_ONLY", "-DWORLD_BRUSH_FAST", "-DSTYLE_CUSTOM"]),
        ("shaders/world.frag", "world_custom_nocull.frag.spv", &["-DWORLD_NOCULL", "-DSTYLE_CUSTOM"]),
        ("shaders/world.frag", "world_custom.frag.spv", &["-DSTYLE_CUSTOM"]),
        ("shaders/model.frag", "model_custom_opaque.frag.spv", &["-DOPAQUE_ONLY", "-DSTYLE_CUSTOM"]),
        ("shaders/model.frag", "model_custom_fast_opaque.frag.spv", &["-DOPAQUE_ONLY", "-DMODEL_FAST", "-DSTYLE_CUSTOM"]),
        ("shaders/model.frag", "model_custom_vm_fast.frag.spv", &["-DOPAQUE_ONLY", "-DMODEL_FAST", "-DNO_PLAYER_SHADOWS", "-DSTYLE_CUSTOM"]),
        ("shaders/model.frag", "model_custom_nocull.frag.spv", &["-DMODEL_NOCULL", "-DSTYLE_CUSTOM"]),
        ("shaders/model.frag", "model_custom_cloak.frag.spv", &["-DMODEL_CLOAK", "-DSTYLE_CUSTOM"]),
        ("shaders/model.frag", "model_custom.frag.spv", &["-DSTYLE_CUSTOM"]),
        ("shaders/composite_custom.frag", "composite_fast.frag.spv", &["-DCOMPOSITE_FAST"]),
        ("shaders/composite_custom.frag", "composite_fast_agx.frag.spv", &["-DCOMPOSITE_FAST", "-DCOMPOSITE_AGX_NO_UBER"]),
        ("shaders/sky.frag", "sky_custom.frag.spv", &["-DSTYLE_CUSTOM"]),
        ("shaders/fx.frag", "fx_custom.frag.spv", &["-DSTYLE_CUSTOM"]),
        ("shaders/bloom_extract.comp", "bloom_extract_custom.comp.spv", &["-DBLOOM_CUSTOM"]),
        ("shaders/exposure.comp", "exposure_custom.comp.spv", &["-DEXPOSURE_CUSTOM"]),
        ("shaders/kawase_bloom.comp", "kawase_extract.comp.spv", &["-DKAWASE_EXTRACT"]),
        ("shaders/kawase_bloom.comp", "kawase_down.comp.spv", &["-DKAWASE_DOWN"]),
        ("shaders/kawase_bloom.comp", "kawase_up.comp.spv", &["-DKAWASE_UP"]),
        ("shaders/gtao_blur.comp", "gtao_blur_h.comp.spv", &["-DBLUR_H"]),
        ("shaders/gtao_blur.comp", "gtao_blur_v.comp.spv", &["-DBLUR_V"]),
        // Hardware Ray Tracing (VK_KHR_ray_query) Hybrid & Path Tracing variants — Vanilla & non-RT SPIR-V untouched!
        ("shaders/rt_pt_denoise.comp", "rt_pt_denoise_lds.comp.spv", &["-DPT_DENOISE_LDS"]),
        ("shaders/rt_pt_denoise.comp", "rt_pt_denoise_wide.comp.spv", &[]),
        ("shaders/rt_gi_blur.comp", "rt_gi_blur_h.comp.spv", &["-DBLUR_H"]),
        ("shaders/rt_gi_blur.comp", "rt_gi_blur_v.comp.spv", &["-DBLUR_V"]),
        ("shaders/world.frag", "world_rt_opaque.frag.spv", &["-DOPAQUE_ONLY", "-DSTYLE_CUSTOM", "-DRT_HYBRID"]),
        ("shaders/world.frag", "world_rt_nocull.frag.spv", &["-DWORLD_NOCULL", "-DSTYLE_CUSTOM", "-DRT_HYBRID"]),
        ("shaders/world.frag", "world_rt.frag.spv", &["-DSTYLE_CUSTOM", "-DRT_HYBRID"]),
        ("shaders/model.frag", "model_rt_opaque.frag.spv", &["-DOPAQUE_ONLY", "-DSTYLE_CUSTOM", "-DRT_HYBRID"]),
        ("shaders/model.frag", "model_rt_nocull.frag.spv", &["-DMODEL_NOCULL", "-DSTYLE_CUSTOM", "-DRT_HYBRID"]),
        ("shaders/model.frag", "model_rt_cloak.frag.spv", &["-DMODEL_CLOAK", "-DSTYLE_CUSTOM", "-DRT_HYBRID"]),
        ("shaders/model.frag", "model_rt.frag.spv", &["-DSTYLE_CUSTOM", "-DRT_HYBRID"]),
    ];
    println!("cargo:rerun-if-changed=shaders/rt_common.glsl");
    for &(src, out_name, defs) in variants {
        compile(src, out_name, defs);
    }
}
