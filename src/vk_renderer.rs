//! Native Vulkan 1.3 bindless 3D renderer for `demforge-view`.
//!
//! - Vulkan 1.3 Core: Dynamic Rendering (`VK_KHR_dynamic_rendering`) + Synchronization2
//! - Vulkan 1.2 Core: Bindless Descriptor Indexing (`u_textures[1024]`) — draws the
//!   entire TF2 BSP world (brushes + displacements + real VPK/pakfile BC1-3 textures +
//!   baked VRAD lightmaps) in **1 single `vkCmdDrawIndexed` call**!
//! - Reverse-Z `D32_SFLOAT` infinite depth buffer
//! - 1 instanced draw call for all players, sightlines, and projectiles
//! - 1 alpha-blended 2D draw call for the interactive timeline scrubber bar

use crate::bsp::{
    BspEnvironment, BspTree, BspWorld, SkyCameraInfo, StageRanges, SubmodelRanges, WorldVertex,
    MAX_CUBEMAPS,
};
use crate::math::Mat4;
use crate::models::{ClassModelPack, GpuModelMaterial, MeshSlice, ModelVertex, MAX_CHAR_TEXTURES};
use crate::vtf::{DecodedVtf, GpuTexFormat};
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::size_of;
use winit::window::Window;

const FRAMES_IN_FLIGHT: usize = 2;
const MAX_BINDLESS_TEXTURES: u32 = 4096;
const MAX_BINDLESS_CUBEMAPS: u32 = MAX_CUBEMAPS as u32;
pub const MAX_BONE_MATRICES: usize = 16384;
const MAX_FX_VERTS: usize = 32768;
const MAX_ENTITY_INSTANCES: usize = 2048;
const MAX_HUD_VERTS: usize = 16384;
const MAX_EGUI_VERTS: usize = 65536;
const MAX_EGUI_INDICES: usize = 196608;
const MAX_EGUI_TEXTURES: u32 = 64;
const SCENE_UBO_STRIDE: u64 = 1024; // 4x256B aligned, exact fit for 1024B SceneUniforms + 16 dlights + 16 cubemap probes
pub const MAX_DYNAMIC_LIGHTS: usize = 16;
const HDR_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Live dynamic point light (explosions, rockets, Medigun beams, muzzle flashes).
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicLight {
    pub pos: [f32; 3],
    pub radius: f32,
    pub color: [f32; 3],
}

/// Camera world-space basis for exact far-plane skybox ray reconstruction.
#[derive(Debug, Clone, Copy)]
pub struct SkyCamBasis {
    pub fwd: [f32; 3],
    pub right_scaled: [f32; 3], // right * (aspect * tan(fov_y / 2))
    pub up_scaled: [f32; 3],    // up * tan(fov_y / 2)
}

/// Optional 16x 3D skybox camera state computed from `BspWorld::sky_camera`.
#[derive(Debug, Clone, Copy)]
pub struct Sky3dView {
    pub view_proj: Mat4,
    pub cam_pos: [f32; 3],
}

/// Dynamic TF2 character, wearable/hat, viewmodel, weapon, building, payload cart, or projectile draw call.
#[derive(Debug, Clone, Copy)]
pub struct ModelDraw {
    pub slice: MeshSlice,
    pub model_mat: [[f32; 4]; 4], // column-major 4x4 transform
    pub tint: [f32; 3],
    pub uber_glow: f32,
    pub amb_top: [f32; 3], // baked VRAD leaf upper ambient
    pub sun_vis: f32,      // baked VRAD leaf sun visibility [0..1]
    pub amb_bot: [f32; 3], // baked VRAD leaf lower ambient
    pub bone_offset: u32,  // u32::MAX = rigid unskinned model
}

/// Dynamic 3D combat FX billboard / beam / ribbon vertex (40B, premultiplied/additive single-pass).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FxVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4], // rgb = linear HDR color, a = opacity (0.0 = pure additive glow!)
    pub kind: u32,       // 0 = glow/spark, 1 = billowing puff, 2 = medigun beam, 3 = tracer/smoke ribbon
}

/// Dynamic BSP brush submodel draw call (`*1`, `*2`, ... for live moving doors/trains).
#[derive(Debug, Clone, Copy)]
pub struct SubmodelDraw {
    pub model_idx: usize,
    pub model_mat: [[f32; 4]; 4], // column-major 4x4 transform
}

/// Tessellated `egui` frame passed into `VkRenderer::draw_frame` / `draw_and_capture`.
pub struct EguiDrawData<'a> {
    pub primitives: &'a [egui::ClippedPrimitive],
    pub screen_size_points: [f32; 2],
    pub pixels_per_point: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EguiGpuVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [u8; 4],
}

struct EguiDrawCall {
    texture_id: egui::TextureId,
    clip_rect: vk::Rect2D,
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
}

struct EguiTexture {
    img: GpuImage,
    desc_set: vk::DescriptorSet,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EntityInstance {
    pub pos_yaw: [f32; 4],   // xyz = center, w = yaw (rad)
    pub scale_pad: [f32; 4], // xyz = full size, w = pitch (rad)
    pub color: [f32; 4],     // rgb = color, a = emissive [0..1]
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HudVertex {
    pub pos: [f32; 2],   // NDC [-1..1]
    pub color: [f32; 4], // RGBA
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WorldPush {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SkyBgPush {
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ModelPush {
    model: [[f32; 4]; 4],
    tint_uber: [f32; 4],
    amb_top_sun: [f32; 4],
    amb_bot_pad: [f32; 4],
    bone_offset: u32,
    cubemap_id: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostPush {
    uv_bounds: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SceneUniforms {
    sun_dir_has_sky: [f32; 4],
    sun_color_fog_start: [f32; 4],
    ambient_fog_end: [f32; 4],
    fog_color_density: [f32; 4],
    sky_ids_0: [u32; 4],
    sky_ids_1: [u32; 4],
    sky_vscale_0: [f32; 4],
    sky_vscale_1: [f32; 4],
    cam_pos_pad: [f32; 4],
    view_proj: [[f32; 4]; 4],
    dlight_info: [u32; 4],
    dlight_pos_rad: [[f32; 4]; MAX_DYNAMIC_LIGHTS],
    dlight_col: [[f32; 4]; MAX_DYNAMIC_LIGHTS],
    fx_tex_ids: [u32; 4],
    shadow_col_exposure: [f32; 4],
    cubemap_probes: [[f32; 4]; 16],
}

impl SceneUniforms {
    fn from_env(
        env: &BspEnvironment,
        cam_pos: [f32; 3],
        view_proj: Mat4,
        time_secs: f32,
        dlights: &[DynamicLight],
        probes: &[[f32; 4]],
        cam_cubemap: u32,
    ) -> Self {
        let count = dlights.len().min(MAX_DYNAMIC_LIGHTS);
        let mut dlight_pos_rad = [[0.0f32; 4]; MAX_DYNAMIC_LIGHTS];
        let mut dlight_col = [[0.0f32; 4]; MAX_DYNAMIC_LIGHTS];
        for (i, dl) in dlights.iter().take(count).enumerate() {
            dlight_pos_rad[i] = [dl.pos[0], dl.pos[1], dl.pos[2], 1.0 / dl.radius.max(1.0)];
            dlight_col[i] = [dl.color[0], dl.color[1], dl.color[2], 0.0];
        }
        let probe_count = probes.len().min(16);
        let mut cubemap_probes = [[0.0f32; 4]; 16];
        cubemap_probes[..probe_count].copy_from_slice(&probes[..probe_count]);
        let sky_mode = if env.has_hdr_skybox {
            2.0
        } else if env.has_skybox {
            1.0
        } else {
            0.0
        };
        Self {
            sun_dir_has_sky: [env.sun_dir[0], env.sun_dir[1], env.sun_dir[2], sky_mode],
            sun_color_fog_start: [
                env.sun_color[0],
                env.sun_color[1],
                env.sun_color[2],
                env.fog_start,
            ],
            ambient_fog_end: [
                env.ambient_color[0],
                env.ambient_color[1],
                env.ambient_color[2],
                env.fog_end,
            ],
            fog_color_density: [
                env.fog_color[0],
                env.fog_color[1],
                env.fog_color[2],
                env.fog_max_density,
            ],
            sky_ids_0: [
                env.sky_tex_ids[0],
                env.sky_tex_ids[1],
                env.sky_tex_ids[2],
                env.sky_tex_ids[3],
            ],
            sky_ids_1: [
                env.sky_tex_ids[4],
                env.sky_tex_ids[5],
                env.fx_tex_ids[0],
                env.fx_tex_ids[1],
            ],
            sky_vscale_0: [
                env.sky_v_scale[0],
                env.sky_v_scale[1],
                env.sky_v_scale[2],
                env.sky_v_scale[3],
            ],
            sky_vscale_1: [env.sky_v_scale[4], env.sky_v_scale[5], 1.0, 1.0],
            cam_pos_pad: [cam_pos[0], cam_pos[1], cam_pos[2], time_secs],
            view_proj: view_proj.0,
            dlight_info: [
                count as u32,
                probe_count as u32,
                if env.has_cubemaps { 1 } else { 0 },
                cam_cubemap,
            ],
            dlight_pos_rad,
            dlight_col,
            fx_tex_ids: [
                env.fx_tex_ids[2],
                env.fx_tex_ids[3],
                env.fx_tex_ids[4],
                env.fx_tex_ids[5],
            ],
            shadow_col_exposure: [
                env.shadow_color[0],
                env.shadow_color[1],
                env.shadow_color[2],
                env.tonemap_exposure,
            ],
            cubemap_probes,
        }
    }

    fn for_sky3d(
        env: &BspEnvironment,
        sc: &SkyCameraInfo,
        sky3d_cam_pos: [f32; 3],
        sky3d_vp: Mat4,
        time_secs: f32,
    ) -> Self {
        let mut u = Self::from_env(env, sky3d_cam_pos, sky3d_vp, time_secs, &[], &[], 0);
        let inv_scale = 1.0 / sc.scale.max(1.0);
        if sc.fog_enable {
            u.sun_color_fog_start[3] = sc.fog_start * inv_scale;
            u.ambient_fog_end[3] = sc.fog_end * inv_scale;
            u.fog_color_density = [
                sc.fog_color[0],
                sc.fog_color[1],
                sc.fog_color[2],
                sc.fog_max_density,
            ];
        } else {
            u.fog_color_density[3] = 0.0;
        }
        u
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BoxVertex {
    pos: [f32; 3],
    normal: [f32; 3],
}

struct GpuBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}

struct GpuImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

struct FrameSync {
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    render_finished: vk::Semaphore,
    in_flight: vk::Fence,
    inst_buf: GpuBuffer,
    hud_buf: GpuBuffer,
    bone_buf: GpuBuffer,
    fx_buf: GpuBuffer,
    egui_vb: GpuBuffer,
    egui_ib: GpuBuffer,
}

pub struct VkRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    phys_device: vk::PhysicalDevice,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    device: ash::Device,
    queue: vk::Queue,
    gpu_name: String,

    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_format: vk::Format,
    swapchain_extent: vk::Extent2D,
    swapchain_images: Vec<vk::Image>,
    swapchain_views: Vec<vk::ImageView>,
    msaa_samples: vk::SampleCountFlags,
    hdr_msaa_image: Option<GpuImage>,
    hdr_resolve_image: GpuImage,
    bloom_a_image: GpuImage,
    bloom_b_image: GpuImage,
    bloom_extent: vk::Extent2D,
    depth_image: GpuImage,
    vsync: bool,

    // HDR Bloom + Source Tonemap composite post-processing
    post_desc_layout: vk::DescriptorSetLayout,
    post_desc_pool: vk::DescriptorPool,
    post_ds_extract: vk::DescriptorSet,
    post_ds_blur_h: vk::DescriptorSet,
    post_ds_blur_v: vk::DescriptorSet,
    post_ds_composite: vk::DescriptorSet,
    post_pipe_layout: vk::PipelineLayout,
    bloom_pipeline: vk::Pipeline,
    composite_pipeline: vk::Pipeline,

    cmd_pool: vk::CommandPool,
    frames: Vec<FrameSync>,
    frame_idx: usize,

    // Bindless world resources (PVS stages + 16x 3D skybox + dynamic brush submodels)
    world_vb: GpuBuffer,
    world_ib: GpuBuffer,
    world_index_count: u32,
    sky_vb: GpuBuffer,
    sky_ib: GpuBuffer,
    sky_index_count: u32,
    stages: Vec<StageRanges>,
    sky3d: StageRanges,
    sky_camera: Option<SkyCameraInfo>,
    submodels: Vec<SubmodelRanges>,
    bsp_tree: BspTree,
    last_stage: usize,
    bsp_env: BspEnvironment,
    scene_ubo: GpuBuffer, // 512B: [0..256) main camera, [256..512) 16x 3D skybox camera
    box_vb: GpuBuffer,
    box_ib: GpuBuffer,
    world_sampler: vk::Sampler,
    lm_sampler: vk::Sampler,
    lightmap_img: GpuImage,
    world_textures: Vec<GpuImage>,
    world_cubemaps: Vec<GpuImage>,
    color_lut_img: GpuImage,

    desc_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    sky3d_desc_set: vk::DescriptorSet,
    vm_desc_set: vk::DescriptorSet,

    world_pipe_layout: vk::PipelineLayout,
    world_pipeline: vk::Pipeline,
    world_translucent_pipeline: vk::Pipeline,
    sky_geom_pipe_layout: vk::PipelineLayout,
    sky_geom_pipeline: vk::Pipeline,
    sky_bg_pipe_layout: vk::PipelineLayout,
    sky_bg_pipeline: vk::Pipeline,
    fx_pipe_layout: vk::PipelineLayout,
    fx_pipeline: vk::Pipeline,
    entity_pipe_layout: vk::PipelineLayout,
    entity_pipeline: vk::Pipeline,
    hud_pipe_layout: vk::PipelineLayout,
    hud_pipeline: vk::Pipeline,

    // Dynamic TF2 animated characters, weapons, buildings, payload carts, & projectiles
    char_vb: GpuBuffer,
    char_ib: GpuBuffer,
    char_mat_buf: GpuBuffer,
    char_textures: Vec<GpuImage>,
    char_desc_layout: vk::DescriptorSetLayout,
    char_desc_pool: vk::DescriptorPool,
    char_desc_sets: Vec<vk::DescriptorSet>,
    model_pipe_layout: vk::PipelineLayout,
    model_pipeline: vk::Pipeline,
    class_meshes: [[MeshSlice; 2]; 10],
    rocket_mesh: MeshSlice,

    // Native Vulkan 1.3 egui overlay pass
    egui_desc_layout: vk::DescriptorSetLayout,
    egui_desc_pool: vk::DescriptorPool,
    egui_pipe_layout: vk::PipelineLayout,
    egui_pipeline: vk::Pipeline,
    egui_textures: HashMap<egui::TextureId, EguiTexture>,
}

impl VkRenderer {
    pub fn new(window: &Window, bsp: &BspWorld, vsync: bool) -> Result<Self, String> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("load libvulkan: {e}"))?;
            let display_handle = window.display_handle().map_err(|e| e.to_string())?.as_raw();
            let window_handle = window.window_handle().map_err(|e| e.to_string())?.as_raw();

            let app_info = vk::ApplicationInfo::default()
                .application_name(c"demforge-view")
                .application_version(vk::make_api_version(0, 0, 1, 0))
                .engine_name(c"demforge")
                .api_version(vk::API_VERSION_1_3);

            let surface_exts = ash_window::enumerate_required_extensions(display_handle)
                .map_err(|e| format!("surface extensions: {e}"))?;

            let inst_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(surface_exts);

            let instance = entry
                .create_instance(&inst_info, None)
                .map_err(|e| format!("vkCreateInstance: {e}"))?;

            let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
            let surface = ash_window::create_surface(
                &entry,
                &instance,
                display_handle,
                window_handle,
                None,
            )
            .map_err(|e| format!("create Vulkan surface: {e}"))?;

            // Pick best GPU (prefer discrete Vulkan 1.3 GPU supporting graphics+present)
            let pdevs = instance
                .enumerate_physical_devices()
                .map_err(|e| format!("enumerate GPUs: {e}"))?;

            let mut chosen: Option<(vk::PhysicalDevice, u32, String, i32)> = None;
            for pdev in pdevs {
                let props = instance.get_physical_device_properties(pdev);
                if props.api_version < vk::API_VERSION_1_3 {
                    continue;
                }
                let qfams = instance.get_physical_device_queue_family_properties(pdev);
                let mut found_q = None;
                for (qi, qf) in qfams.iter().enumerate() {
                    if qf.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && surface_loader
                            .get_physical_device_surface_support(pdev, qi as u32, surface)
                            .unwrap_or(false)
                    {
                        found_q = Some(qi as u32);
                        break;
                    }
                }
                let Some(q) = found_q else { continue };
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
                    _ => 100,
                };
                let name = CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                if chosen.as_ref().map(|c| score > c.3).unwrap_or(true) {
                    chosen = Some((pdev, q, name, score));
                }
            }

            let (phys_device, queue_family, gpu_name, _) =
                chosen.ok_or_else(|| "no Vulkan 1.3 GPU with Wayland/X11 present support".to_string())?;
            let mem_props = instance.get_physical_device_memory_properties(phys_device);
            let phys_features = instance.get_physical_device_features(phys_device);
            let phys_props = instance.get_physical_device_properties(phys_device);
            let msaa_mask = phys_props.limits.framebuffer_color_sample_counts
                & phys_props.limits.framebuffer_depth_sample_counts;
            let msaa_samples = if msaa_mask.contains(vk::SampleCountFlags::TYPE_4) {
                vk::SampleCountFlags::TYPE_4
            } else if msaa_mask.contains(vk::SampleCountFlags::TYPE_2) {
                vk::SampleCountFlags::TYPE_2
            } else {
                vk::SampleCountFlags::TYPE_1
            };

            let queue_prio = [1.0f32];
            let queue_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&queue_prio)];

            let dev_exts = [ash::khr::swapchain::NAME.as_ptr()];

            let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
                .descriptor_indexing(true)
                .shader_sampled_image_array_non_uniform_indexing(true)
                .descriptor_binding_partially_bound(true)
                .runtime_descriptor_array(true);

            let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true);

            let features10 = vk::PhysicalDeviceFeatures::default()
                .sampler_anisotropy(phys_features.sampler_anisotropy == vk::TRUE);

            let mut features2 = vk::PhysicalDeviceFeatures2::default()
                .features(features10)
                .push_next(&mut features12)
                .push_next(&mut features13);

            let dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&dev_exts)
                .push_next(&mut features2);

            let device = instance
                .create_device(phys_device, &dev_info, None)
                .map_err(|e| format!("vkCreateDevice: {e}"))?;
            let queue = device.get_device_queue(queue_family, 0);
            let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);

            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("create command pool: {e}"))?;

            // Create initial swapchain + reverse-Z depth buffer
            let size = window.inner_size();
            let (swapchain, swapchain_format, swapchain_extent, swapchain_images, swapchain_views) =
                create_swapchain(
                    &surface_loader,
                    &swapchain_loader,
                    phys_device,
                    &device,
                    surface,
                    size.width.max(1),
                    size.height.max(1),
                    vsync,
                    vk::SwapchainKHR::null(),
                )?;
            let depth_image = create_depth_image(&device, &mem_props, swapchain_extent, msaa_samples)?;
            let (hdr_msaa_image, hdr_resolve_image, bloom_a_image, bloom_b_image, bloom_extent) =
                create_hdr_targets(&device, &mem_props, swapchain_extent, msaa_samples)?;

            // Allocate per-frame sync + persistently mapped instance/HUD buffers
            let cmd_alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(FRAMES_IN_FLIGHT as u32);
            let cmds = device
                .allocate_command_buffers(&cmd_alloc)
                .map_err(|e| format!("alloc cmds: {e}"))?;

            let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
            for cmd in cmds {
                let sem_info = vk::SemaphoreCreateInfo::default();
                let fence_info = vk::FenceCreateInfo::default()
                    .flags(vk::FenceCreateFlags::SIGNALED);
                let inst_buf = create_buffer(
                    &device,
                    &mem_props,
                    (MAX_ENTITY_INSTANCES * size_of::<EntityInstance>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                )?;
                let hud_buf = create_buffer(
                    &device,
                    &mem_props,
                    (MAX_HUD_VERTS * size_of::<HudVertex>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                )?;
                let bone_buf = create_buffer(
                    &device,
                    &mem_props,
                    (MAX_BONE_MATRICES * size_of::<[[f32; 4]; 4]>()) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                )?;
                let fx_buf = create_buffer(
                    &device,
                    &mem_props,
                    (MAX_FX_VERTS * size_of::<FxVertex>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                )?;
                let egui_vb = create_buffer(
                    &device,
                    &mem_props,
                    (MAX_EGUI_VERTS * size_of::<EguiGpuVertex>()) as u64,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                )?;
                let egui_ib = create_buffer(
                    &device,
                    &mem_props,
                    (MAX_EGUI_INDICES * size_of::<u32>()) as u64,
                    vk::BufferUsageFlags::INDEX_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                )?;
                frames.push(FrameSync {
                    cmd,
                    image_available: device.create_semaphore(&sem_info, None).unwrap(),
                    render_finished: device.create_semaphore(&sem_info, None).unwrap(),
                    in_flight: device.create_fence(&fence_info, None).unwrap(),
                    inst_buf,
                    hud_buf,
                    bone_buf,
                    fx_buf,
                    egui_vb,
                    egui_ib,
                });
            }

            // Upload BSP geometry + unit cube + lightmap atlas + all bindless textures in ONE batched transfer!
            let (box_verts, box_indices) = build_unit_box();
            let world_vb = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&bsp.vertices),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            let world_ib = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&bsp.indices),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            let sky_vb = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&bsp.sky_vertices),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            let sky_ib = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&bsp.sky_indices),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            let scene_ubo = create_buffer(
                &device,
                &mem_props,
                SCENE_UBO_STRIDE * 3,
                vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )?;
            let box_vb = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&box_verts),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            let box_ib = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&box_indices),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;

            let (lightmap_img, world_textures, world_cubemaps, color_lut_img) =
                upload_all_textures(&device, &mem_props, cmd_pool, queue, bsp)?;

            // Samplers (full mipmap chain LOD_CLAMP_NONE + 16x anisotropic filtering for high-settings TF2!)
            let aniso = phys_features.sampler_anisotropy == vk::TRUE;
            let world_sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                        .address_mode_u(vk::SamplerAddressMode::REPEAT)
                        .address_mode_v(vk::SamplerAddressMode::REPEAT)
                        .address_mode_w(vk::SamplerAddressMode::REPEAT)
                        .anisotropy_enable(aniso)
                        .max_anisotropy(if aniso { 16.0 } else { 1.0 })
                        .min_lod(0.0)
                        .max_lod(vk::LOD_CLAMP_NONE),
                    None,
                )
                .map_err(|e| format!("world sampler: {e}"))?;

            let lm_sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .min_lod(0.0)
                        .max_lod(vk::LOD_CLAMP_NONE),
                    None,
                )
                .map_err(|e| format!("lm sampler: {e}"))?;

            // Bindless Descriptor Set Layout (Set 0: sampler, lightmap, texture2D[4096], SceneUBO, clampSampler, textureCube[128])
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(MAX_BINDLESS_TEXTURES)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(5)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(MAX_BINDLESS_CUBEMAPS)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            let binding_flags = [
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::PARTIALLY_BOUND,
            ];
            let mut ext_flags =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
            let desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .bindings(&bindings)
                        .push_next(&mut ext_flags),
                    None,
                )
                .map_err(|e| format!("descriptor set layout: {e}"))?;

            // Allocate THREE Set 0 descriptor sets:
            // [0] = main camera UBO, [1] = sky3d UBO, [2] = viewmodel UBO
            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLER)
                    .descriptor_count(6),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(3),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count((MAX_BINDLESS_TEXTURES + MAX_BINDLESS_CUBEMAPS) * 3),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(3),
            ];
            let desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(3)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(|e| format!("descriptor pool: {e}"))?;

            let set_layouts_3 = [desc_layout, desc_layout, desc_layout];
            let desc_sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&set_layouts_3),
                )
                .map_err(|e| format!("alloc descriptor sets: {e}"))?;
            let desc_set = desc_sets[0];
            let sky3d_desc_set = desc_sets[1];
            let vm_desc_set = desc_sets[2];

            // Write descriptors for main world, 16x 3D skybox, and POV viewmodel sets
            let sampler_info = [vk::DescriptorImageInfo::default().sampler(world_sampler)];
            let clamp_sampler_info = [vk::DescriptorImageInfo::default().sampler(lm_sampler)];
            let lm_info = [vk::DescriptorImageInfo::default()
                .sampler(lm_sampler)
                .image_view(lightmap_img.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let tex_infos: Vec<vk::DescriptorImageInfo> = world_textures
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let cube_infos: Vec<vk::DescriptorImageInfo> = world_cubemaps
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let ubo_main_info = [vk::DescriptorBufferInfo::default()
                .buffer(scene_ubo.buffer)
                .offset(0)
                .range(size_of::<SceneUniforms>() as u64)];
            let ubo_sky3d_info = [vk::DescriptorBufferInfo::default()
                .buffer(scene_ubo.buffer)
                .offset(SCENE_UBO_STRIDE)
                .range(size_of::<SceneUniforms>() as u64)];
            let ubo_vm_info = [vk::DescriptorBufferInfo::default()
                .buffer(scene_ubo.buffer)
                .offset(SCENE_UBO_STRIDE * 2)
                .range(size_of::<SceneUniforms>() as u64)];

            for (ds, ubo_inf) in [
                (desc_set, &ubo_main_info),
                (sky3d_desc_set, &ubo_sky3d_info),
                (vm_desc_set, &ubo_vm_info),
            ] {
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&sampler_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&lm_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&tex_infos),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(ubo_inf),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&clamp_sampler_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&cube_infos),
                ];
                device.update_descriptor_sets(&writes, &[]);
            }

            // Dynamic TF2 class/weapon/prop/building model resources (Set 1: binding 0 = textures, binding 1 = bone SSBO, binding 2 = material SSBO)
            let empty_pack = ClassModelPack::empty();
            let char_vb = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&empty_pack.vertices),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            let char_ib = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&empty_pack.indices),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            let char_mat_buf = upload_static_buffer(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                as_bytes(&empty_pack.materials),
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            let char_textures = upload_texture_list(
                &device,
                &mem_props,
                cmd_pool,
                queue,
                &empty_pack.textures,
            )?;
            let char_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(MAX_CHAR_TEXTURES as u32)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            let char_bflags = [
                vk::DescriptorBindingFlags::PARTIALLY_BOUND,
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
            ];
            let mut char_ext = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
                .binding_flags(&char_bflags);
            let char_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .bindings(&char_bindings)
                        .push_next(&mut char_ext),
                    None,
                )
                .map_err(|e| format!("char desc layout: {e}"))?;
            let char_pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count((MAX_CHAR_TEXTURES * FRAMES_IN_FLIGHT) as u32),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count((FRAMES_IN_FLIGHT * 2) as u32),
            ];
            let char_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(FRAMES_IN_FLIGHT as u32)
                        .pool_sizes(&char_pool_sizes),
                    None,
                )
                .map_err(|e| format!("char desc pool: {e}"))?;
            let char_layouts = vec![char_desc_layout; FRAMES_IN_FLIGHT];
            let char_desc_sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(char_desc_pool)
                        .set_layouts(&char_layouts),
                )
                .map_err(|e| format!("alloc char desc sets: {e}"))?;
            let char_tex_infos: Vec<vk::DescriptorImageInfo> = char_textures
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let char_mat_info = [vk::DescriptorBufferInfo::default()
                .buffer(char_mat_buf.buffer)
                .offset(0)
                .range((empty_pack.materials.len().max(1) * size_of::<GpuModelMaterial>()) as u64)];
            for (fi, &cds) in char_desc_sets.iter().enumerate() {
                let bone_info = [vk::DescriptorBufferInfo::default()
                    .buffer(frames[fi].bone_buf.buffer)
                    .offset(0)
                    .range((MAX_BONE_MATRICES * size_of::<[[f32; 4]; 4]>()) as u64)];
                device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&char_tex_infos),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&bone_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&char_mat_info),
                    ],
                    &[],
                );
            }

            // 3D HDR MSAA scene pipelines (`R16G16B16A16_SFLOAT` + `D32_SFLOAT` + `msaa_samples`)
            let (world_pipe_layout, world_pipeline, world_translucent_pipeline) =
                create_world_pipelines(&device, desc_layout, HDR_FORMAT, msaa_samples)?;
            let (sky_geom_pipe_layout, sky_geom_pipeline) =
                create_sky_geom_pipeline(&device, desc_layout, HDR_FORMAT, msaa_samples)?;
            let (sky_bg_pipe_layout, sky_bg_pipeline) =
                create_sky_bg_pipeline(&device, desc_layout, HDR_FORMAT, msaa_samples)?;
            let (model_pipe_layout, model_pipeline) =
                create_model_pipeline(&device, desc_layout, char_desc_layout, HDR_FORMAT, msaa_samples)?;
            let (fx_pipe_layout, fx_pipeline) =
                create_fx_pipeline(&device, desc_layout, HDR_FORMAT, msaa_samples)?;
            let (entity_pipe_layout, entity_pipeline) =
                create_entity_pipeline(&device, HDR_FORMAT, msaa_samples)?;

            // Post-processing HDR Bloom + Source HDR Tonemap + 3D Color Correction LUT (1x native swapchain)
            let post_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            let post_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&post_bindings),
                    None,
                )
                .map_err(|e| format!("post desc layout: {e}"))?;
            let post_pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(12)];
            let post_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(4)
                        .pool_sizes(&post_pool_sizes),
                    None,
                )
                .map_err(|e| format!("post desc pool: {e}"))?;
            let post_layouts4 = [
                post_desc_layout,
                post_desc_layout,
                post_desc_layout,
                post_desc_layout,
            ];
            let post_sets = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(post_desc_pool)
                        .set_layouts(&post_layouts4),
                )
                .map_err(|e| format!("alloc post desc sets: {e}"))?;
            let post_ds_extract = post_sets[0];
            let post_ds_blur_h = post_sets[1];
            let post_ds_blur_v = post_sets[2];
            let post_ds_composite = post_sets[3];
            update_post_descriptors(
                &device,
                lm_sampler,
                &hdr_resolve_image,
                &bloom_a_image,
                &bloom_b_image,
                &color_lut_img,
                [post_ds_extract, post_ds_blur_h, post_ds_blur_v, post_ds_composite],
            );
            let (post_pipe_layout, bloom_pipeline, composite_pipeline) =
                create_post_pipelines(&device, post_desc_layout, swapchain_format)?;

            let (hud_pipe_layout, hud_pipeline) =
                create_hud_pipeline(&device, swapchain_format)?;

            // egui descriptor layout / pool / pipeline
            let egui_binding = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let egui_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&egui_binding),
                    None,
                )
                .map_err(|e| format!("egui desc layout: {e}"))?;
            let egui_pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_EGUI_TEXTURES)];
            let egui_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        .max_sets(MAX_EGUI_TEXTURES)
                        .pool_sizes(&egui_pool_sizes),
                    None,
                )
                .map_err(|e| format!("egui desc pool: {e}"))?;
            let (egui_pipe_layout, egui_pipeline) =
                create_egui_pipeline(&device, egui_desc_layout, swapchain_format)?;

            Ok(Self {
                _entry: entry,
                instance,
                surface_loader,
                surface,
                phys_device,
                mem_props,
                device,
                queue,
                gpu_name,
                swapchain_loader,
                swapchain,
                swapchain_format,
                swapchain_extent,
                swapchain_images,
                swapchain_views,
                msaa_samples,
                hdr_msaa_image,
                hdr_resolve_image,
                bloom_a_image,
                bloom_b_image,
                bloom_extent,
                depth_image,
                vsync,
                post_desc_layout,
                post_desc_pool,
                post_ds_extract,
                post_ds_blur_h,
                post_ds_blur_v,
                post_ds_composite,
                post_pipe_layout,
                bloom_pipeline,
                composite_pipeline,
                cmd_pool,
                frames,
                frame_idx: 0,
                world_vb,
                world_ib,
                world_index_count: bsp.indices.len() as u32,
                sky_vb,
                sky_ib,
                sky_index_count: bsp.sky_indices.len() as u32,
                stages: bsp.stages.clone(),
                sky3d: bsp.sky3d,
                sky_camera: bsp.sky_camera,
                submodels: bsp.submodels.clone(),
                bsp_tree: bsp.bsp_tree.clone(),
                last_stage: 0,
                bsp_env: bsp.env,
                scene_ubo,
                box_vb,
                box_ib,
                world_sampler,
                lm_sampler,
                lightmap_img,
                world_textures,
                world_cubemaps,
                color_lut_img,
                desc_layout,
                desc_pool,
                desc_set,
                sky3d_desc_set,
                vm_desc_set,
                world_pipe_layout,
                world_pipeline,
                world_translucent_pipeline,
                sky_geom_pipe_layout,
                sky_geom_pipeline,
                sky_bg_pipe_layout,
                sky_bg_pipeline,
                fx_pipe_layout,
                fx_pipeline,
                entity_pipe_layout,
                entity_pipeline,
                hud_pipe_layout,
                hud_pipeline,
                char_vb,
                char_ib,
                char_mat_buf,
                char_textures,
                char_desc_layout,
                char_desc_pool,
                char_desc_sets,
                model_pipe_layout,
                model_pipeline,
                class_meshes: [[MeshSlice::default(); 2]; 10],
                rocket_mesh: MeshSlice::default(),
                egui_desc_layout,
                egui_desc_pool,
                egui_pipe_layout,
                egui_pipeline,
                egui_textures: HashMap::new(),
            })
        }
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu_name
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.swapchain_extent.width, self.swapchain_extent.height)
    }

    pub fn vsync(&self) -> bool {
        self.vsync
    }

    pub fn set_vsync(&mut self, vsync: bool) {
        if self.vsync != vsync {
            self.vsync = vsync;
            let (w, h) = self.extent();
            let _ = self.recreate_swapchain(w, h);
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            let _ = self.recreate_swapchain(width, height);
        }
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
        unsafe {
            let _ = self.device.device_wait_idle();
            for &v in &self.swapchain_views {
                self.device.destroy_image_view(v, None);
            }
            destroy_image(&self.device, &self.depth_image);
            if let Some(ref ms) = self.hdr_msaa_image {
                destroy_image(&self.device, ms);
            }
            destroy_image(&self.device, &self.hdr_resolve_image);
            destroy_image(&self.device, &self.bloom_a_image);
            destroy_image(&self.device, &self.bloom_b_image);

            let old = self.swapchain;
            let (sc, fmt, ext, imgs, views) = create_swapchain(
                &self.surface_loader,
                &self.swapchain_loader,
                self.phys_device,
                &self.device,
                self.surface,
                width.max(1),
                height.max(1),
                self.vsync,
                old,
            )?;
            self.swapchain_loader.destroy_swapchain(old, None);
            self.swapchain = sc;
            self.swapchain_format = fmt;
            self.swapchain_extent = ext;
            self.swapchain_images = imgs;
            self.swapchain_views = views;
            self.depth_image =
                create_depth_image(&self.device, &self.mem_props, ext, self.msaa_samples)?;
            let (ms_img, res_img, ba_img, bb_img, b_ext) =
                create_hdr_targets(&self.device, &self.mem_props, ext, self.msaa_samples)?;
            self.hdr_msaa_image = ms_img;
            self.hdr_resolve_image = res_img;
            self.bloom_a_image = ba_img;
            self.bloom_b_image = bb_img;
            self.bloom_extent = b_ext;
            update_post_descriptors(
                &self.device,
                self.lm_sampler,
                &self.hdr_resolve_image,
                &self.bloom_a_image,
                &self.bloom_b_image,
                &self.color_lut_img,
                [
                    self.post_ds_extract,
                    self.post_ds_blur_h,
                    self.post_ds_blur_v,
                    self.post_ds_composite,
                ],
            );
            Ok(())
        }
    }

    /// Upload the 9 RED/BLU TF2 mercenary class models + rocket once (persists across map swaps).
    pub fn upload_class_models(&mut self, pack: &ClassModelPack) -> Result<(), String> {
        if !pack.has_models() {
            return Ok(());
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            destroy_buffer(&self.device, &self.char_vb);
            destroy_buffer(&self.device, &self.char_ib);
            destroy_buffer(&self.device, &self.char_mat_buf);
            for t in &self.char_textures {
                destroy_image(&self.device, t);
            }
            self.char_textures.clear();

            self.char_vb = upload_static_buffer(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                as_bytes(&pack.vertices),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            self.char_ib = upload_static_buffer(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                as_bytes(&pack.indices),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            let default_mat = GpuModelMaterial::default();
            let mats_slice = if pack.materials.is_empty() {
                std::slice::from_ref(&default_mat)
            } else {
                &pack.materials
            };
            self.char_mat_buf = upload_static_buffer(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                as_bytes(mats_slice),
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.char_textures = upload_texture_list(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                &pack.textures,
            )?;
            let infos: Vec<vk::DescriptorImageInfo> = self
                .char_textures
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let mat_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.char_mat_buf.buffer)
                .offset(0)
                .range((mats_slice.len() * size_of::<GpuModelMaterial>()) as u64)];
            for &cds in &self.char_desc_sets {
                self.device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                            .image_info(&infos),
                        vk::WriteDescriptorSet::default()
                            .dst_set(cds)
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&mat_info),
                    ],
                    &[],
                );
            }
            self.class_meshes = pack.class_meshes;
            self.rocket_mesh = pack.rocket_mesh;
            Ok(())
        }
    }

    pub fn sky_camera(&self) -> Option<SkyCameraInfo> {
        self.sky_camera
    }

    pub fn bsp_tree(&self) -> &BspTree {
        &self.bsp_tree
    }

    pub fn bsp_env(&self) -> &BspEnvironment {
        &self.bsp_env
    }

    pub fn class_mesh(&self, class_id: u8, team: u8) -> MeshSlice {
        let cid = (class_id as usize).clamp(1, 9);
        let tslot = if team == 3 { 1 } else { 0 };
        self.class_meshes[cid][tslot]
    }

    pub fn rocket_mesh(&self) -> MeshSlice {
        self.rocket_mesh
    }

    /// Swap out the loaded TF2 BSP world mesh, skybox, textures, and lightmap live without recreating the window.
    pub fn replace_world(&mut self, bsp: &BspWorld) -> Result<(), String> {
        unsafe {
            let _ = self.device.device_wait_idle();
            destroy_buffer(&self.device, &self.world_vb);
            destroy_buffer(&self.device, &self.world_ib);
            destroy_buffer(&self.device, &self.sky_vb);
            destroy_buffer(&self.device, &self.sky_ib);
            destroy_image(&self.device, &self.lightmap_img);
            destroy_image(&self.device, &self.color_lut_img);
            for t in &self.world_textures {
                destroy_image(&self.device, t);
            }
            self.world_textures.clear();
            for cm in &self.world_cubemaps {
                destroy_image(&self.device, cm);
            }
            self.world_cubemaps.clear();

            self.world_vb = upload_static_buffer(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                as_bytes(&bsp.vertices),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            self.world_ib = upload_static_buffer(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                as_bytes(&bsp.indices),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            self.world_index_count = bsp.indices.len() as u32;
            self.sky_vb = upload_static_buffer(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                as_bytes(&bsp.sky_vertices),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            self.sky_ib = upload_static_buffer(
                &self.device,
                &self.mem_props,
                self.cmd_pool,
                self.queue,
                as_bytes(&bsp.sky_indices),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            self.sky_index_count = bsp.sky_indices.len() as u32;
            self.stages = bsp.stages.clone();
            self.sky3d = bsp.sky3d;
            self.sky_camera = bsp.sky_camera;
            self.submodels = bsp.submodels.clone();
            self.bsp_tree = bsp.bsp_tree.clone();
            self.last_stage = 0;
            self.bsp_env = bsp.env;

            let (lm, texs, cubes, lut_img) =
                upload_all_textures(&self.device, &self.mem_props, self.cmd_pool, self.queue, bsp)?;
            self.lightmap_img = lm;
            self.world_textures = texs;
            self.world_cubemaps = cubes;
            self.color_lut_img = lut_img;

            let lm_info = [vk::DescriptorImageInfo::default()
                .sampler(self.lm_sampler)
                .image_view(self.lightmap_img.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let tex_infos: Vec<vk::DescriptorImageInfo> = self
                .world_textures
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            let cube_infos: Vec<vk::DescriptorImageInfo> = self
                .world_cubemaps
                .iter()
                .map(|t| {
                    vk::DescriptorImageInfo::default()
                        .image_view(t.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                })
                .collect();
            for ds in [self.desc_set, self.sky3d_desc_set, self.vm_desc_set] {
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&lm_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&tex_infos),
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&cube_infos),
                ];
                self.device.update_descriptor_sets(&writes, &[]);
            }
            update_post_descriptors(
                &self.device,
                self.lm_sampler,
                &self.hdr_resolve_image,
                &self.bloom_a_image,
                &self.bloom_b_image,
                &self.color_lut_img,
                [
                    self.post_ds_extract,
                    self.post_ds_blur_h,
                    self.post_ds_blur_v,
                    self.post_ds_composite,
                ],
            );
            Ok(())
        }
    }

    /// Apply `egui::TexturesDelta` (font atlas & dynamic UI textures) to Vulkan.
    pub fn update_egui_textures(&mut self, delta: &egui::TexturesDelta) -> Result<(), String> {
        if delta.set.is_empty() && delta.free.is_empty() {
            return Ok(());
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            for (id, image_deltas) in &delta.set {
                for image_delta in image_deltas {
                    let (w, h, rgba) = egui_image_to_rgba(&image_delta.image);
                    if let Some([px, py]) = image_delta.pos {
                        if let Some(existing) = self.egui_textures.get(id) {
                            upload_image_subrect(
                                &self.device,
                                &self.mem_props,
                                self.cmd_pool,
                                self.queue,
                                existing.img.image,
                                px as i32,
                                py as i32,
                                w,
                                h,
                                &rgba,
                            )?;
                        }
                    } else {
                        if let Some(old) = self.egui_textures.remove(id) {
                            destroy_image(&self.device, &old.img);
                            let _ = self
                                .device
                                .free_descriptor_sets(self.egui_desc_pool, &[old.desc_set]);
                        }
                        let img = create_sampled_image(
                            &self.device,
                            &self.mem_props,
                            w,
                            h,
                            vk::Format::R8G8B8A8_UNORM,
                        )?;
                        upload_image_full(
                            &self.device,
                            &self.mem_props,
                            self.cmd_pool,
                            self.queue,
                            img.image,
                            w,
                            h,
                            &rgba,
                        )?;
                        let desc_set = self
                            .device
                            .allocate_descriptor_sets(
                                &vk::DescriptorSetAllocateInfo::default()
                                    .descriptor_pool(self.egui_desc_pool)
                                    .set_layouts(std::slice::from_ref(&self.egui_desc_layout)),
                            )
                            .map_err(|e| format!("alloc egui desc set: {e}"))?[0];
                        let img_info = [vk::DescriptorImageInfo::default()
                            .sampler(self.lm_sampler)
                            .image_view(img.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                        let write = [vk::WriteDescriptorSet::default()
                            .dst_set(desc_set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&img_info)];
                        self.device.update_descriptor_sets(&write, &[]);
                        self.egui_textures.insert(
                            *id,
                            EguiTexture {
                                img,
                                desc_set,
                            },
                        );
                    }
                }
            }

            for id in &delta.free {
                if let Some(old) = self.egui_textures.remove(id) {
                    destroy_image(&self.device, &old.img);
                    let _ = self
                        .device
                        .free_descriptor_sets(self.egui_desc_pool, &[old.desc_set]);
                }
            }
            Ok(())
        }
    }

    fn stage_egui_frame(&self, fi: usize, egui_data: Option<&EguiDrawData<'_>>) -> Vec<EguiDrawCall> {
        let Some(data) = egui_data else {
            return Vec::new();
        };
        let frame = &self.frames[fi];
        let mut calls = Vec::with_capacity(data.primitives.len());
        let mut v_cursor = 0usize;
        let mut i_cursor = 0usize;
        let ppp = data.pixels_per_point;
        let fb_w = self.swapchain_extent.width as i32;
        let fb_h = self.swapchain_extent.height as i32;

        unsafe {
            let v_ptr = frame.egui_vb.mapped as *mut EguiGpuVertex;
            let i_ptr = frame.egui_ib.mapped as *mut u32;

            for prim in data.primitives {
                let egui::epaint::Primitive::Mesh(mesh) = &prim.primitive else {
                    continue;
                };
                if mesh.indices.is_empty() || mesh.vertices.is_empty() {
                    continue;
                }
                if v_cursor + mesh.vertices.len() > MAX_EGUI_VERTS
                    || i_cursor + mesh.indices.len() > MAX_EGUI_INDICES
                {
                    break;
                }

                let min_x = (prim.clip_rect.min.x * ppp).round().clamp(0.0, fb_w as f32) as i32;
                let min_y = (prim.clip_rect.min.y * ppp).round().clamp(0.0, fb_h as f32) as i32;
                let max_x = (prim.clip_rect.max.x * ppp).round().clamp(0.0, fb_w as f32) as i32;
                let max_y = (prim.clip_rect.max.y * ppp).round().clamp(0.0, fb_h as f32) as i32;
                if max_x <= min_x || max_y <= min_y {
                    continue;
                }

                let base_v = v_cursor as i32;
                let base_i = i_cursor as u32;
                for (k, v) in mesh.vertices.iter().enumerate() {
                    v_ptr.add(v_cursor + k).write(EguiGpuVertex {
                        pos: [v.pos.x, v.pos.y],
                        uv: [v.uv.x, v.uv.y],
                        color: v.color.to_array(),
                    });
                }
                std::ptr::copy_nonoverlapping(
                    mesh.indices.as_ptr(),
                    i_ptr.add(i_cursor),
                    mesh.indices.len(),
                );
                v_cursor += mesh.vertices.len();
                i_cursor += mesh.indices.len();

                calls.push(EguiDrawCall {
                    texture_id: mesh.texture_id,
                    clip_rect: vk::Rect2D {
                        offset: vk::Offset2D { x: min_x, y: min_y },
                        extent: vk::Extent2D {
                            width: (max_x - min_x) as u32,
                            height: (max_y - min_y) as u32,
                        },
                    },
                    first_index: base_i,
                    index_count: mesh.indices.len() as u32,
                    vertex_offset: base_v,
                });
            }
        }
        calls
    }

    /// Capture the last rendered swapchain image into a raw RGBA8 buffer (width, height, bytes).
    /// Requires `VK_IMAGE_USAGE_TRANSFER_SRC_BIT` on swapchain images.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_and_capture(
        &mut self,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        time_secs: f32,
        sky_basis: SkyCamBasis,
        sky3d_view: Option<Sky3dView>,
        vm_view_proj: Option<Mat4>,
        submodel_draws: &[SubmodelDraw],
        model_draws: &[ModelDraw],
        viewmodel_draws: &[ModelDraw],
        bone_mats: &[[[f32; 4]; 4]],
        fx_verts: &[FxVertex],
        dlights: &[DynamicLight],
        bloom_strength: f32,
        instances: &[EntityInstance],
        hud_verts: &[HudVertex],
        egui_data: Option<&EguiDrawData<'_>>,
        viewport_rect: Option<[f32; 4]>,
        render_scene: bool,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        unsafe {
            let _ = self.device.device_wait_idle();
            let (w, h) = self.extent();
            let byte_len = (w as usize) * (h as usize) * 4;
            let readback = create_buffer(
                &self.device,
                &self.mem_props,
                byte_len as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                true,
            )?;

            if let Some(st) = self.bsp_tree.stage_for_pos(cam_pos) {
                if st < self.stages.len() {
                    self.last_stage = st;
                }
            }

            let fi = self.frame_idx;
            let frame = &self.frames[fi];
            self.device
                .wait_for_fences(std::slice::from_ref(&frame.in_flight), true, u64::MAX)
                .map_err(|e| format!("wait fence: {e}"))?;
            let (img_idx, _) = self
                .swapchain_loader
                .acquire_next_image(
                    self.swapchain,
                    u64::MAX,
                    frame.image_available,
                    vk::Fence::null(),
                )
                .map_err(|e| format!("acquire: {e}"))?;
            self.device
                .reset_fences(std::slice::from_ref(&frame.in_flight))
                .map_err(|e| e.to_string())?;

            let bone_count = bone_mats.len().min(MAX_BONE_MATRICES);
            if bone_count > 0 {
                std::ptr::copy_nonoverlapping(
                    bone_mats.as_ptr() as *const u8,
                    frame.bone_buf.mapped,
                    bone_count * size_of::<[[f32; 4]; 4]>(),
                );
            }
            let fx_count = fx_verts.len().min(MAX_FX_VERTS);
            if fx_count > 0 {
                std::ptr::copy_nonoverlapping(
                    fx_verts.as_ptr() as *const u8,
                    frame.fx_buf.mapped,
                    fx_count * size_of::<FxVertex>(),
                );
            }
            let inst_count = instances.len().min(MAX_ENTITY_INSTANCES);
            if inst_count > 0 {
                std::ptr::copy_nonoverlapping(
                    instances.as_ptr() as *const u8,
                    frame.inst_buf.mapped,
                    inst_count * size_of::<EntityInstance>(),
                );
            }
            let hud_count = hud_verts.len().min(MAX_HUD_VERTS);
            if hud_count > 0 {
                std::ptr::copy_nonoverlapping(
                    hud_verts.as_ptr() as *const u8,
                    frame.hud_buf.mapped,
                    hud_count * size_of::<HudVertex>(),
                );
            }

            let egui_calls = self.stage_egui_frame(fi, egui_data);
            let egui_screen = egui_data.map(|d| d.screen_size_points).unwrap_or([1.0, 1.0]);

            let cmd = frame.cmd;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| e.to_string())?;
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| e.to_string())?;

            let color_img = self.swapchain_images[img_idx as usize];
            let color_view = self.swapchain_views[img_idx as usize];
            self.record_render_commands(
                cmd,
                color_img,
                color_view,
                view_proj,
                cam_pos,
                time_secs,
                sky_basis,
                sky3d_view,
                vm_view_proj,
                submodel_draws,
                model_draws,
                viewmodel_draws,
                fx_count,
                dlights,
                bloom_strength,
                inst_count,
                hud_count,
                &egui_calls,
                egui_screen,
                viewport_rect,
                render_scene,
                Some(readback.buffer),
            );
            self.device.end_command_buffer(cmd).map_err(|e| e.to_string())?;

            let wait_sems = [frame.image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [frame.render_finished];
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            self.device
                .queue_submit(self.queue, &submit, frame.in_flight)
                .map_err(|e| e.to_string())?;
            self.device
                .wait_for_fences(std::slice::from_ref(&frame.in_flight), true, u64::MAX)
                .map_err(|e| e.to_string())?;

            let mut out = vec![0u8; byte_len];
            std::ptr::copy_nonoverlapping(readback.mapped, out.as_mut_ptr(), byte_len);
            if matches!(
                self.swapchain_format,
                vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
            ) {
                for px in out.chunks_exact_mut(4) {
                    px.swap(0, 2);
                }
            }
            destroy_buffer(&self.device, &readback);

            let swapchains = [self.swapchain];
            let indices = [img_idx];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);
            let _ = self.swapchain_loader.queue_present(self.queue, &present);
            self.frame_idx = (self.frame_idx + 1) % FRAMES_IN_FLIGHT;
            Ok((w, h, out))
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn record_render_commands(
        &self,
        cmd: vk::CommandBuffer,
        color_img: vk::Image,
        color_view: vk::ImageView,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        time_secs: f32,
        sky_basis: SkyCamBasis,
        sky3d_view: Option<Sky3dView>,
        vm_view_proj: Option<Mat4>,
        submodel_draws: &[SubmodelDraw],
        model_draws: &[ModelDraw],
        viewmodel_draws: &[ModelDraw],
        fx_count: usize,
        dlights: &[DynamicLight],
        bloom_strength: f32,
        inst_count: usize,
        hud_count: usize,
        egui_calls: &[EguiDrawCall],
        egui_screen: [f32; 2],
        viewport_rect: Option<[f32; 4]>,
        render_scene: bool,
        readback_dst: Option<vk::Buffer>,
    ) {
        unsafe {
            let fi = self.frame_idx;
            let frame = &self.frames[fi];

            // Update SceneUniforms slots inline before starting dynamic rendering:
            // [0..1024) = main camera + 16 dlights + 16 nearest cubemap probes
            // [1024..2048) = 16x 3D skybox
            // [2048..3072) = POV viewmodel + 16 dlights
            let near_probes = self.bsp_tree.nearest_cubemap_probes(cam_pos, 16);
            let cam_cubemap = self.bsp_tree.nearest_cubemap(cam_pos);
            let main_ubo = SceneUniforms::from_env(
                &self.bsp_env,
                cam_pos,
                view_proj,
                time_secs,
                dlights,
                &near_probes,
                cam_cubemap,
            );
            let main_bytes = std::slice::from_raw_parts(
                &main_ubo as *const SceneUniforms as *const u8,
                size_of::<SceneUniforms>(),
            );
            self.device
                .cmd_update_buffer(cmd, self.scene_ubo.buffer, 0, main_bytes);

            if let (Some(sc), Some(sv)) = (self.sky_camera.as_ref(), sky3d_view) {
                let sky_ubo =
                    SceneUniforms::for_sky3d(&self.bsp_env, sc, sv.cam_pos, sv.view_proj, time_secs);
                let sky_bytes = std::slice::from_raw_parts(
                    &sky_ubo as *const SceneUniforms as *const u8,
                    size_of::<SceneUniforms>(),
                );
                self.device
                    .cmd_update_buffer(cmd, self.scene_ubo.buffer, SCENE_UBO_STRIDE, sky_bytes);
            }

            if let Some(vm_vp) = vm_view_proj {
                let vm_ubo = SceneUniforms::from_env(
                    &self.bsp_env,
                    cam_pos,
                    vm_vp,
                    time_secs,
                    dlights,
                    &near_probes,
                    cam_cubemap,
                );
                let vm_bytes = std::slice::from_raw_parts(
                    &vm_ubo as *const SceneUniforms as *const u8,
                    size_of::<SceneUniforms>(),
                );
                self.device.cmd_update_buffer(
                    cmd,
                    self.scene_ubo.buffer,
                    SCENE_UBO_STRIDE * 2,
                    vm_bytes,
                );
            }

            let sw = self.swapchain_extent.width as i32;
            let sh = self.swapchain_extent.height as i32;
            let (vx, vy, vw, vh) = if let Some(r) = viewport_rect {
                let x0 = (r[0].round() as i32).clamp(0, sw);
                let y0 = (r[1].round() as i32).clamp(0, sh);
                let x1 = ((r[0] + r[2]).round() as i32).clamp(x0, sw);
                let y1 = ((r[1] + r[3]).round() as i32).clamp(y0, sh);
                (x0, y0, (x1 - x0) as u32, (y1 - y0) as u32)
            } else {
                (0, 0, self.swapchain_extent.width, self.swapchain_extent.height)
            };
            let draw_3d = render_scene && vw > 0 && vh > 0;

            let ubo_barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::UNIFORM_READ)
                .buffer(self.scene_ubo.buffer)
                .offset(0)
                .size(SCENE_UBO_STRIDE * 3)];

            if draw_3d {
                // =========================================================================
                // PASS 1: 4x MSAA Linear HDR 3D Scene + Hardware Resolve -> hdr_resolve_image
                // =========================================================================
                let mut hdr_barriers = Vec::with_capacity(3);
                if let Some(ref ms) = self.hdr_msaa_image {
                    hdr_barriers.push(image_barrier(
                        ms.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    ));
                }
                hdr_barriers.push(image_barrier(
                    self.hdr_resolve_image.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                ));
                hdr_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                        .src_access_mask(vk::AccessFlags2::NONE)
                        .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                        .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .image(self.depth_image.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                );
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .buffer_memory_barriers(&ubo_barrier)
                        .image_memory_barriers(&hdr_barriers),
                );

                let hdr_color_att = [if let Some(ref ms) = self.hdr_msaa_image {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(ms.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                        .resolve_image_view(self.hdr_resolve_image.view)
                        .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .clear_value(vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: [0.0055, 0.0072, 0.0108, 1.0],
                            },
                        })
                } else {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(self.hdr_resolve_image.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: [0.0055, 0.0072, 0.0108, 1.0],
                            },
                        })
                }];
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(self.depth_image.view)
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 0.0,
                            stencil: 0,
                        },
                    });
                let hdr_render_info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: vx, y: vy },
                        extent: vk::Extent2D {
                            width: vw,
                            height: vh,
                        },
                    })
                    .layer_count(1)
                    .color_attachments(&hdr_color_att)
                    .depth_attachment(&depth_att);

                self.device.cmd_begin_rendering(cmd, &hdr_render_info);

                {
                    let viewport = [vk::Viewport {
                        x: vx as f32,
                        y: vy as f32,
                        width: vw as f32,
                        height: vh as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }];
                    let scissor = [vk::Rect2D {
                        offset: vk::Offset2D { x: vx, y: vy },
                        extent: vk::Extent2D {
                            width: vw,
                            height: vh,
                        },
                    }];
                    self.device.cmd_set_viewport(cmd, 0, &viewport);
                    self.device.cmd_set_scissor(cmd, 0, &scissor);

                    let stage = self
                        .stages
                        .get(self.last_stage)
                        .or_else(|| self.stages.first())
                        .copied()
                        .unwrap_or_default();

                    let identity_m = [
                        [1.0f32, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ];

                    // 1. Seamless 2D TF2 skybox dome background (fills viewport before 3D skybox)
                    if self.world_index_count > 0 {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.sky_bg_pipeline,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.sky_bg_pipe_layout,
                            0,
                            std::slice::from_ref(&self.desc_set),
                            &[],
                        );
                        let bg_pc = SkyBgPush {
                            cam_fwd: [sky_basis.fwd[0], sky_basis.fwd[1], sky_basis.fwd[2], 0.0],
                            cam_right: [
                                sky_basis.right_scaled[0],
                                sky_basis.right_scaled[1],
                                sky_basis.right_scaled[2],
                                0.0,
                            ],
                            cam_up: [
                                sky_basis.up_scaled[0],
                                sky_basis.up_scaled[1],
                                sky_basis.up_scaled[2],
                                0.0,
                            ],
                        };
                        let bg_bytes = std::slice::from_raw_parts(
                            &bg_pc as *const SkyBgPush as *const u8,
                            size_of::<SkyBgPush>(),
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.sky_bg_pipe_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            bg_bytes,
                        );
                        self.device.cmd_draw(cmd, 3, 1, 0, 0);
                    }

                    // 2. Authentic 16x 3D Skybox (`sky_camera` mountains, pine trees, towers, ocean!)
                    let has_sky3d = !self.sky3d.opaque.is_empty()
                        || !self.sky3d.nocull.is_empty()
                        || !self.sky3d.translucent.is_empty();
                    if has_sky3d {
                        if let Some(sv) = sky3d_view {
                            let sky3d_pc = WorldPush {
                                view_proj: sv.view_proj.0,
                                model: identity_m,
                            };
                            let sky3d_bytes = std::slice::from_raw_parts(
                                &sky3d_pc as *const WorldPush as *const u8,
                                size_of::<WorldPush>(),
                            );
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[self.world_vb.buffer],
                                &[0],
                            );
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                self.world_ib.buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            if !self.sky3d.opaque.is_empty() || !self.sky3d.nocull.is_empty() {
                                self.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.world_pipeline,
                                );
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.world_pipe_layout,
                                    0,
                                    std::slice::from_ref(&self.sky3d_desc_set),
                                    &[],
                                );
                                self.device.cmd_push_constants(
                                    cmd,
                                    self.world_pipe_layout,
                                    vk::ShaderStageFlags::VERTEX,
                                    0,
                                    sky3d_bytes,
                                );
                                if !self.sky3d.opaque.is_empty() {
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        self.sky3d.opaque.index_count,
                                        1,
                                        self.sky3d.opaque.first_index,
                                        0,
                                        0,
                                    );
                                }
                                if !self.sky3d.nocull.is_empty() {
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        self.sky3d.nocull.index_count,
                                        1,
                                        self.sky3d.nocull.first_index,
                                        0,
                                        0,
                                    );
                                }
                            }
                            if !self.sky3d.overlays.is_empty() || !self.sky3d.translucent.is_empty() {
                                self.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.world_translucent_pipeline,
                                );
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.world_pipe_layout,
                                    0,
                                    std::slice::from_ref(&self.sky3d_desc_set),
                                    &[],
                                );
                                self.device.cmd_push_constants(
                                    cmd,
                                    self.world_pipe_layout,
                                    vk::ShaderStageFlags::VERTEX,
                                    0,
                                    sky3d_bytes,
                                );
                                if !self.sky3d.overlays.is_empty() {
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        self.sky3d.overlays.index_count,
                                        1,
                                        self.sky3d.overlays.first_index,
                                        0,
                                        0,
                                    );
                                }
                                if !self.sky3d.translucent.is_empty() {
                                    self.device.cmd_draw_indexed(
                                        cmd,
                                        self.sky3d.translucent.index_count,
                                        1,
                                        self.sky3d.translucent.first_index,
                                        0,
                                        0,
                                    );
                                }
                            }

                            // Clear ONLY depth back to 0.0 so the 2D + 3D skybox color remains intact!
                            let clear_att = [vk::ClearAttachment {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                color_attachment: 0,
                                clear_value: vk::ClearValue {
                                    depth_stencil: vk::ClearDepthStencilValue {
                                        depth: 0.0,
                                        stencil: 0,
                                    },
                                },
                            }];
                            let clear_rect = [vk::ClearRect {
                                rect: scissor[0],
                                base_array_layer: 0,
                                layer_count: 1,
                            }];
                            self.device
                                .cmd_clear_attachments(cmd, &clear_att, &clear_rect);
                        }
                    }

                    let pc = PushConstants {
                        view_proj: view_proj.0,
                        cam_pos: [cam_pos[0], cam_pos[1], cam_pos[2], 1.0],
                    };
                    let pc_bytes = std::slice::from_raw_parts(
                        &pc as *const PushConstants as *const u8,
                        size_of::<PushConstants>(),
                    );

                    // 3. SURF_SKY depth-only pre-occluder for active PVS stage (preserves 2D+3D skybox color
                    //    while blocking distant intra-stage rooms behind sky walls/roofs!)
                    if !stage.sky_geom.is_empty() {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.sky_geom_pipeline,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.sky_geom_pipe_layout,
                            0,
                            std::slice::from_ref(&self.desc_set),
                            &[],
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.sky_geom_pipe_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            pc_bytes,
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.sky_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.sky_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        self.device.cmd_draw_indexed(
                            cmd,
                            stage.sky_geom.index_count,
                            1,
                            stage.sky_geom.first_index,
                            0,
                            0,
                        );
                    }

                    let world_pc = WorldPush {
                        view_proj: view_proj.0,
                        model: identity_m,
                    };
                    let world_pc_bytes = std::slice::from_raw_parts(
                        &world_pc as *const WorldPush as *const u8,
                        size_of::<WorldPush>(),
                    );

                    // 4. Playable PVS stage opaque + $nocull world, displacements, & static props
                    if !stage.opaque.is_empty() || !stage.nocull.is_empty() || !submodel_draws.is_empty() {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.world_pipeline,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.world_pipe_layout,
                            0,
                            std::slice::from_ref(&self.desc_set),
                            &[],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.world_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.world_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.world_pipe_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            world_pc_bytes,
                        );
                        if !stage.opaque.is_empty() {
                            self.device.cmd_draw_indexed(
                                cmd,
                                stage.opaque.index_count,
                                1,
                                stage.opaque.first_index,
                                0,
                                0,
                            );
                        }
                        if !stage.nocull.is_empty() {
                            self.device.cmd_draw_indexed(
                                cmd,
                                stage.nocull.index_count,
                                1,
                                stage.nocull.first_index,
                                0,
                                0,
                            );
                        }
                        // 5. Dynamic BSP brush submodels (`*1`, `*2`, ... live moving doors/trains)
                        for sd in submodel_draws {
                            let Some(sm) = self.submodels.get(sd.model_idx) else {
                                continue;
                            };
                            if sm.opaque.is_empty() && sm.nocull.is_empty() {
                                continue;
                            }
                            let sm_pc = WorldPush {
                                view_proj: view_proj.0,
                                model: sd.model_mat,
                            };
                            let sm_bytes = std::slice::from_raw_parts(
                                &sm_pc as *const WorldPush as *const u8,
                                size_of::<WorldPush>(),
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                self.world_pipe_layout,
                                vk::ShaderStageFlags::VERTEX,
                                0,
                                sm_bytes,
                            );
                            if !sm.opaque.is_empty() {
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    sm.opaque.index_count,
                                    1,
                                    sm.opaque.first_index,
                                    0,
                                    0,
                                );
                            }
                            if !sm.nocull.is_empty() {
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    sm.nocull.index_count,
                                    1,
                                    sm.nocull.first_index,
                                    0,
                                    0,
                                );
                            }
                        }
                    }

                    // 6. GPU-skinned TF2 mercenaries, bone-merged weapons, buildings, payload cart,
                    //    live dynamic props, & oriented projectiles!
                    if !model_draws.is_empty() {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.model_pipeline,
                        );
                        let sets = [self.desc_set, self.char_desc_sets[fi]];
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.model_pipe_layout,
                            0,
                            &sets,
                            &[],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.char_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.char_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        for md in model_draws {
                            if md.slice.index_count == 0 {
                                continue;
                            }
                            let ent_pos = [md.model_mat[3][0], md.model_mat[3][1], md.model_mat[3][2]];
                            let mp = ModelPush {
                                model: md.model_mat,
                                tint_uber: [md.tint[0], md.tint[1], md.tint[2], md.uber_glow],
                                amb_top_sun: [md.amb_top[0], md.amb_top[1], md.amb_top[2], md.sun_vis],
                                amb_bot_pad: [md.amb_bot[0], md.amb_bot[1], md.amb_bot[2], 0.0],
                                bone_offset: md.bone_offset,
                                cubemap_id: self.bsp_tree.nearest_cubemap(ent_pos),
                                _pad: [0; 2],
                            };
                            let mp_bytes = std::slice::from_raw_parts(
                                &mp as *const ModelPush as *const u8,
                                size_of::<ModelPush>(),
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                self.model_pipe_layout,
                                vk::ShaderStageFlags::VERTEX,
                                0,
                                mp_bytes,
                            );
                            self.device.cmd_draw_indexed(
                                cmd,
                                md.slice.index_count,
                                1,
                                md.slice.first_index,
                                0,
                                0,
                            );
                        }
                    }

                    // 7. Map overlays (arrows, point signs, RED/BLU logos) & translucent/glass/water pass!
                    let has_sub_trans = submodel_draws.iter().any(|sd| {
                        self.submodels
                            .get(sd.model_idx)
                            .map(|sm| !sm.translucent.is_empty())
                            .unwrap_or(false)
                    });
                    if !stage.overlays.is_empty() || !stage.translucent.is_empty() || has_sub_trans {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.world_translucent_pipeline,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.world_pipe_layout,
                            0,
                            std::slice::from_ref(&self.desc_set),
                            &[],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.world_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.world_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.world_pipe_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            world_pc_bytes,
                        );
                        if !stage.overlays.is_empty() {
                            self.device.cmd_draw_indexed(
                                cmd,
                                stage.overlays.index_count,
                                1,
                                stage.overlays.first_index,
                                0,
                                0,
                            );
                        }
                        if !stage.translucent.is_empty() {
                            self.device.cmd_draw_indexed(
                                cmd,
                                stage.translucent.index_count,
                                1,
                                stage.translucent.first_index,
                                0,
                                0,
                            );
                        }
                        if has_sub_trans {
                            for sd in submodel_draws {
                                let Some(sm) = self.submodels.get(sd.model_idx) else {
                                    continue;
                                };
                                if sm.translucent.is_empty() {
                                    continue;
                                }
                                let sm_pc = WorldPush {
                                    view_proj: view_proj.0,
                                    model: sd.model_mat,
                                };
                                let sm_bytes = std::slice::from_raw_parts(
                                    &sm_pc as *const WorldPush as *const u8,
                                    size_of::<WorldPush>(),
                                );
                                self.device.cmd_push_constants(
                                    cmd,
                                    self.world_pipe_layout,
                                    vk::ShaderStageFlags::VERTEX,
                                    0,
                                    sm_bytes,
                                );
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    sm.translucent.index_count,
                                    1,
                                    sm.translucent.first_index,
                                    0,
                                    0,
                                );
                            }
                        }
                    }

                    // 8. Real-time TF2 Combat FX pass (Medigun beams, rocket trails, crit sparks, explosions, tracers!)
                    if fx_count > 0 {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.fx_pipeline,
                        );
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.fx_pipe_layout,
                            0,
                            std::slice::from_ref(&self.desc_set),
                            &[],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[frame.fx_buf.buffer], &[0]);
                        self.device.cmd_draw(cmd, fx_count as u32, 1, 0, 0);
                    }

                    // 9. Instanced boxes / player aim sightlines / fallback projectiles
                    if inst_count > 0 {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.entity_pipeline,
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.entity_pipe_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            pc_bytes,
                        );
                        self.device.cmd_bind_vertex_buffers(
                            cmd,
                            0,
                            &[self.box_vb.buffer, frame.inst_buf.buffer],
                            &[0, 0],
                        );
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.box_ib.buffer,
                            0,
                            vk::IndexType::UINT16,
                        );
                        self.device
                            .cmd_draw_indexed(cmd, 36, inst_count as u32, 0, 0, 0);
                    }

                    // 10. First-person POV Viewmodel pass (`c_arms` + bone-merged active weapon with VM FOV!)
                    //     Clears ONLY depth so arms/gun never clip through nearby walls — exact Source behavior!
                    if !viewmodel_draws.is_empty() && vm_view_proj.is_some() {
                        let clear_att = [vk::ClearAttachment {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            color_attachment: 0,
                            clear_value: vk::ClearValue {
                                depth_stencil: vk::ClearDepthStencilValue {
                                    depth: 0.0,
                                    stencil: 0,
                                },
                            },
                        }];
                        let clear_rect = [vk::ClearRect {
                            rect: scissor[0],
                            base_array_layer: 0,
                            layer_count: 1,
                        }];
                        self.device
                            .cmd_clear_attachments(cmd, &clear_att, &clear_rect);

                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.model_pipeline,
                        );
                        let sets = [self.vm_desc_set, self.char_desc_sets[fi]];
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.model_pipe_layout,
                            0,
                            &sets,
                            &[],
                        );
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.char_vb.buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.char_ib.buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        for md in viewmodel_draws {
                            if md.slice.index_count == 0 {
                                continue;
                            }
                            let mp = ModelPush {
                                model: md.model_mat,
                                tint_uber: [md.tint[0], md.tint[1], md.tint[2], md.uber_glow],
                                amb_top_sun: [
                                    md.amb_top[0],
                                    md.amb_top[1],
                                    md.amb_top[2],
                                    md.sun_vis,
                                ],
                                amb_bot_pad: [md.amb_bot[0], md.amb_bot[1], md.amb_bot[2], 0.0],
                                bone_offset: md.bone_offset,
                                cubemap_id: cam_cubemap,
                                _pad: [0; 2],
                            };
                            let mp_bytes = std::slice::from_raw_parts(
                                &mp as *const ModelPush as *const u8,
                                size_of::<ModelPush>(),
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                self.model_pipe_layout,
                                vk::ShaderStageFlags::VERTEX,
                                0,
                                mp_bytes,
                            );
                            self.device.cmd_draw_indexed(
                                cmd,
                                md.slice.index_count,
                                1,
                                md.slice.first_index,
                                0,
                                0,
                            );
                        }
                    }
                }
                self.device.cmd_end_rendering(cmd);

                // Transition resolved linear HDR image for bloom + final tonemap composite
                let hdr_to_read = [image_barrier(
                    self.hdr_resolve_image.image,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&hdr_to_read),
                );

                // =========================================================================
                // PASS 2: Quarter-Res Separable HDR Bloom (`mat_hdr_level 2`)
                // =========================================================================
                if bloom_strength > 0.001 {
                    let bw = self.bloom_extent.width;
                    let bh = self.bloom_extent.height;
                    let b_vp = [vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: bw as f32,
                        height: bh as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }];
                    let b_sc = [vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: self.bloom_extent,
                    }];
                    let inv_sw = 1.0 / (self.swapchain_extent.width.max(1) as f32);
                    let inv_sh = 1.0 / (self.swapchain_extent.height.max(1) as f32);
                    let uv_bounds = [
                        vx as f32 * inv_sw,
                        vy as f32 * inv_sh,
                        (vx as u32 + vw) as f32 * inv_sw,
                        (vy as u32 + vh) as f32 * inv_sh,
                    ];

                    // 2a. Bright-extract downsample -> bloom_a
                    let ba_to_att = [image_barrier(
                        self.bloom_a_image.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    )];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&ba_to_att),
                    );
                    let ba_att = [vk::RenderingAttachmentInfo::default()
                        .image_view(self.bloom_a_image.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .store_op(vk::AttachmentStoreOp::STORE)];
                    let ba_info = vk::RenderingInfo::default()
                        .render_area(b_sc[0])
                        .layer_count(1)
                        .color_attachments(&ba_att);
                    self.device.cmd_begin_rendering(cmd, &ba_info);
                    self.device.cmd_set_viewport(cmd, 0, &b_vp);
                    self.device.cmd_set_scissor(cmd, 0, &b_sc);
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.bloom_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.post_pipe_layout,
                        0,
                        std::slice::from_ref(&self.post_ds_extract),
                        &[],
                    );
                    let pc_ext = PostPush {
                        uv_bounds,
                        params: [0.0, 1.42, inv_sw, inv_sh],
                    };
                    self.device.cmd_push_constants(
                        cmd,
                        self.post_pipe_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        std::slice::from_raw_parts(
                            &pc_ext as *const PostPush as *const u8,
                            size_of::<PostPush>(),
                        ),
                    );
                    self.device.cmd_draw(cmd, 3, 1, 0, 0);
                    self.device.cmd_end_rendering(cmd);

                    // 2b. Horizontal Gaussian blur (bloom_a -> bloom_b)
                    let h_barriers = [
                        image_barrier(
                            self.bloom_a_image.image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                            vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        ),
                        image_barrier(
                            self.bloom_b_image.image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::NONE,
                            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                        ),
                    ];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&h_barriers),
                    );
                    let bb_att = [vk::RenderingAttachmentInfo::default()
                        .image_view(self.bloom_b_image.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .store_op(vk::AttachmentStoreOp::STORE)];
                    let bb_info = vk::RenderingInfo::default()
                        .render_area(b_sc[0])
                        .layer_count(1)
                        .color_attachments(&bb_att);
                    self.device.cmd_begin_rendering(cmd, &bb_info);
                    self.device.cmd_set_viewport(cmd, 0, &b_vp);
                    self.device.cmd_set_scissor(cmd, 0, &b_sc);
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.bloom_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.post_pipe_layout,
                        0,
                        std::slice::from_ref(&self.post_ds_blur_h),
                        &[],
                    );
                    let pc_bh = PostPush {
                        uv_bounds,
                        params: [1.0, 0.0, 1.0 / (bw.max(1) as f32), 1.0 / (bh.max(1) as f32)],
                    };
                    self.device.cmd_push_constants(
                        cmd,
                        self.post_pipe_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        std::slice::from_raw_parts(
                            &pc_bh as *const PostPush as *const u8,
                            size_of::<PostPush>(),
                        ),
                    );
                    self.device.cmd_draw(cmd, 3, 1, 0, 0);
                    self.device.cmd_end_rendering(cmd);

                    // 2c. Vertical Gaussian blur (bloom_b -> bloom_a)
                    let v_barriers = [
                        image_barrier(
                            self.bloom_b_image.image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                            vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        ),
                        image_barrier(
                            self.bloom_a_image.image,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                        ),
                    ];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&v_barriers),
                    );
                    self.device.cmd_begin_rendering(cmd, &ba_info);
                    self.device.cmd_set_viewport(cmd, 0, &b_vp);
                    self.device.cmd_set_scissor(cmd, 0, &b_sc);
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.bloom_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.post_pipe_layout,
                        0,
                        std::slice::from_ref(&self.post_ds_blur_v),
                        &[],
                    );
                    let pc_bv = PostPush {
                        uv_bounds,
                        params: [2.0, 0.0, 1.0 / (bw.max(1) as f32), 1.0 / (bh.max(1) as f32)],
                    };
                    self.device.cmd_push_constants(
                        cmd,
                        self.post_pipe_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        std::slice::from_raw_parts(
                            &pc_bv as *const PostPush as *const u8,
                            size_of::<PostPush>(),
                        ),
                    );
                    self.device.cmd_draw(cmd, 3, 1, 0, 0);
                    self.device.cmd_end_rendering(cmd);

                    let ba_to_read = [image_barrier(
                        self.bloom_a_image.image,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    )];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&ba_to_read),
                    );
                }
            }

            // =========================================================================
            // PASS 3: Final Swapchain Composite (Source HDR Tonemap + Bloom) + Crisp egui UI
            // =========================================================================
            let barrier_to_color = [image_barrier(
                color_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            )];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barrier_to_color),
            );

            let color_att = [vk::RenderingAttachmentInfo::default()
                .image_view(color_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0055, 0.0072, 0.0108, 1.0],
                    },
                })];
            let swap_render_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.swapchain_extent,
                })
                .layer_count(1)
                .color_attachments(&color_att);

            self.device.cmd_begin_rendering(cmd, &swap_render_info);

            if draw_3d {
                let comp_vp = [vk::Viewport {
                    x: vx as f32,
                    y: vy as f32,
                    width: vw as f32,
                    height: vh as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                let comp_sc = [vk::Rect2D {
                    offset: vk::Offset2D { x: vx, y: vy },
                    extent: vk::Extent2D {
                        width: vw,
                        height: vh,
                    },
                }];
                let inv_sw = 1.0 / (self.swapchain_extent.width.max(1) as f32);
                let inv_sh = 1.0 / (self.swapchain_extent.height.max(1) as f32);
                let uv_bounds = [
                    vx as f32 * inv_sw,
                    vy as f32 * inv_sh,
                    (vx as u32 + vw) as f32 * inv_sw,
                    (vy as u32 + vh) as f32 * inv_sh,
                ];
                self.device.cmd_set_viewport(cmd, 0, &comp_vp);
                self.device.cmd_set_scissor(cmd, 0, &comp_sc);
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.composite_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.post_pipe_layout,
                    0,
                    std::slice::from_ref(&self.post_ds_composite),
                    &[],
                );
                let eff_bloom = bloom_strength * (self.bsp_env.tonemap_bloom_scale * 1.4).clamp(0.15, 2.0);
                let pc_comp = PostPush {
                    uv_bounds,
                    params: [
                        eff_bloom,
                        self.bsp_env.tonemap_exposure,
                        self.bsp_env.color_lut_weight,
                        0.0,
                    ],
                };
                self.device.cmd_push_constants(
                    cmd,
                    self.post_pipe_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    std::slice::from_raw_parts(
                        &pc_comp as *const PostPush as *const u8,
                        size_of::<PostPush>(),
                    ),
                );
                self.device.cmd_draw(cmd, 3, 1, 0, 0);

                if hud_count > 0 {
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.hud_pipeline,
                    );
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[frame.hud_buf.buffer], &[0]);
                    self.device.cmd_draw(cmd, hud_count as u32, 1, 0, 0);
                }
            }

            if !egui_calls.is_empty() {
                let full_vp = [vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: self.swapchain_extent.width as f32,
                    height: self.swapchain_extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                self.device.cmd_set_viewport(cmd, 0, &full_vp);
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.egui_pipeline);
                let screen_bytes = std::slice::from_raw_parts(
                    egui_screen.as_ptr() as *const u8,
                    size_of::<[f32; 2]>(),
                );
                self.device.cmd_push_constants(
                    cmd,
                    self.egui_pipe_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    screen_bytes,
                );
                self.device
                    .cmd_bind_vertex_buffers(cmd, 0, &[frame.egui_vb.buffer], &[0]);
                self.device
                    .cmd_bind_index_buffer(cmd, frame.egui_ib.buffer, 0, vk::IndexType::UINT32);
                let mut bound_tex: Option<egui::TextureId> = None;
                for call in egui_calls {
                    let Some(tex) = self.egui_textures.get(&call.texture_id) else {
                        continue;
                    };
                    if bound_tex != Some(call.texture_id) {
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.egui_pipe_layout,
                            0,
                            std::slice::from_ref(&tex.desc_set),
                            &[],
                        );
                        bound_tex = Some(call.texture_id);
                    }
                    self.device.cmd_set_scissor(cmd, 0, &[call.clip_rect]);
                    self.device.cmd_draw_indexed(
                        cmd,
                        call.index_count,
                        1,
                        call.first_index,
                        call.vertex_offset,
                        0,
                    );
                }
            }

            self.device.cmd_end_rendering(cmd);

            if let Some(dst_buf) = readback_dst {
                let to_src = [image_barrier(
                    color_img,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_src),
                );
                let reg = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: self.swapchain_extent.width,
                        height: self.swapchain_extent.height,
                        depth: 1,
                    })];
                self.device.cmd_copy_image_to_buffer(
                    cmd,
                    color_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    &reg,
                );
                let to_present = [image_barrier(
                    color_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_present),
                );
            } else {
                let barrier_to_present = [image_barrier(
                    color_img,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                )];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barrier_to_present),
                );
            }
        }
    }

    /// Render a single frame (2D+3D skybox + active PVS stage + GPU-skinned TF2 models +
    /// overlays/water + combat FX + first-person POV viewmodel + egui).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_frame(
        &mut self,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        time_secs: f32,
        sky_basis: SkyCamBasis,
        sky3d_view: Option<Sky3dView>,
        vm_view_proj: Option<Mat4>,
        submodel_draws: &[SubmodelDraw],
        model_draws: &[ModelDraw],
        viewmodel_draws: &[ModelDraw],
        bone_mats: &[[[f32; 4]; 4]],
        fx_verts: &[FxVertex],
        dlights: &[DynamicLight],
        bloom_strength: f32,
        instances: &[EntityInstance],
        hud_verts: &[HudVertex],
        egui_data: Option<&EguiDrawData<'_>>,
        viewport_rect: Option<[f32; 4]>,
        render_scene: bool,
    ) -> Result<(), String> {
        unsafe {
            if let Some(st) = self.bsp_tree.stage_for_pos(cam_pos) {
                if st < self.stages.len() {
                    self.last_stage = st;
                }
            }

            let fi = self.frame_idx;
            let frame = &self.frames[fi];

            self.device
                .wait_for_fences(std::slice::from_ref(&frame.in_flight), true, u64::MAX)
                .map_err(|e| format!("wait fence: {e}"))?;

            let acquire = self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                frame.image_available,
                vk::Fence::null(),
            );
            let img_idx = match acquire {
                Ok((idx, _)) => idx,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    let (w, h) = self.extent();
                    self.recreate_swapchain(w, h)?;
                    return Ok(());
                }
                Err(e) => return Err(format!("acquire_next_image: {e}")),
            };

            self.device
                .reset_fences(std::slice::from_ref(&frame.in_flight))
                .map_err(|e| format!("reset fence: {e}"))?;

            let bone_count = bone_mats.len().min(MAX_BONE_MATRICES);
            if bone_count > 0 {
                std::ptr::copy_nonoverlapping(
                    bone_mats.as_ptr() as *const u8,
                    frame.bone_buf.mapped,
                    bone_count * size_of::<[[f32; 4]; 4]>(),
                );
            }
            let fx_count = fx_verts.len().min(MAX_FX_VERTS);
            if fx_count > 0 {
                std::ptr::copy_nonoverlapping(
                    fx_verts.as_ptr() as *const u8,
                    frame.fx_buf.mapped,
                    fx_count * size_of::<FxVertex>(),
                );
            }
            let inst_count = instances.len().min(MAX_ENTITY_INSTANCES);
            if inst_count > 0 {
                std::ptr::copy_nonoverlapping(
                    instances.as_ptr() as *const u8,
                    frame.inst_buf.mapped,
                    inst_count * size_of::<EntityInstance>(),
                );
            }
            let hud_count = hud_verts.len().min(MAX_HUD_VERTS);
            if hud_count > 0 {
                std::ptr::copy_nonoverlapping(
                    hud_verts.as_ptr() as *const u8,
                    frame.hud_buf.mapped,
                    hud_count * size_of::<HudVertex>(),
                );
            }
            let egui_calls = self.stage_egui_frame(fi, egui_data);
            let egui_screen = egui_data.map(|d| d.screen_size_points).unwrap_or([1.0, 1.0]);

            let cmd = frame.cmd;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset cmd: {e}"))?;
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin cmd: {e}"))?;

            let color_img = self.swapchain_images[img_idx as usize];
            let color_view = self.swapchain_views[img_idx as usize];
            self.record_render_commands(
                cmd,
                color_img,
                color_view,
                view_proj,
                cam_pos,
                time_secs,
                sky_basis,
                sky3d_view,
                vm_view_proj,
                submodel_draws,
                model_draws,
                viewmodel_draws,
                fx_count,
                dlights,
                bloom_strength,
                inst_count,
                hud_count,
                &egui_calls,
                egui_screen,
                viewport_rect,
                render_scene,
                None,
            );

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end cmd: {e}"))?;

            let wait_sems = [frame.image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [frame.render_finished];
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            self.device
                .queue_submit(self.queue, &submit, frame.in_flight)
                .map_err(|e| format!("queue_submit: {e}"))?;

            let swapchains = [self.swapchain];
            let indices = [img_idx];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);

            match self.swapchain_loader.queue_present(self.queue, &present) {
                Ok(false) => {}
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    let (w, h) = self.extent();
                    self.recreate_swapchain(w, h)?;
                }
                Err(e) => return Err(format!("queue_present: {e}")),
            }

            self.frame_idx = (self.frame_idx + 1) % FRAMES_IN_FLIGHT;
            Ok(())
        }
    }
}

impl Drop for VkRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for f in &self.frames {
                self.device.destroy_semaphore(f.image_available, None);
                self.device.destroy_semaphore(f.render_finished, None);
                self.device.destroy_fence(f.in_flight, None);
                destroy_buffer(&self.device, &f.inst_buf);
                destroy_buffer(&self.device, &f.hud_buf);
                destroy_buffer(&self.device, &f.bone_buf);
                destroy_buffer(&self.device, &f.fx_buf);
                destroy_buffer(&self.device, &f.egui_vb);
                destroy_buffer(&self.device, &f.egui_ib);
            }
            for tex in self.egui_textures.values() {
                destroy_image(&self.device, &tex.img);
            }
            self.device.destroy_pipeline(self.egui_pipeline, None);
            self.device.destroy_pipeline_layout(self.egui_pipe_layout, None);
            self.device.destroy_descriptor_pool(self.egui_desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.egui_desc_layout, None);
            self.device.destroy_pipeline(self.world_pipeline, None);
            self.device.destroy_pipeline(self.world_translucent_pipeline, None);
            self.device.destroy_pipeline_layout(self.world_pipe_layout, None);
            self.device.destroy_pipeline(self.sky_geom_pipeline, None);
            self.device.destroy_pipeline_layout(self.sky_geom_pipe_layout, None);
            self.device.destroy_pipeline(self.sky_bg_pipeline, None);
            self.device.destroy_pipeline_layout(self.sky_bg_pipe_layout, None);
            self.device.destroy_pipeline(self.model_pipeline, None);
            self.device.destroy_pipeline_layout(self.model_pipe_layout, None);
            self.device.destroy_pipeline(self.fx_pipeline, None);
            self.device.destroy_pipeline_layout(self.fx_pipe_layout, None);
            self.device.destroy_pipeline(self.entity_pipeline, None);
            self.device.destroy_pipeline_layout(self.entity_pipe_layout, None);
            self.device.destroy_pipeline(self.hud_pipeline, None);
            self.device.destroy_pipeline_layout(self.hud_pipe_layout, None);
            self.device.destroy_pipeline(self.bloom_pipeline, None);
            self.device.destroy_pipeline(self.composite_pipeline, None);
            self.device.destroy_pipeline_layout(self.post_pipe_layout, None);
            self.device.destroy_descriptor_pool(self.post_desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.post_desc_layout, None);
            if let Some(ref ms) = self.hdr_msaa_image {
                destroy_image(&self.device, ms);
            }
            destroy_image(&self.device, &self.hdr_resolve_image);
            destroy_image(&self.device, &self.bloom_a_image);
            destroy_image(&self.device, &self.bloom_b_image);
            self.device.destroy_descriptor_pool(self.char_desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.char_desc_layout, None);
            for t in &self.char_textures {
                destroy_image(&self.device, t);
            }
            destroy_buffer(&self.device, &self.char_vb);
            destroy_buffer(&self.device, &self.char_ib);
            destroy_buffer(&self.device, &self.char_mat_buf);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.desc_layout, None);
            self.device.destroy_sampler(self.world_sampler, None);
            self.device.destroy_sampler(self.lm_sampler, None);
            destroy_image(&self.device, &self.lightmap_img);
            destroy_image(&self.device, &self.color_lut_img);
            for t in &self.world_textures {
                destroy_image(&self.device, t);
            }
            for cm in &self.world_cubemaps {
                destroy_image(&self.device, cm);
            }
            destroy_buffer(&self.device, &self.world_vb);
            destroy_buffer(&self.device, &self.world_ib);
            destroy_buffer(&self.device, &self.sky_vb);
            destroy_buffer(&self.device, &self.sky_ib);
            destroy_buffer(&self.device, &self.scene_ubo);
            destroy_buffer(&self.device, &self.box_vb);
            destroy_buffer(&self.device, &self.box_ib);
            destroy_image(&self.device, &self.depth_image);
            for &v in &self.swapchain_views {
                self.device.destroy_image_view(v, None);
            }
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

unsafe fn create_swapchain(
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    phys_device: vk::PhysicalDevice,
    device: &ash::Device,
    surface: vk::SurfaceKHR,
    width: u32,
    height: u32,
    vsync: bool,
    old_swapchain: vk::SwapchainKHR,
) -> Result<(vk::SwapchainKHR, vk::Format, vk::Extent2D, Vec<vk::Image>, Vec<vk::ImageView>), String> {
    unsafe {
        let caps = surface_loader
            .get_physical_device_surface_capabilities(phys_device, surface)
            .map_err(|e| format!("surface caps: {e}"))?;
        let formats = surface_loader
            .get_physical_device_surface_formats(phys_device, surface)
            .map_err(|e| format!("surface formats: {e}"))?;
        let modes = surface_loader
            .get_physical_device_surface_present_modes(phys_device, surface)
            .map_err(|e| format!("present modes: {e}"))?;

        let surf_fmt = formats
            .iter()
            .copied()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_SRGB
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| {
                formats
                    .iter()
                    .copied()
                    .find(|f| f.format == vk::Format::R8G8B8A8_SRGB)
            })
            .unwrap_or(formats[0]);

        let present_mode = if vsync {
            vk::PresentModeKHR::FIFO
        } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        };

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let mut img_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 {
            img_count = img_count.min(caps.max_image_count);
        }

        let mut img_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            img_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }

        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(img_count)
            .image_format(surf_fmt.format)
            .image_color_space(surf_fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(img_usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let swapchain = swapchain_loader
            .create_swapchain(&sc_info, None)
            .map_err(|e| format!("create_swapchain: {e}"))?;
        let images = swapchain_loader
            .get_swapchain_images(swapchain)
            .map_err(|e| format!("get_swapchain_images: {e}"))?;

        let mut views = Vec::with_capacity(images.len());
        for &img in &images {
            let view = device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(surf_fmt.format)
                        .subresource_range(color_subresource()),
                    None,
                )
                .map_err(|e| format!("swapchain image view: {e}"))?;
            views.push(view);
        }

        Ok((swapchain, surf_fmt.format, extent, images, views))
    }
}

unsafe fn create_depth_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
    samples: vk::SampleCountFlags,
) -> Result<GpuImage, String> {
    unsafe {
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(samples)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("depth image: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type = find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("depth alloc: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::D32_SFLOAT)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .map_err(|e| format!("depth view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_color_target_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
) -> Result<GpuImage, String> {
    unsafe {
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: extent.width.max(1),
                        height: extent.height.max(1),
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(samples)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("color target image: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("color target alloc: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_subresource()),
                None,
            )
            .map_err(|e| format!("color target view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_hdr_targets(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
    samples: vk::SampleCountFlags,
) -> Result<(Option<GpuImage>, GpuImage, GpuImage, GpuImage, vk::Extent2D), String> {
    unsafe {
        let hdr_msaa = if samples != vk::SampleCountFlags::TYPE_1 {
            Some(create_color_target_image(
                device,
                mem_props,
                extent,
                HDR_FORMAT,
                samples,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
            )?)
        } else {
            None
        };
        let hdr_resolve = create_color_target_image(
            device,
            mem_props,
            extent,
            HDR_FORMAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        )?;
        let bloom_extent = vk::Extent2D {
            width: (extent.width / 4).max(1),
            height: (extent.height / 4).max(1),
        };
        let bloom_a = create_color_target_image(
            device,
            mem_props,
            bloom_extent,
            HDR_FORMAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        )?;
        let bloom_b = create_color_target_image(
            device,
            mem_props,
            bloom_extent,
            HDR_FORMAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        )?;
        Ok((hdr_msaa, hdr_resolve, bloom_a, bloom_b, bloom_extent))
    }
}

unsafe fn update_post_descriptors(
    device: &ash::Device,
    sampler: vk::Sampler,
    hdr_resolve: &GpuImage,
    bloom_a: &GpuImage,
    bloom_b: &GpuImage,
    color_lut: &GpuImage,
    sets: [vk::DescriptorSet; 4],
) {
    unsafe {
        let img_hdr = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(hdr_resolve.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let img_ba = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(bloom_a.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let img_bb = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(bloom_b.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let img_lut = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(color_lut.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let pairs: [(vk::DescriptorSet, &[vk::DescriptorImageInfo], &[vk::DescriptorImageInfo]); 4] = [
            (sets[0], &img_hdr, &img_hdr), // extract
            (sets[1], &img_ba, &img_ba),   // blur H
            (sets[2], &img_bb, &img_bb),   // blur V
            (sets[3], &img_hdr, &img_ba),  // composite (hdr + bloom_a + 3D color LUT)
        ];
        for (ds, i0, i1) in pairs {
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(i0),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(i1),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_lut),
            ];
            device.update_descriptor_sets(&writes, &[]);
        }
    }
}

unsafe fn create_post_pipelines(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    swapchain_format: vk::Format,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/post.vert.spv")))?;
        let bloom_frag =
            load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/bloom.frag.spv")))?;
        let comp_frag =
            load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/composite.frag.spv")))?;
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: size_of::<PostPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("post pipe layout: {e}"))?;
        let bloom_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            bloom_frag,
            &[],
            &[],
            HDR_FORMAT,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        let comp_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            comp_frag,
            &[],
            &[],
            swapchain_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(bloom_frag, None);
        device.destroy_shader_module(comp_frag, None);
        Ok((layout, bloom_pipe, comp_pipe))
    }
}

fn gpu_tex_vk_format(fmt: GpuTexFormat) -> vk::Format {
    match fmt {
        GpuTexFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        GpuTexFormat::Bc1RgbaSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
        GpuTexFormat::Bc2Srgb => vk::Format::BC2_SRGB_BLOCK,
        GpuTexFormat::Bc3Srgb => vk::Format::BC3_SRGB_BLOCK,
        GpuTexFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        GpuTexFormat::Bc1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
        GpuTexFormat::Bc2Unorm => vk::Format::BC2_UNORM_BLOCK,
        GpuTexFormat::Bc3Unorm => vk::Format::BC3_UNORM_BLOCK,
        GpuTexFormat::Rgba16Sfloat => vk::Format::R16G16B16A16_SFLOAT,
    }
}

fn identity_lut3d_rgba() -> Vec<u8> {
    let mut out = Vec::with_capacity(32 * 32 * 32 * 4);
    for b in 0..32u32 {
        let bv = (b * 255 / 31) as u8;
        for g in 0..32u32 {
            let gv = (g * 255 / 31) as u8;
            for r in 0..32u32 {
                let rv = (r * 255 / 31) as u8;
                out.extend_from_slice(&[rv, gv, bv, 255]);
            }
        }
    }
    out
}

unsafe fn upload_all_textures(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    bsp: &BspWorld,
) -> Result<(GpuImage, Vec<GpuImage>, Vec<GpuImage>, GpuImage), String> {
    unsafe {
        let align16 = |v: u64| (v + 15) & !15;
        let lm_bytes = as_bytes(&bsp.lightmap_rgba16f);
        let fallback_lut;
        let lut_bytes: &[u8] = if let Some(ref lut) = bsp.color_lut_rgba {
            lut.as_slice()
        } else {
            fallback_lut = identity_lut3d_rgba();
            &fallback_lut
        };

        let mut total_staging = align16(lm_bytes.len() as u64) + align16(lut_bytes.len() as u64);
        for t in &bsp.textures {
            total_staging += align16(t.data.len() as u64);
        }
        for cm in &bsp.cubemaps {
            total_staging += align16(cm.data.len() as u64);
        }

        let staging = create_buffer(
            device,
            mem_props,
            total_staging.max(256),
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )?;

        let mut offset = 0u64;

        // 1. Stage linear HDR `R16G16B16A16_SFLOAT` lightmap atlas
        let lm_off = offset;
        std::ptr::copy_nonoverlapping(
            lm_bytes.as_ptr(),
            staging.mapped.add(lm_off as usize),
            lm_bytes.len(),
        );
        offset += align16(lm_bytes.len() as u64);
        let lm_img = create_sampled_image_mips(
            device,
            mem_props,
            bsp.lightmap_width,
            bsp.lightmap_height,
            1,
            vk::Format::R16G16B16A16_SFLOAT,
        )?;

        // 2. Stage 32x32x32 3D Color Correction LUT
        let lut_off = offset;
        std::ptr::copy_nonoverlapping(
            lut_bytes.as_ptr(),
            staging.mapped.add(lut_off as usize),
            lut_bytes.len(),
        );
        offset += align16(lut_bytes.len() as u64);
        let lut_img = create_lut3d_image(device, mem_props, 32)?;

        // 3. Stage all bindless 2D world textures with full pre-baked VTF mipmap chains!
        let mut tex_imgs = Vec::with_capacity(bsp.textures.len());
        let mut tex_copies: Vec<(vk::Image, u32, Vec<vk::BufferImageCopy>)> =
            Vec::with_capacity(bsp.textures.len());
        for t in &bsp.textures {
            let vk_fmt = gpu_tex_vk_format(t.format);
            let mip_cnt = (t.mips.len() as u32).max(1);
            let img = create_sampled_image_mips(device, mem_props, t.width, t.height, mip_cnt, vk_fmt)?;
            std::ptr::copy_nonoverlapping(
                t.data.as_ptr(),
                staging.mapped.add(offset as usize),
                t.data.len(),
            );
            let regions: Vec<vk::BufferImageCopy> = t
                .mips
                .iter()
                .enumerate()
                .map(|(lvl, m)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset + m.offset as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl as u32,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: m.width,
                            height: m.height,
                            depth: 1,
                        })
                })
                .collect();
            tex_copies.push((img.image, mip_cnt, regions));
            offset += align16(t.data.len() as u64);
            tex_imgs.push(img);
        }

        // 4. Stage all baked BSP `env_cubemap` 6-face cubemaps with full mipmap chains!
        let mut cube_imgs = Vec::with_capacity(bsp.cubemaps.len());
        let mut cube_copies: Vec<(vk::Image, u32, Vec<vk::BufferImageCopy>)> =
            Vec::with_capacity(bsp.cubemaps.len());
        for cm in &bsp.cubemaps {
            let vk_fmt = gpu_tex_vk_format(cm.format);
            let mip_cnt = (cm.mips.len() as u32).max(1);
            let img = create_cubemap_image(device, mem_props, cm.size, mip_cnt, vk_fmt)?;
            std::ptr::copy_nonoverlapping(
                cm.data.as_ptr(),
                staging.mapped.add(offset as usize),
                cm.data.len(),
            );
            let regions: Vec<vk::BufferImageCopy> = cm
                .mips
                .iter()
                .enumerate()
                .map(|(lvl, m)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset + m.offset as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl as u32,
                            base_array_layer: 0,
                            layer_count: 6,
                        })
                        .image_extent(vk::Extent3D {
                            width: m.width,
                            height: m.height,
                            depth: 1,
                        })
                })
                .collect();
            cube_copies.push((img.image, mip_cnt, regions));
            offset += align16(cm.data.len() as u64);
            cube_imgs.push(img);
        }

        // Record ONE single batched transfer command buffer for lightmap + LUT + textures + cubemaps!
        one_shot(device, cmd_pool, queue, |cmd| {
            let mut to_dst = Vec::with_capacity(2 + tex_copies.len() + cube_copies.len());
            to_dst.push(image_barrier_range(
                lm_img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                1,
                1,
            ));
            to_dst.push(image_barrier_range(
                lut_img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                1,
                1,
            ));
            for &(img, mips, _) in &tex_copies {
                to_dst.push(image_barrier_range(
                    img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    mips,
                    1,
                ));
            }
            for &(img, mips, _) in &cube_copies {
                to_dst.push(image_barrier_range(
                    img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    mips,
                    6,
                ));
            }
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );

            // Copy lightmap
            let lm_reg = [vk::BufferImageCopy::default()
                .buffer_offset(lm_off)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: bsp.lightmap_width,
                    height: bsp.lightmap_height,
                    depth: 1,
                })];
            device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                lm_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &lm_reg,
            );

            // Copy 3D color LUT
            let lut_reg = [vk::BufferImageCopy::default()
                .buffer_offset(lut_off)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 32,
                    height: 32,
                    depth: 32,
                })];
            device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                lut_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &lut_reg,
            );

            // Copy all 2D world textures (full mip chains)
            for (img, _, regs) in &tex_copies {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    *img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regs,
                );
            }

            // Copy all baked BSP cubemaps (6 faces x full mip chains)
            for (img, _, regs) in &cube_copies {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    *img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regs,
                );
            }

            let mut to_read = Vec::with_capacity(2 + tex_copies.len() + cube_copies.len());
            to_read.push(image_barrier_range(
                lm_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                1,
                1,
            ));
            to_read.push(image_barrier_range(
                lut_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                1,
                1,
            ));
            for &(img, mips, _) in &tex_copies {
                to_read.push(image_barrier_range(
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    mips,
                    1,
                ));
            }
            for &(img, mips, _) in &cube_copies {
                to_read.push(image_barrier_range(
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    mips,
                    6,
                ));
            }
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_read),
            );
        })?;

        destroy_buffer(device, &staging);
        Ok((lm_img, tex_imgs, cube_imgs, lut_img))
    }
}

unsafe fn create_sampled_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    format: vk::Format,
) -> Result<GpuImage, String> {
    unsafe { create_sampled_image_mips(device, mem_props, width, height, 1, format) }
}

unsafe fn create_sampled_image_mips(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: vk::Format,
) -> Result<GpuImage, String> {
    unsafe {
        let mips = mip_levels.max(1);
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("create_image {width}x{height} mips={mips} {format:?}: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("alloc image mem: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: mips,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .map_err(|e| format!("image view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_cubemap_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u32,
    mip_levels: u32,
    format: vk::Format,
) -> Result<GpuImage, String> {
    unsafe {
        let mips = mip_levels.max(1);
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: size,
                        height: size,
                        depth: 1,
                    })
                    .mip_levels(mips)
                    .array_layers(6)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("create_cubemap {size} mips={mips} {format:?}: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("alloc cubemap mem: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::CUBE)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: mips,
                        base_array_layer: 0,
                        layer_count: 6,
                    }),
                None,
            )
            .map_err(|e| format!("cubemap view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn create_lut3d_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    dim: u32,
) -> Result<GpuImage, String> {
    unsafe {
        let format = vk::Format::R8G8B8A8_UNORM;
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_3D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: dim,
                        height: dim,
                        depth: dim,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("create_lut3d: {e}"))?;
        let req = device.get_image_memory_requirements(img);
        let mem_type =
            find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("alloc lut3d mem: {e}"))?;
        device.bind_image_memory(img, memory, 0).map_err(|e| e.to_string())?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_3D)
                    .format(format)
                    .subresource_range(color_subresource()),
                None,
            )
            .map_err(|e| format!("lut3d view: {e}"))?;
        Ok(GpuImage {
            image: img,
            memory,
            view,
        })
    }
}

unsafe fn upload_texture_list(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    textures: &[DecodedVtf],
) -> Result<Vec<GpuImage>, String> {
    unsafe {
        let align16 = |v: u64| (v + 15) & !15;
        let mut total_staging = 0u64;
        for t in textures {
            total_staging += align16(t.data.len() as u64);
        }
        let staging = create_buffer(
            device,
            mem_props,
            total_staging.max(256),
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )?;
        let mut offset = 0u64;
        let mut imgs = Vec::with_capacity(textures.len());
        let mut copies: Vec<(vk::Image, u32, Vec<vk::BufferImageCopy>)> =
            Vec::with_capacity(textures.len());
        for t in textures {
            let vk_fmt = gpu_tex_vk_format(t.format);
            let mip_cnt = (t.mips.len() as u32).max(1);
            let img = create_sampled_image_mips(device, mem_props, t.width, t.height, mip_cnt, vk_fmt)?;
            std::ptr::copy_nonoverlapping(t.data.as_ptr(), staging.mapped.add(offset as usize), t.data.len());
            let regions: Vec<vk::BufferImageCopy> = t
                .mips
                .iter()
                .enumerate()
                .map(|(lvl, m)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset + m.offset as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl as u32,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: m.width,
                            height: m.height,
                            depth: 1,
                        })
                })
                .collect();
            copies.push((img.image, mip_cnt, regions));
            offset += align16(t.data.len() as u64);
            imgs.push(img);
        }
        one_shot(device, cmd_pool, queue, |cmd| {
            let to_dst: Vec<_> = copies
                .iter()
                .map(|&(img, mips, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        mips,
                        1,
                    )
                })
                .collect();
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
            for (img, _, regs) in &copies {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    *img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regs,
                );
            }
            let to_read: Vec<_> = copies
                .iter()
                .map(|&(img, mips, _)| {
                    image_barrier_range(
                        img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COPY,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        mips,
                        1,
                    )
                })
                .collect();
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_read),
            );
        })?;
        destroy_buffer(device, &staging);
        Ok(imgs)
    }
}

unsafe fn create_world_pipelines(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/world.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/world.frag.spv")))?;

        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<WorldPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("world pipe layout: {e}"))?;

        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<WorldVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 24,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 32,
            },
            vk::VertexInputAttributeDescription {
                location: 4,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 40,
            },
            vk::VertexInputAttributeDescription {
                location: 5,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 52,
            },
            vk::VertexInputAttributeDescription {
                location: 6,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 56,
            },
            vk::VertexInputAttributeDescription {
                location: 7,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 60,
            },
        ];

        let opaque_pipe = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            BlendMode::None,
        )?;
        // Translucent, overlay, & water pass: depth-tested against opaque world, NO depth write, alpha blend!
        let translucent_pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::Alpha,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, opaque_pipe, translucent_pipe))
    }
}

unsafe fn create_sky_geom_pipeline(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/sky.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/sky.frag.spv")))?;
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<PushConstants>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("sky geom layout: {e}"))?;
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: 12,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        }];
        // Depth-only pre-occluder on SURF_SKY faces: writes depth without overwriting 2D+3D skybox color!
        let pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            true,
            vk::CullModeFlags::BACK,
            vk::FrontFace::CLOCKWISE,
            BlendMode::DepthOnly,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_sky_bg_pipeline(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/sky_bg.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/sky.frag.spv")))?;
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<SkyBgPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("sky bg layout: {e}"))?;
        let pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            frag,
            &[],
            &[],
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            false,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::None,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_model_pipeline(
    device: &ash::Device,
    world_desc_layout: vk::DescriptorSetLayout,
    char_desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/model.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/model.frag.spv")))?;
        let set_layouts = [world_desc_layout, char_desc_layout];
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<ModelPush>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("model pipe layout: {e}"))?;
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<ModelVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 24,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 32,
            },
            vk::VertexInputAttributeDescription {
                location: 4,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 36,
            },
            vk::VertexInputAttributeDescription {
                location: 5,
                binding: 0,
                format: vk::Format::R8G8B8A8_UINT,
                offset: 40,
            },
            vk::VertexInputAttributeDescription {
                location: 6,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 44,
            },
        ];
        let pipe = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            BlendMode::None,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_fx_pipeline(
    device: &ash::Device,
    world_desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/fx.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/fx.frag.spv")))?;
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&world_desc_layout)),
                None,
            )
            .map_err(|e| format!("fx pipe layout: {e}"))?;
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<FxVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 20,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: vk::Format::R32_UINT,
                offset: 36,
            },
        ];
        // Depth-tested against world/characters, NO depth write, Premultiplied blend (handles BOTH additive glow + smoke!)
        let pipe = build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            false,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            BlendMode::Premultiplied,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_entity_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/entity.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/entity.frag.spv")))?;

        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<PushConstants>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("entity pipe layout: {e}"))?;

        let bindings = [
            vk::VertexInputBindingDescription {
                binding: 0,
                stride: size_of::<BoxVertex>() as u32,
                input_rate: vk::VertexInputRate::VERTEX,
            },
            vk::VertexInputBindingDescription {
                binding: 1,
                stride: size_of::<EntityInstance>() as u32,
                input_rate: vk::VertexInputRate::INSTANCE,
            },
        ];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 16,
            },
            vk::VertexInputAttributeDescription {
                location: 4,
                binding: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 32,
            },
        ];

        let pipe = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &bindings,
            &attrs,
            color_format,
            vk::Format::D32_SFLOAT,
            samples,
            true,
            BlendMode::None,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_hud_pipeline(
    device: &ash::Device,
    color_format: vk::Format,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/hud.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/hud.frag.spv")))?;

        let layout = device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .map_err(|e| format!("hud pipe layout: {e}"))?;

        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<HudVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 8,
            },
        ];

        let pipe = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            BlendMode::Alpha,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

unsafe fn create_egui_pipeline(
    device: &ash::Device,
    desc_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    unsafe {
        let vert = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/egui.vert.spv")))?;
        let frag = load_shader_module(device, include_bytes!(concat!(env!("OUT_DIR"), "/egui.frag.spv")))?;

        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<[f32; 2]>() as u32,
        }];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&desc_layout))
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(|e| format!("egui pipe layout: {e}"))?;

        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: size_of::<EguiGpuVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 8,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 16,
            },
        ];

        let pipe = build_graphics_pipeline(
            device,
            layout,
            vert,
            frag,
            &binding,
            &attrs,
            color_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
            false,
            BlendMode::Premultiplied,
        )?;
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        Ok((layout, pipe))
    }
}

fn egui_image_to_rgba(img: &egui::ImageData) -> (u32, u32, Vec<u8>) {
    match img {
        egui::ImageData::Color(c) => {
            let pixels = c.pixels();
            let mut out = Vec::with_capacity(pixels.len() * 4);
            for p in pixels {
                out.extend_from_slice(&p.to_array());
            }
            let sz = c.resolution();
            (sz[0] as u32, sz[1] as u32, out)
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn upload_image_full(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    image: vk::Image,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), String> {
    unsafe {
        let staging = create_buffer(
            device,
            mem_props,
            rgba.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )?;
        std::ptr::copy_nonoverlapping(rgba.as_ptr(), staging.mapped, rgba.len());
        one_shot(device, cmd_pool, queue, |cmd| {
            let to_dst = [image_barrier(
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
            let reg = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &reg,
            );
            let to_read = [image_barrier(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_read),
            );
        })?;
        destroy_buffer(device, &staging);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn upload_image_subrect(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    image: vk::Image,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), String> {
    unsafe {
        let staging = create_buffer(
            device,
            mem_props,
            rgba.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )?;
        std::ptr::copy_nonoverlapping(rgba.as_ptr(), staging.mapped, rgba.len());
        one_shot(device, cmd_pool, queue, |cmd| {
            let to_dst = [image_barrier(
                image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
            let reg = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x, y, z: 0 })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &reg,
            );
            let to_read = [image_barrier(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            )];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_read),
            );
        })?;
        destroy_buffer(device, &staging);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum BlendMode {
    None,
    DepthOnly,
    Alpha,
    Premultiplied,
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_graphics_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    bindings: &[vk::VertexInputBindingDescription],
    attrs: &[vk::VertexInputAttributeDescription],
    color_format: vk::Format,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
    depth_test: bool,
    blend_mode: BlendMode,
) -> Result<vk::Pipeline, String> {
    unsafe {
        build_graphics_pipeline_ex(
            device,
            layout,
            vert,
            frag,
            bindings,
            attrs,
            color_format,
            depth_format,
            samples,
            depth_test,
            depth_test,
            vk::CullModeFlags::NONE,
            vk::FrontFace::COUNTER_CLOCKWISE,
            blend_mode,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_graphics_pipeline_ex(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    bindings: &[vk::VertexInputBindingDescription],
    attrs: &[vk::VertexInputAttributeDescription],
    color_format: vk::Format,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
    depth_test: bool,
    depth_write: bool,
    cull_mode: vk::CullModeFlags,
    front_face: vk::FrontFace,
    blend_mode: BlendMode,
) -> Result<vk::Pipeline, String> {
    unsafe {
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];

        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(bindings)
            .vertex_attribute_descriptions(attrs);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(cull_mode)
            .front_face(front_face)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_test)
            .depth_write_enable(depth_write)
            .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL); // Reverse-Z!

        let blend_att = [match blend_mode {
            BlendMode::None => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            BlendMode::DepthOnly => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::empty()),
            BlendMode::Alpha => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            BlendMode::Premultiplied => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_DST_ALPHA)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        }];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);

        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let color_fmts = [color_format];
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_fmts)
            .depth_attachment_format(depth_format);

        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_info)
            .layout(layout)
            .push_next(&mut rendering)];

        let pipes = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &info, None)
            .map_err(|(_, e)| format!("create_graphics_pipelines: {e}"))?;
        Ok(pipes[0])
    }
}

unsafe fn load_shader_module(device: &ash::Device, spv_bytes: &[u8]) -> Result<vk::ShaderModule, String> {
    let mut words = Vec::with_capacity(spv_bytes.len() / 4);
    for chunk in spv_bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| format!("shader module: {e}"))
    }
}

unsafe fn create_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
    map: bool,
) -> Result<GpuBuffer, String> {
    unsafe {
        let size = size.max(16);
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("create_buffer: {e}"))?;
        let req = device.get_buffer_memory_requirements(buffer);
        let mem_type = find_mem_type(mem_props, req.memory_type_bits, props)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("alloc buffer: {e}"))?;
        device.bind_buffer_memory(buffer, memory, 0).map_err(|e| e.to_string())?;
        let mapped = if map {
            device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map buffer: {e}"))? as *mut u8
        } else {
            std::ptr::null_mut()
        };
        Ok(GpuBuffer {
            buffer,
            memory,
            mapped,
        })
    }
}

unsafe fn upload_static_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    data: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<GpuBuffer, String> {
    unsafe {
        let size = data.len().max(16) as u64;
        let staging = create_buffer(
            device,
            mem_props,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )?;
        if !data.is_empty() {
            std::ptr::copy_nonoverlapping(data.as_ptr(), staging.mapped, data.len());
        }
        let dst = create_buffer(
            device,
            mem_props,
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        one_shot(device, cmd_pool, queue, |cmd| {
            let reg = [vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size,
            }];
            device.cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &reg);
        })?;
        destroy_buffer(device, &staging);
        Ok(dst)
    }
}

unsafe fn one_shot<F: FnOnce(vk::CommandBuffer)>(
    device: &ash::Device,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    record: F,
) -> Result<(), String> {
    unsafe {
        let cmd = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .map_err(|e| format!("one_shot alloc: {e}"))?[0];
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| e.to_string())?;
        record(cmd);
        device.end_command_buffer(cmd).map_err(|e| e.to_string())?;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| e.to_string())?;
        device.queue_submit(queue, &submit, fence).map_err(|e| e.to_string())?;
        device
            .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
            .map_err(|e| e.to_string())?;
        device.destroy_fence(fence, None);
        device.free_command_buffers(cmd_pool, &cmds);
        Ok(())
    }
}

unsafe fn destroy_buffer(device: &ash::Device, b: &GpuBuffer) {
    unsafe {
        if !b.mapped.is_null() {
            device.unmap_memory(b.memory);
        }
        device.destroy_buffer(b.buffer, None);
        device.free_memory(b.memory, None);
    }
}

unsafe fn destroy_image(device: &ash::Device, i: &GpuImage) {
    unsafe {
        device.destroy_image_view(i.view, None);
        device.destroy_image(i.image, None);
        device.free_memory(i.memory, None);
    }
}

fn find_mem_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Ok(i);
        }
    }
    Err(format!("no Vulkan memory type matching {required:?}"))
}

fn color_subresource() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

#[allow(clippy::too_many_arguments)]
fn image_barrier_range(
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    level_count: u32,
    layer_count: u32,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count,
            base_array_layer: 0,
            layer_count,
        })
}

fn image_barrier(
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    image_barrier_range(
        image, old_layout, new_layout, src_stage, src_access, dst_stage, dst_access, 1, 1,
    )
}

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
    }
}

fn build_unit_box() -> ([BoxVertex; 24], [u16; 36]) {
    let h = 0.5f32;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([1.0, 0.0, 0.0], [[h, -h, -h], [h, h, -h], [h, h, h], [h, -h, h]]),
        ([-1.0, 0.0, 0.0], [[-h, h, -h], [-h, -h, -h], [-h, -h, h], [-h, h, h]]),
        ([0.0, 1.0, 0.0], [[h, h, -h], [-h, h, -h], [-h, h, h], [h, h, h]]),
        ([0.0, -1.0, 0.0], [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]]),
        ([0.0, 0.0, 1.0], [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]]),
        ([0.0, 0.0, -1.0], [[-h, h, -h], [h, h, -h], [h, -h, -h], [-h, -h, -h]]),
    ];
    let mut verts = [BoxVertex {
        pos: [0.0; 3],
        normal: [0.0; 3],
    }; 24];
    let mut idx = [0u16; 36];
    for (fi, (n, corners)) in faces.iter().enumerate() {
        let bv = fi * 4;
        for ci in 0..4 {
            verts[bv + ci] = BoxVertex {
                pos: corners[ci],
                normal: *n,
            };
        }
        let bi = fi * 6;
        let b = bv as u16;
        idx[bi..bi + 6].copy_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (verts, idx)
}
