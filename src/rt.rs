//! Shared Vulkan 1.3 Hardware Ray Tracing Core (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`).
//!
//! Designed as a modular foundation shared by:
//! - **Phase 1 (Hybrid Inline RT)**: RT reflections (water, `$envmap`, wet floors, Übercharge),
//!   unlimited-range RT soft sun/player shadows, RT shadowed dynamic lights (rockets/explosions),
//!   hardware RTAO, and 1-bounce colored RT indirect light (`rt_ao_gi.comp`).
//! - **Phase 2 (Path Tracer + Progressive Accumulator)**: Reuses the exact same BLAS/TLAS,
//!   GPU-skinned dynamic geometry, bindless hit-shading tables, and `LUMP_WORLDLIGHTS_HDR` SSBO.
//!
//! All RT resources are lazily initialized only when RT is actually enabled (`0 ms` map load and
//! `0 B` VRAM overhead in Vanilla / non-RT modes), and hardware capabilities are probed optionally
//! so non-RT GPUs continue running untouched.

use crate::bsp::{StageRanges, SubmodelRanges, WorldLight, WorldVertex};
use crate::models::ModelBlendPass;
use crate::visuals::VisualConfig;
use crate::vk_renderer::{ModelDraw, SkyCamBasis, SubmodelDraw};
use ash::vk;
use std::ffi::CStr;
use std::mem::size_of;

pub const RT_FRAMES_IN_FLIGHT: usize = 2;

/// TLAS 8-bit instance visibility masks (matched by `shaders/rt_common.glsl`).
pub const RT_MASK_WORLD: u8 = 0x01;
pub const RT_MASK_SUBMODEL: u8 = 0x02;
pub const RT_MASK_DYNAMIC: u8 = 0x04;
/// Translucent water & glass geometry (visible to Phase 2 Path Tracer, invisible to Phase 1 & shadow rays).
pub const RT_MASK_TRANS: u8 = 0x08;

/// Dynamic GPU-skinned triangle budget per frame (~30 fully dressed TF2 players + hats + weapons + cart).
pub const MAX_RT_DYN_TRIS: usize = 262_144;
pub const MAX_RT_DYN_NOCULL_TRIS: usize = 65_536;
pub const MAX_RT_DYN_VERTS: usize = MAX_RT_DYN_TRIS * 3;
/// Max triangles per dynamic BLAS chunk so RDNA 4 / GFX12 `encode_gfx12` dispatches at most
/// `ceil(4096 / 8) = 512` Wave64 workgroups per BLAS, fitting 100% simultaneously in hardware
/// CU wave slots (eliminating RADV GFX1201 `encode_gfx12` spin-wait wave starvation while
/// providing tighter per-chunk TLAS bounds and localized per-chunk BVH refit).
pub const DYN_BLAS_CHUNK_TRIS: usize = 4_096;
pub const MAX_DYN_BLAS_CHUNKS: usize = (MAX_RT_DYN_TRIS / DYN_BLAS_CHUNK_TRIS) + 1;
const DYN_BLAS_UPDATE_BATCH: usize = 16;
pub const MAX_RT_DYN_DRAWS: usize = 2048;
pub const MAX_RT_INSTANCES: usize = 512;
pub const MAX_RT_GEO_ENTRIES: usize = 1024;
pub const MAX_RT_WORLD_LIGHTS: usize = 4096;
pub const RT_LIGHT_GRID_X: usize = 32;
pub const RT_LIGHT_GRID_Y: usize = 32;
pub const RT_LIGHT_GRID_Z: usize = 8;
pub const RT_LIGHT_GRID_CELLS: usize = RT_LIGHT_GRID_X * RT_LIGHT_GRID_Y * RT_LIGHT_GRID_Z;
pub const MAX_RT_LIGHT_GRID_INDICES: usize = 131_072;

#[repr(C)]
struct RtLightGridHeader {
    grid_min_inv_xy: [f32; 4],
    grid_dims_inv_z: [f32; 4],
    cells: [[u32; 2]; RT_LIGHT_GRID_CELLS],
}

/// Required device extensions for hardware inline ray tracing.
pub const REQUIRED_RT_EXTENSIONS: [&CStr; 3] = [
    ash::khr::acceleration_structure::NAME,
    ash::khr::ray_query::NAME,
    ash::khr::deferred_host_operations::NAME,
];

/// Probed hardware ray-tracing capabilities of the chosen `VkPhysicalDevice`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RtCapabilities {
    pub supported: bool,
    pub min_scratch_alignment: u64,
    pub shader_float16: bool,
    pub storage_16bit: bool,
    pub subgroup_size_control: bool,
    pub min_subgroup_size: u32,
}

impl RtCapabilities {
    /// Probe physical device extensions, features, and properties for Vulkan 1.3 inline RT
    /// plus optional hardware accelerators (FP16 ALU, 16-bit storage, Wave32 subgroup control).
    pub unsafe fn probe(instance: &ash::Instance, phys_device: vk::PhysicalDevice) -> Self {
        unsafe {
            let Ok(exts) = instance.enumerate_device_extension_properties(phys_device) else {
                return Self::default();
            };
            let has_ext = |needle: &CStr| {
                exts.iter().any(|e| {
                    CStr::from_ptr(e.extension_name.as_ptr()) == needle
                })
            };

            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut as_feat = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut rq_feat = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let has_rt_exts = REQUIRED_RT_EXTENSIONS.iter().all(|e| has_ext(e));
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if has_rt_exts {
                f2 = f2.push_next(&mut as_feat).push_next(&mut rq_feat);
            }
            instance.get_physical_device_features2(phys_device, &mut f2);

            let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
            if has_rt_exts {
                p2 = p2.push_next(&mut as_props);
            }
            instance.get_physical_device_properties2(phys_device, &mut p2);

            let rt_ok = has_rt_exts
                && f12.buffer_device_address == vk::TRUE
                && as_feat.acceleration_structure == vk::TRUE
                && rq_feat.ray_query == vk::TRUE;
            let sg_ctrl = f13.subgroup_size_control == vk::TRUE
                && p13
                    .required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::COMPUTE);

            Self {
                supported: rt_ok,
                min_scratch_alignment: if rt_ok {
                    (as_props.min_acceleration_structure_scratch_offset_alignment as u64).max(256)
                } else {
                    256
                },
                shader_float16: f12.shader_float16 == vk::TRUE,
                storage_16bit: f11.storage_buffer16_bit_access == vk::TRUE,
                subgroup_size_control: sg_ctrl,
                min_subgroup_size: p13.min_subgroup_size,
            }
        }
    }
}

/// Geometry table entry indexed in GLSL via `u_rt_geo[instanceCustomIndex + geometryIndex]`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RtGeoEntry {
    /// For world/submodel: first index in `world_ib`. For dynamic BLAS: base vertex in `dyn_attr`.
    pub first_index: u32,
    /// bit 0: is_dynamic_model, bit 1: is_alphatest, bit 2: is_submodel
    pub flags: u32,
    pub pad0: u32,
    pub pad1: u32,
}

/// Per-vertex skinned dynamic attributes written by `rt_skin.comp` (32 B, std430).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RtDynVertAttr {
    pub nrm_u: [f32; 4], // xyz = world normal, w = uv.x
    pub meta: [u32; 4],  // x = floatBitsToUint(uv.y), y = tex_id, z = flags, w = draw_idx
}

/// Per-draw metadata for GPU-skinned dynamic models in RT (`rt_skin.comp` + `rt_common.glsl`, 144 B).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RtDynDrawDesc {
    pub model: [[f32; 4]; 4],
    pub tint_uber: [f32; 4],
    pub amb_top_sun: [f32; 4],
    pub amb_bot_burn: [f32; 4],
    pub meta: [u32; 4],  // x = first_index, y = tri_count, z = dst_tri_offset, w = bone_offset
    pub extra: [u32; 4], // x = override_mat_id | (invuln_state<<16), y = has_item_paint, z = cubemap_id, w = 0
}

/// Static BSP `LUMP_WORLDLIGHTS_HDR` light uploaded once per map (64 B = 1 cache line, exact VRAD falloff!).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RtWorldLight {
    pub origin_radius: [f32; 4],  // xyz = origin, w = conservative influence radius (HU)
    pub intensity_type: [f32; 4], // rgb = linear HDR intensity, w = ltype (0=surf, 1=point, 2=spot)
    pub normal_stop: [f32; 4],    // xyz = normal, w = f32::from_bits(pack_snorm2x16(stopdot, stopdot2))
    pub attn_spot: [f32; 4],      // x = const_attn, y = lin_attn, z = quad_attn, w = exponent
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtSkinPush {
    total_tris: u32,
    draw_count: u32,
    bone_count: u32,
    pad1: u32,
}

/// Exact 128-byte push constant block for `shaders/rt_pathtrace.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PtPush {
    cam_pos_time: [f32; 4],      // xyz = cam_pos, w = time_secs
    cam_fwd_sun_rad: [f32; 4],   // xyz = cam_fwd, w = tan(sun_radius)
    cam_right_sun_int: [f32; 4], // xyz = cam_right_scaled, w = pt_sun_intensity
    cam_up_sky_int: [f32; 4],    // xyz = cam_up_scaled, w = pt_sky_intensity
    vp_rect: [i32; 4],           // x = vx, y = vy, z = vw, w = vh
    counts: [u32; 4],            // x = accum_start_spp, y = spp_batch, z = bounces, w = world_light_count
    params_a: [f32; 4],          // x = wl_scale, y = emissive_scale, z = rough_bias, w = firefly_clamp
    params_b: [f32; 4],          // x = wetness, y = near_plane(4.0), z = f32::from_bits(seed), w = f32::from_bits(flags)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PtDenoisePush {
    vp_rect: [i32; 4],
    params: [f32; 4], // x = step_size, y = src_is_b (0/1), z = blend_weight, w = sigma_luma
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PtBlitPush {
    params: [f32; 4], // x = src_is_b (0/1), y = 0, z = 0, w = 0
}

struct RtImg {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

impl RtImg {
    unsafe fn destroy(&self, device: &ash::Device) {
        unsafe {
            if self.view != vk::ImageView::null() {
                device.destroy_image_view(self.view, None);
            }
            if self.image != vk::Image::null() {
                device.destroy_image(self.image, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
            }
        }
    }
}

#[inline]
fn pack_snorm2x16_f32(a: f32, b: f32) -> f32 {
    let qa = (a.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    let qb = (b.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    f32::from_bits((qa as u32) | ((qb as u32) << 16))
}

struct RtBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}

impl RtBuf {
    unsafe fn destroy(&self, device: &ash::Device) {
        unsafe {
            if !self.mapped.is_null() {
                device.unmap_memory(self.memory);
            }
            if self.buffer != vk::Buffer::null() {
                device.destroy_buffer(self.buffer, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
            }
        }
    }
}

struct BlasEntry {
    accel: vk::AccelerationStructureKHR,
    buffer: RtBuf,
    device_address: vk::DeviceAddress,
    /// `(first_index_in_world_ib, flags)` for each geometry in this BLAS.
    geometries: Vec<(u32, u32)>,
}

impl BlasEntry {
    unsafe fn destroy(
        &self,
        device: &ash::Device,
        as_loader: &ash::khr::acceleration_structure::Device,
    ) {
        unsafe {
            as_loader.destroy_acceleration_structure(self.accel, None);
            self.buffer.destroy(device);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DynChunkSpan {
    tri_start: u32,
    tri_count: u32,
    is_nocull: bool,
    topo_hash: u64,
}

struct DynBlasSlot {
    accel: vk::AccelerationStructureKHR,
    device_address: vk::DeviceAddress,
    valid: bool,
    is_nocull: bool,
    tri_start: u32,
    tri_count: u32,
    topo_hash: u64,
    refit_age: u32,
}

struct RtFrameData {
    dyn_pos_buf: RtBuf,
    dyn_pos_addr: vk::DeviceAddress,
    dyn_attr_buf: RtBuf,
    dyn_draws_buf: RtBuf,
    geo_table_buf: RtBuf,
    tlas_instances_buf: RtBuf,
    tlas_instances_addr: vk::DeviceAddress,
    dyn_blas_buf: RtBuf,
    dyn_chunks: Vec<DynBlasSlot>,
    tlas: vk::AccelerationStructureKHR,
    tlas_buf: RtBuf,
    scratch_buf: RtBuf,
    scratch_addr: vk::DeviceAddress,
    // Per-frame-slot pause-skip tracking
    last_tlas_hash: u64,
    last_inst_len: u32,
    last_dyn_tris: u32,
}

/// Complete Vulkan hardware ray-tracing context owned lazily by `VkRenderer`.
pub struct VkRtContext {
    as_loader: ash::khr::acceleration_structure::Device,
    min_scratch_align: u64,
    dyn_update_scratch_stride: u64,

    pub rt_desc_layout: vk::DescriptorSetLayout,
    rt_desc_pool: vk::DescriptorPool,
    pub rt_desc_sets: [vk::DescriptorSet; RT_FRAMES_IN_FLIGHT],

    skin_desc_layout: vk::DescriptorSetLayout,
    skin_desc_pool: vk::DescriptorPool,
    skin_desc_sets: [vk::DescriptorSet; RT_FRAMES_IN_FLIGHT],
    skin_pipe_layout: vk::PipelineLayout,
    skin_pipeline: vk::Pipeline,

    pub ao_gi_pipe_layout: vk::PipelineLayout,
    pub ao_gi_pipeline: vk::Pipeline,
    pub gi_blur_h_pipeline: vk::Pipeline,
    pub gi_blur_v_pipeline: vk::Pipeline,

    // Phase 2 Full Path Tracer ("TF2 RTX") + Edge-Stopping À-Trous Denoiser + Progressive Accumulator
    pt_extent: vk::Extent2D,
    pt_accum_img: RtImg,
    pt_hdr_a_img: RtImg,
    pt_hdr_b_img: RtImg,
    pt_gbuf_img: RtImg,
    pt_depth_img: RtImg,
    pt_albedo_img: RtImg,
    pt_desc_layout: vk::DescriptorSetLayout,
    pt_desc_pool: vk::DescriptorPool,
    pt_desc_set: vk::DescriptorSet,
    pt_pipe_layout: vk::PipelineLayout,
    pt_pipeline: vk::Pipeline,
    pt_denoise_pipe_layout: vk::PipelineLayout,
    pt_denoise_lds_pipeline: vk::Pipeline,
    pt_denoise_wide_pipeline: vk::Pipeline,
    pt_blit_pipe_layout: vk::PipelineLayout,
    pt_blit_pipeline: vk::Pipeline,
    pt_last_hash: u64,
    pt_last_src_is_b: bool,
    pub pt_accum_spp: u32,
    pub pt_target_spp: u32,

    world_stage_blases: Vec<Option<BlasEntry>>,
    world_stage_trans_blases: Vec<Option<BlasEntry>>,
    submodel_blases: Vec<Option<BlasEntry>>,
    world_lights_buf: RtBuf,
    world_light_grid_buf: RtBuf,
    pub world_light_count: u32,

    frames: [RtFrameData; RT_FRAMES_IN_FLIGHT],
    pub last_dyn_tris: u32,
    pub last_instances: u32,
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

#[inline]
fn find_mem_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    req_flags: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(req_flags)
        {
            return Ok(i);
        }
    }
    Err(format!("no suitable RT Vulkan memory type for {req_flags:?}"))
}

unsafe fn create_rt_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
    map: bool,
) -> Result<RtBuf, String> {
    unsafe {
        let size = size.max(64);
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("rt create_buffer: {e}"))?;
        let req = device.get_buffer_memory_requirements(buffer);
        let mem_type = find_mem_type(mem_props, req.memory_type_bits, props)?;
        let need_bda = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        if need_bda {
            alloc_info = alloc_info.push_next(&mut alloc_flags);
        }
        let memory = device
            .allocate_memory(&alloc_info, None)
            .map_err(|e| format!("rt alloc_memory ({} B): {e}", req.size))?;
        device
            .bind_buffer_memory(buffer, memory, 0)
            .map_err(|e| format!("rt bind_buffer_memory: {e}"))?;
        let mapped = if map {
            device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("rt map_memory: {e}"))? as *mut u8
        } else {
            std::ptr::null_mut()
        };
        Ok(RtBuf {
            buffer,
            memory,
            mapped,
        })
    }
}

/// Prefer ReBAR `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` for small dynamic host-written RT buffers.
unsafe fn create_rt_dynamic_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> Result<RtBuf, String> {
    unsafe {
        let rebar = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        if let Ok(b) = create_rt_buffer(device, mem_props, size, usage, rebar, true) {
            return Ok(b);
        }
        create_rt_buffer(
            device,
            mem_props,
            size,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )
    }
}

#[inline]
unsafe fn buf_device_addr(device: &ash::Device, buffer: vk::Buffer) -> vk::DeviceAddress {
    unsafe {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    }
}

unsafe fn load_spv(device: &ash::Device, bytes: &[u8]) -> Result<vk::ShaderModule, String> {
    assert!(bytes.len() % 4 == 0, "SPIR-V not 4-byte aligned");
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for ch in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| format!("rt shader module: {e}"))
    }
}

unsafe fn run_one_shot<F: FnOnce(vk::CommandBuffer)>(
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
            .map_err(|e| format!("rt one_shot alloc: {e}"))?[0];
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
        device
            .queue_submit(queue, &submit, fence)
            .map_err(|e| e.to_string())?;
        device
            .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
            .map_err(|e| e.to_string())?;
        device.destroy_fence(fence, None);
        device.free_command_buffers(cmd_pool, &cmds);
        Ok(())
    }
}

/// Convert a column-major 4x4 transform matrix (`mat[col][row]`) to Vulkan 3x4 row-major `TransformMatrixKHR`.
#[inline]
fn mat4_col_to_vk_transform(m: [[f32; 4]; 4]) -> vk::TransformMatrixKHR {
    vk::TransformMatrixKHR {
        matrix: [
            m[0][0], m[1][0], m[2][0], m[3][0],
            m[0][1], m[1][1], m[2][1], m[3][1],
            m[0][2], m[1][2], m[2][2], m[3][2],
        ],
    }
}

#[inline]
fn identity_vk_transform() -> vk::TransformMatrixKHR {
    vk::TransformMatrixKHR {
        matrix: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ],
    }
}

unsafe fn create_rt_storage_img(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<RtImg, String> {
    unsafe {
        let image = device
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
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .map_err(|e| format!("rt create_image ({format:?}): {e}"))?;
        let req = device.get_image_memory_requirements(image);
        let mem_type = find_mem_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
            .map_err(|e| format!("rt alloc_image_mem ({format:?}): {e}"))?;
        device
            .bind_image_memory(image, memory, 0)
            .map_err(|e| format!("rt bind_image_mem: {e}"))?;
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
            .map_err(|e| format!("rt create_image_view: {e}"))?;
        Ok(RtImg {
            image,
            memory,
            view,
        })
    }
}

#[inline]
fn rt_img_barrier(
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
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
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
}

unsafe fn create_pt_targets_and_init(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    queue: vk::Queue,
    extent: vk::Extent2D,
) -> Result<(RtImg, RtImg, RtImg, RtImg, RtImg, RtImg), String> {
    unsafe {
        let accum = create_rt_storage_img(device, mem_props, extent, vk::Format::R32G32B32A32_SFLOAT)?;
        let hdr_a = create_rt_storage_img(device, mem_props, extent, vk::Format::R16G16B16A16_SFLOAT)?;
        let hdr_b = create_rt_storage_img(device, mem_props, extent, vk::Format::R16G16B16A16_SFLOAT)?;
        let gbuf = create_rt_storage_img(device, mem_props, extent, vk::Format::R16G16B16A16_SFLOAT)?;
        let depth = create_rt_storage_img(device, mem_props, extent, vk::Format::R32_SFLOAT)?;
        let albedo = create_rt_storage_img(device, mem_props, extent, vk::Format::R8G8B8A8_UNORM)?;
        run_one_shot(device, cmd_pool, queue, |cmd| {
            let bars = [
                rt_img_barrier(
                    accum.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                ),
                rt_img_barrier(
                    hdr_a.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
                rt_img_barrier(
                    hdr_b.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
                rt_img_barrier(
                    gbuf.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
                rt_img_barrier(
                    depth.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
                rt_img_barrier(
                    albedo.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
            ];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&bars),
            );
        })?;
        Ok((accum, hdr_a, hdr_b, gbuf, depth, albedo))
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn update_pt_descriptors(
    device: &ash::Device,
    ds: vk::DescriptorSet,
    linear_sampler: vk::Sampler,
    nearest_sampler: vk::Sampler,
    accum: &RtImg,
    hdr_a: &RtImg,
    hdr_b: &RtImg,
    gbuf: &RtImg,
    depth: &RtImg,
    albedo: &RtImg,
) {
    unsafe {
        let stor = |v: vk::ImageView| {
            [vk::DescriptorImageInfo::default()
                .image_view(v)
                .image_layout(vk::ImageLayout::GENERAL)]
        };
        let samp = |s: vk::Sampler, v: vk::ImageView| {
            [vk::DescriptorImageInfo::default()
                .sampler(s)
                .image_view(v)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
        };
        let i0 = stor(accum.view);
        let i1 = stor(hdr_a.view);
        let i2 = stor(gbuf.view);
        let i3 = stor(depth.view);
        let i4 = samp(linear_sampler, hdr_a.view);
        let i5 = samp(linear_sampler, hdr_b.view);
        let i6 = samp(nearest_sampler, gbuf.view);
        let i7 = samp(nearest_sampler, depth.view);
        let i8 = stor(hdr_b.view);
        let i9 = stor(albedo.view);
        let i10 = samp(nearest_sampler, albedo.view);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&i0),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&i1),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&i2),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&i3),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&i4),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&i5),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&i6),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(7)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&i7),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(8)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&i8),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(9)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&i9),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(10)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&i10),
        ];
        device.update_descriptor_sets(&writes, &[]);
    }
}

unsafe fn create_pt_blit_pipeline(
    device: &ash::Device,
    pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    hdr_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
) -> Result<vk::Pipeline, String> {
    unsafe {
        let vert = load_spv(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/post.vert.spv")),
        )?;
        let frag = load_spv(
            device,
            include_bytes!(concat!(env!("OUT_DIR"), "/pt_blit.frag.spv")),
        )?;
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
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(msaa_samples);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::ALWAYS);
        let cb_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cb_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_st = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let color_fmts = [hdr_format];
        let mut render_ci = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_fmts)
            .depth_attachment_format(vk::Format::D32_SFLOAT);
        let pipe_ci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dyn_st)
            .layout(layout)
            .push_next(&mut render_ci)];
        let res = device.create_graphics_pipelines(pipeline_cache, &pipe_ci, None);
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        res.map(|v| v[0]).map_err(|(_, e)| format!("pt blit pipeline: {e}"))
    }
}

impl VkRtContext {
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        pipeline_cache: vk::PipelineCache,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        caps: RtCapabilities,
        cmd_pool: vk::CommandPool,
        queue: vk::Queue,
        world_desc_layout: vk::DescriptorSetLayout,
        char_desc_layout: vk::DescriptorSetLayout,
        post_desc_layout: vk::DescriptorSetLayout,
        post_pipe_layout: vk::PipelineLayout,
        linear_sampler: vk::Sampler,
        nearest_sampler: vk::Sampler,
        hdr_format: vk::Format,
        msaa_samples: vk::SampleCountFlags,
        swapchain_extent: vk::Extent2D,
        world_vb: vk::Buffer,
        world_ib: vk::Buffer,
        world_vertex_count: u32,
        stages: &[StageRanges],
        submodels: &[SubmodelRanges],
        world_lights: &[WorldLight],
        char_vb: vk::Buffer,
        char_ib: vk::Buffer,
        bone_bufs: [vk::Buffer; RT_FRAMES_IN_FLIGHT],
    ) -> Result<Self, String> {
        unsafe {
            let as_loader = ash::khr::acceleration_structure::Device::new(instance, device);
            let min_scratch_align = caps.min_scratch_alignment.max(256);

            // 1. Unified read-only RT descriptor set layout (shared by world RT, model RT, rt_ao_gi, and Phase 2!)
            let rt_stage = vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
            let rt_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .stage_flags(rt_stage),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(rt_stage),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(rt_stage),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(rt_stage),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(rt_stage),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(5)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(rt_stage),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(6)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(rt_stage),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(7)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(rt_stage),
            ];
            let rt_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&rt_bindings),
                    None,
                )
                .map_err(|e| format!("rt desc layout: {e}"))?;
            let rt_pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(RT_FRAMES_IN_FLIGHT as u32),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count((RT_FRAMES_IN_FLIGHT * 7) as u32),
            ];
            let rt_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(RT_FRAMES_IN_FLIGHT as u32)
                        .pool_sizes(&rt_pool_sizes),
                    None,
                )
                .map_err(|e| format!("rt desc pool: {e}"))?;
            let rt_layouts = [rt_desc_layout; RT_FRAMES_IN_FLIGHT];
            let rt_alloc = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(rt_desc_pool)
                        .set_layouts(&rt_layouts),
                )
                .map_err(|e| format!("alloc rt desc sets: {e}"))?;
            let rt_desc_sets = [rt_alloc[0], rt_alloc[1]];

            // 2. Compute skinning descriptor layout & pipeline (`rt_skin.comp`)
            let skin_bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..6)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let skin_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&skin_bindings),
                    None,
                )
                .map_err(|e| format!("rt skin desc layout: {e}"))?;
            let skin_pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count((RT_FRAMES_IN_FLIGHT * 6) as u32)];
            let skin_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(RT_FRAMES_IN_FLIGHT as u32)
                        .pool_sizes(&skin_pool_sizes),
                    None,
                )
                .map_err(|e| format!("rt skin desc pool: {e}"))?;
            let skin_layouts = [skin_desc_layout; RT_FRAMES_IN_FLIGHT];
            let skin_alloc = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(skin_desc_pool)
                        .set_layouts(&skin_layouts),
                )
                .map_err(|e| format!("alloc rt skin desc sets: {e}"))?;
            let skin_desc_sets = [skin_alloc[0], skin_alloc[1]];

            let skin_push = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: size_of::<RtSkinPush>() as u32,
            }];
            let skin_pipe_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&skin_desc_layout))
                        .push_constant_ranges(&skin_push),
                    None,
                )
                .map_err(|e| format!("rt skin pipe layout: {e}"))?;
            let skin_mod = load_spv(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/rt_skin.comp.spv")),
            )?;
            let skin_pipe_ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(skin_mod)
                        .name(c"main"),
                )
                .layout(skin_pipe_layout)];
            let skin_pipeline = device
                .create_compute_pipelines(pipeline_cache, &skin_pipe_ci, None)
                .map_err(|(_, e)| format!("rt skin pipeline: {e}"))?[0];
            device.destroy_shader_module(skin_mod, None);

            // 3. Half-res hardware RTAO + 1-bounce RT GI pipeline & bilateral blur pipelines
            //    Set 0 = post_desc_layout, Set 1 = rt_desc_layout, Set 2 = world desc_layout, Set 3 = char_desc_layout
            let ao_gi_set_layouts = [
                post_desc_layout,
                rt_desc_layout,
                world_desc_layout,
                char_desc_layout,
            ];
            let ao_gi_push = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 48, // matches PostPush (3 x vec4)
            }];
            let ao_gi_pipe_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&ao_gi_set_layouts)
                        .push_constant_ranges(&ao_gi_push),
                    None,
                )
                .map_err(|e| format!("rt ao_gi pipe layout: {e}"))?;
            let ao_gi_mod = load_spv(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/rt_ao_gi.comp.spv")),
            )?;
            let gi_blur_h_mod = load_spv(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/rt_gi_blur_h.comp.spv")),
            )?;
            let gi_blur_v_mod = load_spv(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/rt_gi_blur_v.comp.spv")),
            )?;
            let comp_cis = [
                vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(ao_gi_mod)
                            .name(c"main"),
                    )
                    .layout(ao_gi_pipe_layout),
                vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(gi_blur_h_mod)
                            .name(c"main"),
                    )
                    .layout(post_pipe_layout),
                vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(gi_blur_v_mod)
                            .name(c"main"),
                    )
                    .layout(post_pipe_layout),
            ];
            let comp_pipes = device
                .create_compute_pipelines(pipeline_cache, &comp_cis, None)
                .map_err(|(_, e)| format!("rt ao/gi pipelines: {e}"))?;
            device.destroy_shader_module(ao_gi_mod, None);
            device.destroy_shader_module(gi_blur_h_mod, None);
            device.destroy_shader_module(gi_blur_v_mod, None);
            let ao_gi_pipeline = comp_pipes[0];
            let gi_blur_h_pipeline = comp_pipes[1];
            let gi_blur_v_pipeline = comp_pipes[2];

            // 3b. Phase 2 Full Path Tracer ("TF2 RTX") targets, descriptors, compute & blit pipelines
            let (pt_accum_img, pt_hdr_a_img, pt_hdr_b_img, pt_gbuf_img, pt_depth_img, pt_albedo_img) =
                create_pt_targets_and_init(device, mem_props, cmd_pool, queue, swapchain_extent)?;
            let pt_fc = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT;
            let pt_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(pt_fc),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(5)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(pt_fc),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(6)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(pt_fc),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(7)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(pt_fc),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(8)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(9)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(10)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(pt_fc),
            ];
            let pt_desc_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&pt_bindings),
                    None,
                )
                .map_err(|e| format!("pt desc layout: {e}"))?;
            let pt_pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(6),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(5),
            ];
            let pt_desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pt_pool_sizes),
                    None,
                )
                .map_err(|e| format!("pt desc pool: {e}"))?;
            let pt_desc_set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pt_desc_pool)
                        .set_layouts(std::slice::from_ref(&pt_desc_layout)),
                )
                .map_err(|e| format!("alloc pt desc set: {e}"))?[0];
            update_pt_descriptors(
                device,
                pt_desc_set,
                linear_sampler,
                nearest_sampler,
                &pt_accum_img,
                &pt_hdr_a_img,
                &pt_hdr_b_img,
                &pt_gbuf_img,
                &pt_depth_img,
                &pt_albedo_img,
            );

            let pt_set_layouts = [
                pt_desc_layout,
                rt_desc_layout,
                world_desc_layout,
                char_desc_layout,
            ];
            let pt_push_range = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: size_of::<PtPush>() as u32,
            }];
            let pt_pipe_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&pt_set_layouts)
                        .push_constant_ranges(&pt_push_range),
                    None,
                )
                .map_err(|e| format!("pt pipe layout: {e}"))?;

            let pt_denoise_push = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: size_of::<PtDenoisePush>() as u32,
            }];
            let pt_denoise_pipe_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&pt_desc_layout))
                        .push_constant_ranges(&pt_denoise_push),
                    None,
                )
                .map_err(|e| format!("pt denoise pipe layout: {e}"))?;

            let pt_mod = load_spv(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/rt_pathtrace.comp.spv")),
            )?;
            let pt_den_lds_mod = load_spv(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/rt_pt_denoise_lds.comp.spv")),
            )?;
            let pt_den_wide_mod = load_spv(
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/rt_pt_denoise_wide.comp.spv")),
            )?;
            let pt_comp_cis = [
                vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(pt_mod)
                            .name(c"main"),
                    )
                    .layout(pt_pipe_layout),
                vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(pt_den_lds_mod)
                            .name(c"main"),
                    )
                    .layout(pt_denoise_pipe_layout),
                vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(pt_den_wide_mod)
                            .name(c"main"),
                    )
                    .layout(pt_denoise_pipe_layout),
            ];
            let pt_pipes = device
                .create_compute_pipelines(pipeline_cache, &pt_comp_cis, None)
                .map_err(|(_, e)| format!("pt compute pipelines: {e}"))?;
            device.destroy_shader_module(pt_mod, None);
            device.destroy_shader_module(pt_den_lds_mod, None);
            device.destroy_shader_module(pt_den_wide_mod, None);
            let pt_pipeline = pt_pipes[0];
            let pt_denoise_lds_pipeline = pt_pipes[1];
            let pt_denoise_wide_pipeline = pt_pipes[2];

            let pt_blit_push = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                offset: 0,
                size: size_of::<PtBlitPush>() as u32,
            }];
            let pt_blit_pipe_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&pt_desc_layout))
                        .push_constant_ranges(&pt_blit_push),
                    None,
                )
                .map_err(|e| format!("pt blit pipe layout: {e}"))?;
            let pt_blit_pipeline = create_pt_blit_pipeline(
                device,
                pipeline_cache,
                pt_blit_pipe_layout,
                hdr_format,
                msaa_samples,
            )?;

            // 4. Query worst-case per-chunk dynamic BLAS & TLAS sizes once
            let dyn_chunk_tri_desc = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_stride(16)
                .max_vertex((DYN_BLAS_CHUNK_TRIS * 3 - 1) as u32)
                .index_type(vk::IndexType::NONE_KHR);
            let dyn_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
                | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
            let mut chunk_as_size = 0u64;
            let mut chunk_build_scratch = 0u64;
            let mut chunk_update_scratch = 0u64;
            for geom_flags in [vk::GeometryFlagsKHR::OPAQUE, vk::GeometryFlagsKHR::empty()] {
                let g = [vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .flags(geom_flags)
                    .geometry(vk::AccelerationStructureGeometryDataKHR {
                        triangles: dyn_chunk_tri_desc,
                    })];
                let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                    .flags(dyn_flags)
                    .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                    .geometries(&g);
                let mut sz = vk::AccelerationStructureBuildSizesInfoKHR::default();
                as_loader.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &bi,
                    &[DYN_BLAS_CHUNK_TRIS as u32],
                    &mut sz,
                );
                chunk_as_size = chunk_as_size.max(sz.acceleration_structure_size);
                chunk_build_scratch = chunk_build_scratch.max(sz.build_scratch_size);
                chunk_update_scratch = chunk_update_scratch.max(sz.update_scratch_size);
            }
            // Vulkan requires VkAccelerationStructureCreateInfoKHR::offset to be 256-byte aligned.
            let chunk_as_stride = align_up(chunk_as_size.max(256), 256);
            let dyn_blas_total_bytes = chunk_as_stride * (MAX_DYN_BLAS_CHUNKS as u64);

            let tlas_geom = [vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                        .array_of_pointers(false),
                })];
            let tlas_build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(&tlas_geom);
            let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            as_loader.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &tlas_build_info,
                &[MAX_RT_INSTANCES as u32],
                &mut tlas_sizes,
            );

            let dyn_update_scratch_stride =
                align_up(chunk_update_scratch.max(4096), min_scratch_align);
            let scratch_size = align_up(
                chunk_build_scratch
                    .max(dyn_update_scratch_stride * (DYN_BLAS_UPDATE_BATCH as u64))
                    .max(tlas_sizes.build_scratch_size)
                    .max(4096),
                min_scratch_align,
            ) + min_scratch_align;

            // 5. Allocate per-frame-in-flight dynamic RT buffers, dynamic BLAS, and TLAS
            let mut frame_vec = Vec::with_capacity(RT_FRAMES_IN_FLIGHT);
            for _ in 0..RT_FRAMES_IN_FLIGHT {
                let dyn_pos_buf = create_rt_buffer(
                    device,
                    mem_props,
                    (MAX_RT_DYN_VERTS * 16) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                )?;
                let dyn_pos_addr = buf_device_addr(device, dyn_pos_buf.buffer);
                let dyn_attr_buf = create_rt_buffer(
                    device,
                    mem_props,
                    (MAX_RT_DYN_VERTS * size_of::<RtDynVertAttr>()) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                )?;
                let dyn_draws_buf = create_rt_dynamic_buffer(
                    device,
                    mem_props,
                    (MAX_RT_DYN_DRAWS * size_of::<RtDynDrawDesc>()) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )?;
                let geo_table_buf = create_rt_dynamic_buffer(
                    device,
                    mem_props,
                    (MAX_RT_GEO_ENTRIES * size_of::<RtGeoEntry>()) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )?;
                let tlas_instances_buf = create_rt_dynamic_buffer(
                    device,
                    mem_props,
                    (MAX_RT_INSTANCES * size_of::<vk::AccelerationStructureInstanceKHR>()) as u64,
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                        | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                )?;
                let tlas_instances_addr = buf_device_addr(device, tlas_instances_buf.buffer);

                let dyn_blas_buf = create_rt_buffer(
                    device,
                    mem_props,
                    dyn_blas_total_bytes,
                    vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                )?;
                let mut dyn_chunks = Vec::with_capacity(MAX_DYN_BLAS_CHUNKS);
                for ci in 0..MAX_DYN_BLAS_CHUNKS {
                    let accel = as_loader
                        .create_acceleration_structure(
                            &vk::AccelerationStructureCreateInfoKHR::default()
                                .buffer(dyn_blas_buf.buffer)
                                .offset((ci as u64) * chunk_as_stride)
                                .size(chunk_as_size)
                                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                            None,
                        )
                        .map_err(|e| format!("create dyn BLAS chunk {ci}: {e}"))?;
                    let device_address = as_loader.get_acceleration_structure_device_address(
                        &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                            .acceleration_structure(accel),
                    );
                    dyn_chunks.push(DynBlasSlot {
                        accel,
                        device_address,
                        valid: false,
                        is_nocull: false,
                        tri_start: 0,
                        tri_count: 0,
                        topo_hash: 0,
                        refit_age: 0,
                    });
                }

                let tlas_buf = create_rt_buffer(
                    device,
                    mem_props,
                    tlas_sizes.acceleration_structure_size,
                    vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                )?;
                let tlas = as_loader
                    .create_acceleration_structure(
                        &vk::AccelerationStructureCreateInfoKHR::default()
                            .buffer(tlas_buf.buffer)
                            .size(tlas_sizes.acceleration_structure_size)
                            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                        None,
                    )
                    .map_err(|e| format!("create TLAS: {e}"))?;

                let scratch_buf = create_rt_buffer(
                    device,
                    mem_props,
                    scratch_size,
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                )?;
                let scratch_addr = align_up(
                    buf_device_addr(device, scratch_buf.buffer),
                    min_scratch_align,
                );

                frame_vec.push(RtFrameData {
                    dyn_pos_buf,
                    dyn_pos_addr,
                    dyn_attr_buf,
                    dyn_draws_buf,
                    geo_table_buf,
                    tlas_instances_buf,
                    tlas_instances_addr,
                    dyn_blas_buf,
                    dyn_chunks,
                    tlas,
                    tlas_buf,
                    scratch_buf,
                    scratch_addr,
                    last_tlas_hash: 0,
                    last_inst_len: 0,
                    last_dyn_tris: 0,
                });
            }
            let frames: [RtFrameData; RT_FRAMES_IN_FLIGHT] = frame_vec
                .try_into()
                .ok()
                .expect("RT_FRAMES_IN_FLIGHT mismatch");

            // Placeholder world_lights + 3D spatial light grid buffers (populated inside `rebuild_world_blases`)
            let world_lights_buf = create_rt_dynamic_buffer(
                device,
                mem_props,
                (MAX_RT_WORLD_LIGHTS * size_of::<RtWorldLight>()) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            let grid_buf_bytes = (size_of::<RtLightGridHeader>()
                + MAX_RT_LIGHT_GRID_INDICES * size_of::<u32>()) as u64;
            let world_light_grid_buf = create_rt_dynamic_buffer(
                device,
                mem_props,
                grid_buf_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            std::ptr::write_bytes(world_light_grid_buf.mapped, 0, size_of::<RtLightGridHeader>());

            let mut ctx = Self {
                as_loader,
                min_scratch_align,
                dyn_update_scratch_stride,
                rt_desc_layout,
                rt_desc_pool,
                rt_desc_sets,
                skin_desc_layout,
                skin_desc_pool,
                skin_desc_sets,
                skin_pipe_layout,
                skin_pipeline,
                ao_gi_pipe_layout,
                ao_gi_pipeline,
                gi_blur_h_pipeline,
                gi_blur_v_pipeline,
                pt_extent: swapchain_extent,
                pt_accum_img,
                pt_hdr_a_img,
                pt_hdr_b_img,
                pt_gbuf_img,
                pt_depth_img,
                pt_albedo_img,
                pt_desc_layout,
                pt_desc_pool,
                pt_desc_set,
                pt_pipe_layout,
                pt_pipeline,
                pt_denoise_pipe_layout,
                pt_denoise_lds_pipeline,
                pt_denoise_wide_pipeline,
                pt_blit_pipe_layout,
                pt_blit_pipeline,
                pt_last_hash: 0,
                pt_last_src_is_b: false,
                pt_accum_spp: 0,
                pt_target_spp: 256,
                world_stage_blases: Vec::new(),
                world_stage_trans_blases: Vec::new(),
                submodel_blases: Vec::new(),
                world_lights_buf,
                world_light_grid_buf,
                world_light_count: 0,
                frames,
                last_dyn_tris: 0,
                last_instances: 0,
            };

            // Bind per-frame fixed buffers (`tlas`, `geo_table`, `dyn_attr`, `dyn_draws`, `world_lights`, `bone_bufs`)
            ctx.update_fixed_descriptors(device, char_vb, char_ib, bone_bufs);
            // Build static BSP stage & submodel BLASes + upload world lights + bind `world_vb`/`world_ib`
            ctx.rebuild_world_blases(
                device,
                mem_props,
                cmd_pool,
                queue,
                world_vb,
                world_ib,
                world_vertex_count,
                stages,
                submodels,
                world_lights,
            )?;
            Ok(ctx)
        }
    }

    unsafe fn update_fixed_descriptors(
        &self,
        device: &ash::Device,
        char_vb: vk::Buffer,
        char_ib: vk::Buffer,
        bone_bufs: [vk::Buffer; RT_FRAMES_IN_FLIGHT],
    ) {
        unsafe {
            for fi in 0..RT_FRAMES_IN_FLIGHT {
                let f = &self.frames[fi];
                let tlas_arr = [f.tlas];
                let mut write_as = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                    .acceleration_structures(&tlas_arr);
                let geo_info = [vk::DescriptorBufferInfo::default()
                    .buffer(f.geo_table_buf.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                let attr_info = [vk::DescriptorBufferInfo::default()
                    .buffer(f.dyn_attr_buf.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                let draws_info = [vk::DescriptorBufferInfo::default()
                    .buffer(f.dyn_draws_buf.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                let wl_info = [vk::DescriptorBufferInfo::default()
                    .buffer(self.world_lights_buf.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                let lg_info = [vk::DescriptorBufferInfo::default()
                    .buffer(self.world_light_grid_buf.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.rt_desc_sets[fi])
                            .dst_binding(0)
                            .descriptor_count(1)
                            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                            .push_next(&mut write_as),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.rt_desc_sets[fi])
                            .dst_binding(3)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&geo_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.rt_desc_sets[fi])
                            .dst_binding(4)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&attr_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.rt_desc_sets[fi])
                            .dst_binding(5)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&draws_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.rt_desc_sets[fi])
                            .dst_binding(6)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&wl_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.rt_desc_sets[fi])
                            .dst_binding(7)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&lg_info),
                    ],
                    &[],
                );

                // Skinning compute set
                let cvb = [vk::DescriptorBufferInfo::default()
                    .buffer(char_vb)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                let cib = [vk::DescriptorBufferInfo::default()
                    .buffer(char_ib)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                let bbuf = [vk::DescriptorBufferInfo::default()
                    .buffer(bone_bufs[fi])
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                let dpos = [vk::DescriptorBufferInfo::default()
                    .buffer(f.dyn_pos_buf.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)];
                device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.skin_desc_sets[fi])
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&cvb),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.skin_desc_sets[fi])
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&cib),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.skin_desc_sets[fi])
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&bbuf),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.skin_desc_sets[fi])
                            .dst_binding(3)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&draws_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.skin_desc_sets[fi])
                            .dst_binding(4)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&dpos),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.skin_desc_sets[fi])
                            .dst_binding(5)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&attr_info),
                    ],
                    &[],
                );
            }
        }
    }

    /// Rebind `char_vb` / `char_ib` after model streaming or map model pack swap.
    pub unsafe fn update_char_buffers(
        &self,
        device: &ash::Device,
        char_vb: vk::Buffer,
        char_ib: vk::Buffer,
    ) {
        unsafe {
            let cvb = [vk::DescriptorBufferInfo::default()
                .buffer(char_vb)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let cib = [vk::DescriptorBufferInfo::default()
                .buffer(char_ib)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            for fi in 0..RT_FRAMES_IN_FLIGHT {
                device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.skin_desc_sets[fi])
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&cvb),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.skin_desc_sets[fi])
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&cib),
                    ],
                    &[],
                );
            }
        }
    }

    /// Build static BSP stage BLASes & moving submodel BLASes directly over `world_vb` + `world_ib`,
    /// upload `LUMP_WORLDLIGHTS_HDR`, and bind `world_vb`/`world_ib` on `rt_desc_sets`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rebuild_world_blases(
        &mut self,
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        cmd_pool: vk::CommandPool,
        queue: vk::Queue,
        world_vb: vk::Buffer,
        world_ib: vk::Buffer,
        world_vertex_count: u32,
        stages: &[StageRanges],
        submodels: &[SubmodelRanges],
        world_lights: &[WorldLight],
    ) -> Result<(), String> {
        unsafe {
            self.reset_pt_accum();
            for f in &mut self.frames {
                for slot in &mut f.dyn_chunks {
                    slot.valid = false;
                }
                f.last_tlas_hash = 0;
            }
            for b in self.world_stage_blases.drain(..).flatten() {
                b.destroy(device, &self.as_loader);
            }
            for b in self.world_stage_trans_blases.drain(..).flatten() {
                b.destroy(device, &self.as_loader);
            }
            for b in self.submodel_blases.drain(..).flatten() {
                b.destroy(device, &self.as_loader);
            }

            // Update `world_vb` / `world_ib` SSBO bindings on both RT sets
            let wvb_info = [vk::DescriptorBufferInfo::default()
                .buffer(world_vb)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let wib_info = [vk::DescriptorBufferInfo::default()
                .buffer(world_ib)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            for fi in 0..RT_FRAMES_IN_FLIGHT {
                device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.rt_desc_sets[fi])
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&wvb_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.rt_desc_sets[fi])
                            .dst_binding(2)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&wib_info),
                    ],
                    &[],
                );
            }

            // Upload `LUMP_WORLDLIGHTS_HDR` with exact VRAD attenuation & conservative influence radii
            // + build compact 32x32x8 GPU 3D spatial WorldLight grid (eliminates 80%+ wasted RIS tests!)
            let n_lights = world_lights.len().min(MAX_RT_WORLD_LIGHTS);
            self.world_light_count = n_lights as u32;
            let dst_wl = self.world_lights_buf.mapped as *mut RtWorldLight;
            let mut gpu_lights = Vec::with_capacity(n_lights);
            for (i, wl) in world_lights.iter().take(n_lights).enumerate() {
                let max_c = wl.intensity[0].max(wl.intensity[1]).max(wl.intensity[2]);
                let max_r = if wl.radius > 1.0 { wl.radius } else { 1400.0 };
                let d_cut = match wl.ltype {
                    0 => (max_c * 365.0).sqrt(),
                    1 | 2 => {
                        if wl.quad_attn > 1e-9 {
                            ((max_c * 365.0) / wl.quad_attn).sqrt()
                        } else if wl.lin_attn > 1e-9 {
                            (max_c * 365.0) / wl.lin_attn
                        } else {
                            max_r
                        }
                    }
                    _ => max_r,
                };
                let eff_r = d_cut.min(max_r).clamp(64.0, 2400.0);
                let gwl = RtWorldLight {
                    origin_radius: [wl.origin[0], wl.origin[1], wl.origin[2], eff_r],
                    intensity_type: [
                        wl.intensity[0],
                        wl.intensity[1],
                        wl.intensity[2],
                        wl.ltype as f32,
                    ],
                    normal_stop: [
                        wl.normal[0],
                        wl.normal[1],
                        wl.normal[2],
                        pack_snorm2x16_f32(wl.stopdot, wl.stopdot2),
                    ],
                    attn_spot: [wl.const_attn, wl.lin_attn, wl.quad_attn, wl.exponent.max(1.0)],
                };
                dst_wl.add(i).write(gwl);
                gpu_lights.push(gwl);
            }
            upload_rt_light_grid(&gpu_lights, self.world_light_grid_buf.mapped);

            if world_vertex_count == 0 {
                return Ok(());
            }

            let vb_addr = buf_device_addr(device, world_vb);
            let ib_addr = buf_device_addr(device, world_ib);
            let max_v = world_vertex_count.saturating_sub(1);

            #[derive(Clone, Copy)]
            enum BuildKind {
                StageSolid,
                StageTrans,
                Submodel,
            }
            struct PendingBuild {
                kind: BuildKind,
                slot: usize,
                geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
                ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
                meta: Vec<(u32, u32)>,
                as_size: u64,
                scratch_size: u64,
            }

            let make_tri_geom = |opaque: bool| {
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .flags(if opaque {
                        vk::GeometryFlagsKHR::OPAQUE
                    } else {
                        vk::GeometryFlagsKHR::empty()
                    })
                    .geometry(vk::AccelerationStructureGeometryDataKHR {
                        triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                            .vertex_format(vk::Format::R32G32B32_SFLOAT)
                            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                                device_address: vb_addr,
                            })
                            .vertex_stride(size_of::<WorldVertex>() as u64)
                            .max_vertex(max_v)
                            .index_type(vk::IndexType::UINT32)
                            .index_data(vk::DeviceOrHostAddressConstKHR {
                                device_address: ib_addr,
                            }),
                    })
            };

            let mut pending = Vec::new();
            let mut max_scratch = 0u64;

            for (si, st) in stages.iter().enumerate() {
                let mut geoms = Vec::new();
                let mut ranges = Vec::new();
                let mut max_prims = Vec::new();
                let mut meta = Vec::new();
                if st.opaque.index_count >= 3 {
                    let pc = st.opaque.index_count / 3;
                    geoms.push(make_tri_geom(true));
                    ranges.push(vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: pc,
                        primitive_offset: st.opaque.first_index * 4,
                        first_vertex: 0,
                        transform_offset: 0,
                    });
                    max_prims.push(pc);
                    meta.push((st.opaque.first_index, 0u32));
                }
                if st.nocull.index_count >= 3 {
                    let pc = st.nocull.index_count / 3;
                    geoms.push(make_tri_geom(false));
                    ranges.push(vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: pc,
                        primitive_offset: st.nocull.first_index * 4,
                        first_vertex: 0,
                        transform_offset: 0,
                    });
                    max_prims.push(pc);
                    meta.push((st.nocull.first_index, 2u32)); // bit 1 = alphatest candidate check
                }
                if !geoms.is_empty() {
                    let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(
                            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                                | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION,
                        )
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .geometries(&geoms);
                    let mut sz = vk::AccelerationStructureBuildSizesInfoKHR::default();
                    self.as_loader.get_acceleration_structure_build_sizes(
                        vk::AccelerationStructureBuildTypeKHR::DEVICE,
                        &bi,
                        &max_prims,
                        &mut sz,
                    );
                    max_scratch = max_scratch.max(sz.build_scratch_size);
                    pending.push(PendingBuild {
                        kind: BuildKind::StageSolid,
                        slot: si,
                        geoms,
                        ranges,
                        meta,
                        as_size: sz.acceleration_structure_size,
                        scratch_size: sz.build_scratch_size,
                    });
                }
                // Separate translucent water & glass BLAS (`RT_MASK_TRANS` for Phase 2 Path Tracing!)
                if st.translucent.index_count >= 3 {
                    let pc = st.translucent.index_count / 3;
                    let t_geoms = vec![make_tri_geom(true)];
                    let t_ranges = vec![vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: pc,
                        primitive_offset: st.translucent.first_index * 4,
                        first_vertex: 0,
                        transform_offset: 0,
                    }];
                    let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(
                            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                                | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION,
                        )
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .geometries(&t_geoms);
                    let mut sz = vk::AccelerationStructureBuildSizesInfoKHR::default();
                    self.as_loader.get_acceleration_structure_build_sizes(
                        vk::AccelerationStructureBuildTypeKHR::DEVICE,
                        &bi,
                        &[pc],
                        &mut sz,
                    );
                    max_scratch = max_scratch.max(sz.build_scratch_size);
                    pending.push(PendingBuild {
                        kind: BuildKind::StageTrans,
                        slot: si,
                        geoms: t_geoms,
                        ranges: t_ranges,
                        meta: vec![(st.translucent.first_index, 8u32)], // bit 3 = translucent water/glass
                        as_size: sz.acceleration_structure_size,
                        scratch_size: sz.build_scratch_size,
                    });
                }
            }

            for (mi, sm) in submodels.iter().enumerate() {
                let mut geoms = Vec::new();
                let mut ranges = Vec::new();
                let mut max_prims = Vec::new();
                let mut meta = Vec::new();
                if sm.opaque.index_count >= 3 {
                    let pc = sm.opaque.index_count / 3;
                    geoms.push(make_tri_geom(true));
                    ranges.push(vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: pc,
                        primitive_offset: sm.opaque.first_index * 4,
                        first_vertex: 0,
                        transform_offset: 0,
                    });
                    max_prims.push(pc);
                    meta.push((sm.opaque.first_index, 4u32)); // bit 2 = submodel
                }
                if sm.nocull.index_count >= 3 {
                    let pc = sm.nocull.index_count / 3;
                    geoms.push(make_tri_geom(false));
                    ranges.push(vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: pc,
                        primitive_offset: sm.nocull.first_index * 4,
                        first_vertex: 0,
                        transform_offset: 0,
                    });
                    max_prims.push(pc);
                    meta.push((sm.nocull.first_index, 6u32)); // bit 1 alphatest + bit 2 submodel
                }
                if !geoms.is_empty() {
                    let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(
                            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                                | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION,
                        )
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .geometries(&geoms);
                    let mut sz = vk::AccelerationStructureBuildSizesInfoKHR::default();
                    self.as_loader.get_acceleration_structure_build_sizes(
                        vk::AccelerationStructureBuildTypeKHR::DEVICE,
                        &bi,
                        &max_prims,
                        &mut sz,
                    );
                    max_scratch = max_scratch.max(sz.build_scratch_size);
                    pending.push(PendingBuild {
                        kind: BuildKind::Submodel,
                        slot: mi,
                        geoms,
                        ranges,
                        meta,
                        as_size: sz.acceleration_structure_size,
                        scratch_size: sz.build_scratch_size,
                    });
                }
            }

            self.world_stage_blases = (0..stages.len()).map(|_| None).collect();
            self.world_stage_trans_blases = (0..stages.len()).map(|_| None).collect();
            self.submodel_blases = (0..submodels.len()).map(|_| None).collect();
            if pending.is_empty() {
                return Ok(());
            }

            // Create all static BLAS objects + one temporary shared scratch buffer
            let temp_scratch = create_rt_buffer(
                device,
                mem_props,
                align_up(max_scratch.max(4096), self.min_scratch_align) + self.min_scratch_align,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )?;
            let scratch_addr = align_up(
                buf_device_addr(device, temp_scratch.buffer),
                self.min_scratch_align,
            );

            let mut built_entries: Vec<(BuildKind, usize, BlasEntry)> =
                Vec::with_capacity(pending.len());
            for p in &pending {
                let buf = create_rt_buffer(
                    device,
                    mem_props,
                    p.as_size,
                    vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                )?;
                let accel = self
                    .as_loader
                    .create_acceleration_structure(
                        &vk::AccelerationStructureCreateInfoKHR::default()
                            .buffer(buf.buffer)
                            .size(p.as_size)
                            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                        None,
                    )
                    .map_err(|e| format!("create static BLAS: {e}"))?;
                let dev_addr = self.as_loader.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(accel),
                );
                built_entries.push((
                    p.kind,
                    p.slot,
                    BlasEntry {
                        accel,
                        buffer: buf,
                        device_address: dev_addr,
                        geometries: p.meta.clone(),
                    },
                ));
            }

            // Build all static BLASes in ONE command buffer with `ALLOW_COMPACTION` + compacted size query,
            // then compact into tight DEVICE_LOCAL memory so the full map BVH stays resident in L3 / Infinity Cache!
            let compact_pool = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                        .query_count(pending.len() as u32),
                    None,
                )
                .ok();
            let static_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
            let as_loader = &self.as_loader;
            let build_res = run_one_shot(device, cmd_pool, queue, |cmd| {
                if let Some(pool) = compact_pool {
                    device.cmd_reset_query_pool(cmd, pool, 0, pending.len() as u32);
                }
                let scratch_barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                    .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .dst_access_mask(
                        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                    )];
                for (idx, p) in pending.iter().enumerate() {
                    let _ = p.scratch_size;
                    let accel = built_entries[idx].2.accel;
                    let bi = [vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(static_flags)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .dst_acceleration_structure(accel)
                        .geometries(&p.geoms)
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: scratch_addr,
                        })];
                    let range_ptrs: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] =
                        [p.ranges.as_slice()];
                    as_loader.cmd_build_acceleration_structures(cmd, &bi, &range_ptrs);
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&scratch_barrier),
                    );
                    if let Some(pool) = compact_pool {
                        as_loader.cmd_write_acceleration_structures_properties(
                            cmd,
                            std::slice::from_ref(&accel),
                            vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                            pool,
                            idx as u32,
                        );
                    }
                }
            });
            temp_scratch.destroy(device);
            if let Err(e) = build_res {
                if let Some(pool) = compact_pool {
                    device.destroy_query_pool(pool, None);
                }
                for (_, _, b) in built_entries {
                    b.destroy(device, &self.as_loader);
                }
                return Err(e);
            }

            // Compact all static BLASes that shrink meaningfully (typical RDNA 4 BVH8 compaction: 35-55% smaller!)
            if let Some(pool) = compact_pool {
                let mut compacted_sizes = vec![0u64; pending.len()];
                let got_sizes = device
                    .get_query_pool_results(
                        pool,
                        0,
                        &mut compacted_sizes,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                    .is_ok();
                device.destroy_query_pool(pool, None);
                if got_sizes {
                    let mut to_compact: Vec<(usize, BlasEntry)> = Vec::new();
                    for (idx, &csz) in compacted_sizes.iter().enumerate() {
                        if csz > 0 && csz + 4096 < pending[idx].as_size {
                            if let Ok(cbuf) = create_rt_buffer(
                                device,
                                mem_props,
                                csz,
                                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                                false,
                            ) {
                                if let Ok(caccel) = self.as_loader.create_acceleration_structure(
                                    &vk::AccelerationStructureCreateInfoKHR::default()
                                        .buffer(cbuf.buffer)
                                        .size(csz)
                                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                                    None,
                                ) {
                                    let caddr = self
                                        .as_loader
                                        .get_acceleration_structure_device_address(
                                            &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                                                .acceleration_structure(caccel),
                                        );
                                    to_compact.push((
                                        idx,
                                        BlasEntry {
                                            accel: caccel,
                                            buffer: cbuf,
                                            device_address: caddr,
                                            geometries: built_entries[idx].2.geometries.clone(),
                                        },
                                    ));
                                } else {
                                    cbuf.destroy(device);
                                }
                            }
                        }
                    }
                    if !to_compact.is_empty() {
                        let copy_ok = run_one_shot(device, cmd_pool, queue, |cmd| {
                            for (idx, dst_e) in &to_compact {
                                let info = vk::CopyAccelerationStructureInfoKHR::default()
                                    .src(built_entries[*idx].2.accel)
                                    .dst(dst_e.accel)
                                    .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
                                self.as_loader.cmd_copy_acceleration_structure(cmd, &info);
                            }
                        })
                        .is_ok();
                        if copy_ok {
                            for (idx, dst_e) in to_compact {
                                let old = std::mem::replace(&mut built_entries[idx].2, dst_e);
                                old.destroy(device, &self.as_loader);
                            }
                        } else {
                            for (_, dst_e) in to_compact {
                                dst_e.destroy(device, &self.as_loader);
                            }
                        }
                    }
                }
            }

            for (kind, slot, entry) in built_entries {
                match kind {
                    BuildKind::StageSolid => {
                        if slot < self.world_stage_blases.len() {
                            self.world_stage_blases[slot] = Some(entry);
                        }
                    }
                    BuildKind::StageTrans => {
                        if slot < self.world_stage_trans_blases.len() {
                            self.world_stage_trans_blases[slot] = Some(entry);
                        }
                    }
                    BuildKind::Submodel => {
                        if slot < self.submodel_blases.len() {
                            self.submodel_blases[slot] = Some(entry);
                        }
                    }
                }
            }
            Ok(())
        }
    }

    pub fn reset_pt_accum(&mut self) {
        self.pt_accum_spp = 0;
        self.pt_last_hash = 0;
    }

    /// Resize full-res Path Tracer images on swapchain resize.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn resize_pt_targets(
        &mut self,
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        cmd_pool: vk::CommandPool,
        queue: vk::Queue,
        linear_sampler: vk::Sampler,
        nearest_sampler: vk::Sampler,
        extent: vk::Extent2D,
    ) -> Result<(), String> {
        if self.pt_extent == extent {
            return Ok(());
        }
        unsafe {
            self.pt_accum_img.destroy(device);
            self.pt_hdr_a_img.destroy(device);
            self.pt_hdr_b_img.destroy(device);
            self.pt_gbuf_img.destroy(device);
            self.pt_depth_img.destroy(device);
            self.pt_albedo_img.destroy(device);
            let (accum, hdr_a, hdr_b, gbuf, depth, albedo) =
                create_pt_targets_and_init(device, mem_props, cmd_pool, queue, extent)?;
            self.pt_accum_img = accum;
            self.pt_hdr_a_img = hdr_a;
            self.pt_hdr_b_img = hdr_b;
            self.pt_gbuf_img = gbuf;
            self.pt_depth_img = depth;
            self.pt_albedo_img = albedo;
            self.pt_extent = extent;
            update_pt_descriptors(
                device,
                self.pt_desc_set,
                linear_sampler,
                nearest_sampler,
                &self.pt_accum_img,
                &self.pt_hdr_a_img,
                &self.pt_hdr_b_img,
                &self.pt_gbuf_img,
                &self.pt_depth_img,
                &self.pt_albedo_img,
            );
            self.reset_pt_accum();
            Ok(())
        }
    }

    /// Record per-frame dynamic GPU skinning (`rt_skin.comp`), dynamic BLAS build/refit, and TLAS build.
    /// Returns `true` if the TLAS is non-empty and ready for ray queries in Pass 1 / Pass 1.5.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn build_frame_tlas(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        fi: usize,
        stage_idx: usize,
        time_secs: f32,
        submodel_draws: &[SubmodelDraw],
        visible_submodels: &[usize],
        model_draws: &[ModelDraw],
        bone_count: u32,
        include_dynamic_models: bool,
    ) -> bool {
        unsafe {
            // Fast exact scene-content hash so paused progressive Path Tracing skips skin + BLAS + TLAS (0.00 ms!)
            let mut tlas_hash: u64 = (stage_idx as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((time_secs.to_bits() as u64) << 1)
                ^ (u64::from(include_dynamic_models) << 63);
            for &si in visible_submodels {
                if let Some(sd) = submodel_draws.get(si) {
                    tlas_hash ^= (sd.model_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    for col in &sd.model_mat {
                        for &v in col {
                            tlas_hash = tlas_hash.rotate_left(7) ^ (v.to_bits() as u64);
                        }
                    }
                }
            }
            if include_dynamic_models {
                tlas_hash ^= (model_draws.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                for md in model_draws {
                    if !matches!(md.blend, ModelBlendPass::Opaque | ModelBlendPass::OpaqueNoCull)
                        || md.slice.index_count < 3
                        || md.invuln_state >= 16
                    {
                        continue;
                    }
                    let tag = ((md.slice.first_index as u64) << 32)
                        | ((md.slice.index_count as u64) << 8)
                        | (md.invuln_state as u64);
                    tlas_hash = tlas_hash.rotate_left(11)
                        ^ tag
                        ^ (md.bone_offset as u64)
                        ^ (md.model_mat[3][0].to_bits() as u64)
                        ^ ((md.model_mat[3][1].to_bits() as u64) << 17)
                        ^ ((md.model_mat[3][2].to_bits() as u64) << 34)
                        ^ ((md.model_mat[0][0].to_bits() as u64) << 5)
                        ^ ((md.model_mat[1][1].to_bits() as u64) << 23);
                }
            }
            if tlas_hash == 0 {
                tlas_hash = 1;
            }
            if self.frames[fi].last_tlas_hash == tlas_hash && self.frames[fi].last_inst_len > 0 {
                self.last_dyn_tris = self.frames[fi].last_dyn_tris;
                self.last_instances = self.frames[fi].last_inst_len;
                return true;
            }

            let f = &self.frames[fi];

            // 1. Collect solid dynamic model draws (Opaque first, then OpaqueNoCull) for GPU skinning
            //    and track per-4096-tri-chunk topology hashes for localized in-place BVH refit.
            let mut opaque_tris: u32 = 0;
            let mut nocull_tris: u32 = 0;
            let mut draw_count: usize = 0;
            let mut opaque_chunk_hashes = [0x517C_C1B7_2722_0A95u64; MAX_DYN_BLAS_CHUNKS];
            let mut nocull_chunk_hashes = [0x9E37_79B9_7F4A_7C15u64; MAX_DYN_BLAS_CHUNKS];
            let dst_draws = f.dyn_draws_buf.mapped as *mut RtDynDrawDesc;

            if include_dynamic_models && !model_draws.is_empty() {
                for want_nocull in [false, true] {
                    let target = if want_nocull {
                        ModelBlendPass::OpaqueNoCull
                    } else {
                        ModelBlendPass::Opaque
                    };
                    for md in model_draws {
                        if draw_count >= MAX_RT_DYN_DRAWS {
                            break;
                        }
                        if md.blend != target || md.slice.index_count < 3 {
                            continue;
                        }
                        // Skip cloaked Spies from opaque RT shadows/reflections
                        if md.invuln_state >= 16 {
                            continue;
                        }
                        if !md.model_mat.iter().all(|c| c.iter().all(|v| v.is_finite())) {
                            continue;
                        }
                        let tri_count = md.slice.index_count / 3;
                        let total_so_far = (opaque_tris + nocull_tris) as usize;
                        if total_so_far + (tri_count as usize) > MAX_RT_DYN_TRIS {
                            continue;
                        }
                        if want_nocull
                            && (nocull_tris as usize) + (tri_count as usize)
                                > MAX_RT_DYN_NOCULL_TRIS
                        {
                            continue;
                        }
                        let dst_tri_offset = opaque_tris + nocull_tris;
                        let draw_sig = ((md.slice.first_index as u64) << 24)
                            ^ ((tri_count as u64) << 1)
                            ^ (dst_tri_offset as u64);
                        if want_nocull {
                            let c0 = (nocull_tris as usize) / DYN_BLAS_CHUNK_TRIS;
                            let c1 = ((nocull_tris + tri_count - 1) as usize) / DYN_BLAS_CHUNK_TRIS;
                            for h in &mut nocull_chunk_hashes[c0..=c1.min(MAX_DYN_BLAS_CHUNKS - 1)]
                            {
                                *h = h.rotate_left(9) ^ draw_sig;
                            }
                        } else {
                            let c0 = (opaque_tris as usize) / DYN_BLAS_CHUNK_TRIS;
                            let c1 = ((opaque_tris + tri_count - 1) as usize) / DYN_BLAS_CHUNK_TRIS;
                            for h in &mut opaque_chunk_hashes[c0..=c1.min(MAX_DYN_BLAS_CHUNKS - 1)]
                            {
                                *h = h.rotate_left(9) ^ draw_sig;
                            }
                        }
                        dst_draws.add(draw_count).write(RtDynDrawDesc {
                            model: md.model_mat,
                            tint_uber: [md.tint[0], md.tint[1], md.tint[2], md.uber_glow],
                            amb_top_sun: [
                                md.amb_top[0],
                                md.amb_top[1],
                                md.amb_top[2],
                                md.sun_vis,
                            ],
                            amb_bot_burn: [
                                md.amb_bot[0],
                                md.amb_bot[1],
                                md.amb_bot[2],
                                md.burn_level,
                            ],
                            meta: [
                                md.slice.first_index,
                                tri_count,
                                dst_tri_offset,
                                md.bone_offset,
                            ],
                            extra: [
                                (md.override_mat_id as u32) | ((md.invuln_state as u32) << 16),
                                u32::from(md.has_item_paint),
                                md.cubemap_id,
                                0,
                            ],
                        });
                        draw_count += 1;
                        if want_nocull {
                            nocull_tris += tri_count;
                        } else {
                            opaque_tris += tri_count;
                        }
                    }
                }
            }
            let total_dyn_tris = opaque_tris + nocull_tris;
            let dyn_spans = plan_dyn_blas_chunks(
                opaque_tris,
                nocull_tris,
                &opaque_chunk_hashes,
                &nocull_chunk_hashes,
            );

            // 2. Populate `geo_table_buf` and `tlas_instances_buf`
            let dst_geo = f.geo_table_buf.mapped as *mut RtGeoEntry;
            let dst_inst = f.tlas_instances_buf.mapped as *mut vk::AccelerationStructureInstanceKHR;
            let mut geo_len: usize = 0;
            let mut inst_len: usize = 0;

            // 2a. Active static BSP stage BLAS
            if let Some(Some(stage_blas)) = self.world_stage_blases.get(stage_idx) {
                if geo_len + stage_blas.geometries.len() <= MAX_RT_GEO_ENTRIES
                    && inst_len < MAX_RT_INSTANCES
                {
                    let geo_base = geo_len as u32;
                    for &(first_idx, flags) in &stage_blas.geometries {
                        dst_geo.add(geo_len).write(RtGeoEntry {
                            first_index: first_idx,
                            flags,
                            pad0: 0,
                            pad1: 0,
                        });
                        geo_len += 1;
                    }
                    dst_inst.add(inst_len).write(vk::AccelerationStructureInstanceKHR {
                        transform: identity_vk_transform(),
                        instance_custom_index_and_mask: vk::Packed24_8::new(
                            geo_base,
                            RT_MASK_WORLD,
                        ),
                        instance_shader_binding_table_record_offset_and_flags:
                            vk::Packed24_8::new(
                                0,
                                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                                    .as_raw() as u8,
                            ),
                        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                            device_handle: stage_blas.device_address,
                        },
                    });
                    inst_len += 1;
                }
            }

            // 2a-bis. Active static BSP translucent water & glass BLAS (`RT_MASK_TRANS`, Phase 2 Path Tracer only!)
            if let Some(Some(trans_blas)) = self.world_stage_trans_blases.get(stage_idx) {
                if geo_len + trans_blas.geometries.len() <= MAX_RT_GEO_ENTRIES
                    && inst_len < MAX_RT_INSTANCES - 1
                {
                    let geo_base = geo_len as u32;
                    for &(first_idx, flags) in &trans_blas.geometries {
                        dst_geo.add(geo_len).write(RtGeoEntry {
                            first_index: first_idx,
                            flags,
                            pad0: 0,
                            pad1: 0,
                        });
                        geo_len += 1;
                    }
                    dst_inst.add(inst_len).write(vk::AccelerationStructureInstanceKHR {
                        transform: identity_vk_transform(),
                        instance_custom_index_and_mask: vk::Packed24_8::new(
                            geo_base,
                            RT_MASK_TRANS,
                        ),
                        instance_shader_binding_table_record_offset_and_flags:
                            vk::Packed24_8::new(
                                0,
                                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                                    .as_raw() as u8,
                            ),
                        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                            device_handle: trans_blas.device_address,
                        },
                    });
                    inst_len += 1;
                }
            }

            // 2b. Moving BSP brush submodels (doors, gates, trains — zero BLAS rebuild!)
            for &si in visible_submodels {
                if inst_len >= MAX_RT_INSTANCES - 1 {
                    break;
                }
                let sd = &submodel_draws[si];
                if let Some(Some(sm_blas)) = self.submodel_blases.get(sd.model_idx) {
                    if geo_len + sm_blas.geometries.len() > MAX_RT_GEO_ENTRIES {
                        break;
                    }
                    let geo_base = geo_len as u32;
                    for &(first_idx, flags) in &sm_blas.geometries {
                        dst_geo.add(geo_len).write(RtGeoEntry {
                            first_index: first_idx,
                            flags,
                            pad0: 0,
                            pad1: 0,
                        });
                        geo_len += 1;
                    }
                    dst_inst.add(inst_len).write(vk::AccelerationStructureInstanceKHR {
                        transform: mat4_col_to_vk_transform(sd.model_mat),
                        instance_custom_index_and_mask: vk::Packed24_8::new(
                            geo_base,
                            RT_MASK_SUBMODEL,
                        ),
                        instance_shader_binding_table_record_offset_and_flags:
                            vk::Packed24_8::new(
                                0,
                                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE
                                    .as_raw() as u8,
                            ),
                        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                            device_handle: sm_blas.device_address,
                        },
                    });
                    inst_len += 1;
                }
            }

            // 2c. Chunked dynamic GPU-skinned model BLAS instances (<= 4096 tris each)
            let active_dyn_chunks = dyn_spans
                .len()
                .min(f.dyn_chunks.len())
                .min(MAX_RT_GEO_ENTRIES.saturating_sub(geo_len))
                .min(MAX_RT_INSTANCES.saturating_sub(inst_len));
            for ci in 0..active_dyn_chunks {
                let span = dyn_spans[ci];
                let geo_base = geo_len as u32;
                dst_geo.add(geo_len).write(RtGeoEntry {
                    first_index: span.tri_start * 3,
                    flags: if span.is_nocull { 3 } else { 1 }, // bit 0 = dyn, bit 1 = alphatest
                    pad0: 0,
                    pad1: 0,
                });
                geo_len += 1;
                dst_inst.add(inst_len).write(vk::AccelerationStructureInstanceKHR {
                    transform: identity_vk_transform(),
                    instance_custom_index_and_mask: vk::Packed24_8::new(
                        geo_base,
                        RT_MASK_DYNAMIC,
                    ),
                    instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                        0,
                        vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                    ),
                    acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                        device_handle: f.dyn_chunks[ci].device_address,
                    },
                });
                inst_len += 1;
            }

            self.last_dyn_tris = total_dyn_tris;
            self.last_instances = inst_len as u32;

            if inst_len == 0 {
                return false;
            }

            // 3. Record `rt_skin.comp` + chunked dynamic BLAS builds/refits (if any dynamic tris)
            if active_dyn_chunks > 0 && total_dyn_tris > 0 {
                let spc = RtSkinPush {
                    total_tris: total_dyn_tris,
                    draw_count: draw_count as u32,
                    bone_count,
                    pad1: 0,
                };
                let spc_bytes = std::slice::from_raw_parts(
                    &spc as *const RtSkinPush as *const u8,
                    size_of::<RtSkinPush>(),
                );
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.skin_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.skin_pipe_layout,
                    0,
                    std::slice::from_ref(&self.skin_desc_sets[fi]),
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.skin_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    spc_bytes,
                );
                device.cmd_dispatch(cmd, (total_dyn_tris + 63) / 64, 1, 1);

                // Skin compute -> BLAS build barrier
                let skin_bar = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    )
                    .dst_access_mask(
                        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags2::SHADER_READ
                            | vk::AccessFlags2::SHADER_STORAGE_READ,
                    )];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&skin_bar),
                );

                // Partition chunks into fast batched in-place refits (`UPDATE`) vs safe single-chunk
                // rebuilds (`BUILD`, <= 512 Wave64 WGs in RADV `encode_gfx12` -> zero wave starvation!)
                let dyn_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
                    | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
                let dyn_pos_addr = self.frames[fi].dyn_pos_addr;
                let scratch_addr = self.frames[fi].scratch_addr;
                let upd_stride = self.dyn_update_scratch_stride;

                let mut update_chunks: Vec<(usize, DynChunkSpan)> =
                    Vec::with_capacity(active_dyn_chunks);
                let mut build_chunks: Vec<(usize, DynChunkSpan)> = Vec::new();
                {
                    let fm = &mut self.frames[fi];
                    for (ci, &span) in dyn_spans.iter().take(active_dyn_chunks).enumerate() {
                        let slot = &mut fm.dyn_chunks[ci];
                        let same_topo = slot.valid
                            && slot.is_nocull == span.is_nocull
                            && slot.tri_start == span.tri_start
                            && slot.tri_count == span.tri_count
                            && slot.topo_hash == span.topo_hash;
                        if same_topo && slot.refit_age < 24 {
                            slot.refit_age += 1;
                            update_chunks.push((ci, span));
                        } else {
                            // Stagger initial refit phase by chunk index so periodic quality
                            // refreshes spread smoothly (2-3 chunks/frame) with zero p99 spikes!
                            slot.refit_age = if same_topo { 0 } else { (ci as u32) % 24 };
                            slot.valid = true;
                            slot.is_nocull = span.is_nocull;
                            slot.tri_start = span.tri_start;
                            slot.tri_count = span.tri_count;
                            slot.topo_hash = span.topo_hash;
                            build_chunks.push((ci, span));
                        }
                    }
                    for slot in &mut fm.dyn_chunks[active_dyn_chunks..] {
                        slot.valid = false;
                    }
                }

                let blas_bar = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                    .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .dst_access_mask(
                        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                    )];

                let f = &self.frames[fi];
                let make_chunk_geom = |span: DynChunkSpan| {
                    let tri_desc = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                        .vertex_format(vk::Format::R32G32B32_SFLOAT)
                        .vertex_data(vk::DeviceOrHostAddressConstKHR {
                            device_address: dyn_pos_addr + (span.tri_start as u64) * 48,
                        })
                        .vertex_stride(16)
                        .max_vertex((span.tri_count * 3).saturating_sub(1))
                        .index_type(vk::IndexType::NONE_KHR);
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                        .flags(if span.is_nocull {
                            vk::GeometryFlagsKHR::empty()
                        } else {
                            vk::GeometryFlagsKHR::OPAQUE
                        })
                        .geometry(vk::AccelerationStructureGeometryDataKHR {
                            triangles: tri_desc,
                        })
                };

                // 3a. Batched in-place BVH refits (`UPDATE`)
                for (bi_batch, batch) in update_chunks.chunks(DYN_BLAS_UPDATE_BATCH).enumerate() {
                    if bi_batch > 0 {
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().memory_barriers(&blas_bar),
                        );
                    }
                    let mut geoms: Vec<[vk::AccelerationStructureGeometryKHR<'_>; 1]> =
                        Vec::with_capacity(batch.len());
                    let mut ranges: Vec<[vk::AccelerationStructureBuildRangeInfoKHR; 1]> =
                        Vec::with_capacity(batch.len());
                    for &(_, span) in batch {
                        geoms.push([make_chunk_geom(span)]);
                        ranges.push([vk::AccelerationStructureBuildRangeInfoKHR {
                            primitive_count: span.tri_count,
                            primitive_offset: 0,
                            first_vertex: 0,
                            transform_offset: 0,
                        }]);
                    }
                    let mut bis = Vec::with_capacity(batch.len());
                    let mut range_ptrs: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
                        Vec::with_capacity(batch.len());
                    for (idx, &(ci, _)) in batch.iter().enumerate() {
                        let accel = f.dyn_chunks[ci].accel;
                        bis.push(
                            vk::AccelerationStructureBuildGeometryInfoKHR::default()
                                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                                .flags(dyn_flags)
                                .mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
                                .src_acceleration_structure(accel)
                                .dst_acceleration_structure(accel)
                                .geometries(&geoms[idx])
                                .scratch_data(vk::DeviceOrHostAddressKHR {
                                    device_address: scratch_addr + (idx as u64) * upd_stride,
                                }),
                        );
                        range_ptrs.push(&ranges[idx]);
                    }
                    self.as_loader
                        .cmd_build_acceleration_structures(cmd, &bis, &range_ptrs);
                }

                // 3b. Isolated chunk rebuilds (`BUILD`, <= 4096 tris -> <= 512 Wave64 WGs each)
                if !update_chunks.is_empty() && !build_chunks.is_empty() {
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&blas_bar),
                    );
                }
                for (bi_idx, &(ci, span)) in build_chunks.iter().enumerate() {
                    if bi_idx > 0 {
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().memory_barriers(&blas_bar),
                        );
                    }
                    let geom = [make_chunk_geom(span)];
                    let bi = [vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(dyn_flags)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .dst_acceleration_structure(f.dyn_chunks[ci].accel)
                        .geometries(&geom)
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: scratch_addr,
                        })];
                    let range = [vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: span.tri_count,
                        primitive_offset: 0,
                        first_vertex: 0,
                        transform_offset: 0,
                    }];
                    let range_ptrs: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];
                    self.as_loader
                        .cmd_build_acceleration_structures(cmd, &bi, &range_ptrs);
                }

                // Dynamic BLAS -> TLAS build barrier (also protects shared `scratch_addr`)
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&blas_bar),
                );
            } else {
                for slot in &mut self.frames[fi].dyn_chunks {
                    slot.valid = false;
                }
            }

            let f = &self.frames[fi];

            // 4. Build TLAS
            let tlas_geom = [vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                        .array_of_pointers(false)
                        .data(vk::DeviceOrHostAddressConstKHR {
                            device_address: f.tlas_instances_addr,
                        }),
                })];
            let tlas_bi = [vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .dst_acceleration_structure(f.tlas)
                .geometries(&tlas_geom)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: f.scratch_addr,
                })];
            let tlas_ranges = [vk::AccelerationStructureBuildRangeInfoKHR {
                primitive_count: inst_len as u32,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            }];
            let tlas_range_ptrs: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] =
                [&tlas_ranges];
            self.as_loader
                .cmd_build_acceleration_structures(cmd, &tlas_bi, &tlas_range_ptrs);

            // TLAS build -> Pass 1 fragment ray queries & Pass 1.5 compute ray queries
            let tlas_bar = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::FRAGMENT_SHADER
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&tlas_bar),
            );
            self.frames[fi].last_tlas_hash = tlas_hash;
            self.frames[fi].last_inst_len = inst_len as u32;
            self.frames[fi].last_dyn_tris = total_dyn_tris;

            true
        }
    }

    /// Record Phase 2 Full Path Tracer (`rt_pathtrace.comp`) + Progressive Accumulation +
    /// Edge-Stopping À-Trous Wavelet Denoiser (`rt_pt_denoise.comp`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_pathtrace(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        fi: usize,
        desc_set: vk::DescriptorSet,
        char_desc_set: vk::DescriptorSet,
        main_dyn_off: u32,
        cam_pos: [f32; 3],
        sky_basis: SkyCamBasis,
        time_secs: f32,
        vp_rect: [i32; 4],
        vcfg: &VisualConfig,
        scene_hash: u64,
        force_spp: Option<u32>,
        after_trace_ts: Option<(vk::QueryPool, u32)>,
    ) -> bool {
        unsafe {
            let vw = vp_rect[2].max(0) as u32;
            let vh = vp_rect[3].max(0) as u32;
            if vw == 0 || vh == 0 {
                return self.pt_last_src_is_b;
            }

            let is_forced = force_spp.is_some();
            if is_forced || scene_hash != self.pt_last_hash {
                self.pt_accum_spp = 0;
                self.pt_last_hash = scene_hash;
            }
            let max_accum = if let Some(n) = force_spp {
                n.max(1)
            } else if vcfg.pt_max_accum == 0 {
                u32::MAX
            } else {
                vcfg.pt_max_accum
            };
            self.pt_target_spp = if vcfg.pt_max_accum == 0 && force_spp.is_none() {
                0
            } else {
                max_accum
            };

            if !is_forced && self.pt_accum_spp >= max_accum {
                if let Some((pool, q)) = after_trace_ts {
                    device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, q);
                }
                return self.pt_last_src_is_b;
            }

            let total_to_trace = if let Some(n) = force_spp {
                n.max(1)
            } else {
                vcfg.pt_spp_per_frame
                    .clamp(1, 16)
                    .min(max_accum.saturating_sub(self.pt_accum_spp))
                    .max(1)
            };

            let write_primary = self.pt_accum_spp == 0;
            let pre_bars = [
                rt_img_barrier(
                    self.pt_hdr_a_img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                ),
                rt_img_barrier(
                    self.pt_gbuf_img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                ),
                rt_img_barrier(
                    self.pt_depth_img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                ),
                rt_img_barrier(
                    self.pt_albedo_img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                ),
            ];
            let pre_len = if write_primary { 4 } else { 1 };
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&pre_bars[..pre_len]),
            );

            let sets = [
                self.pt_desc_set,
                self.rt_desc_sets[fi],
                desc_set,
                char_desc_set,
            ];
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pt_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pt_pipe_layout,
                0,
                &sets,
                &[main_dyn_off],
            );

            let sun_tan = vcfg.pt_sun_radius_deg.clamp(0.05, 15.0).to_radians().tan();
            let gx = (vw + 7) / 8;
            let gy_pt = (vh + 3) / 4; // 8x4 native RDNA 4 Wave32 workgroup for rt_pathtrace.comp
            let gy = (vh + 7) / 8;    // 8x8 workgroup for rt_pt_denoise.comp
            let batch_cap = 8u32;
            let mut traced = 0u32;
            while traced < total_to_trace {
                let batch = (total_to_trace - traced).min(batch_cap);
                let start_spp = self.pt_accum_spp;
                let seed_salt = start_spp.wrapping_mul(0x9E37_79B9) ^ (scene_hash as u32);
                let ppc = PtPush {
                    cam_pos_time: [cam_pos[0], cam_pos[1], cam_pos[2], time_secs],
                    cam_fwd_sun_rad: [
                        sky_basis.fwd[0],
                        sky_basis.fwd[1],
                        sky_basis.fwd[2],
                        sun_tan,
                    ],
                    cam_right_sun_int: [
                        sky_basis.right_scaled[0],
                        sky_basis.right_scaled[1],
                        sky_basis.right_scaled[2],
                        vcfg.pt_sun_intensity.max(0.0),
                    ],
                    cam_up_sky_int: [
                        sky_basis.up_scaled[0],
                        sky_basis.up_scaled[1],
                        sky_basis.up_scaled[2],
                        vcfg.pt_sky_intensity.max(0.0),
                    ],
                    vp_rect,
                    counts: [
                        start_spp,
                        batch,
                        vcfg.pt_bounces.clamp(1, 6),
                        self.world_light_count,
                    ],
                    params_a: [
                        vcfg.pt_world_light_scale.max(0.0),
                        vcfg.pt_emissive_scale.max(0.0),
                        vcfg.pt_roughness_bias.clamp(-0.6, 0.6),
                        vcfg.pt_firefly_clamp.clamp(1.0, 100.0),
                    ],
                    params_b: [
                        vcfg.rt_wetness.clamp(0.0, 1.0),
                        4.0,
                        f32::from_bits(seed_salt),
                        0.0,
                    ],
                };
                let ppc_bytes = std::slice::from_raw_parts(
                    &ppc as *const PtPush as *const u8,
                    size_of::<PtPush>(),
                );
                device.cmd_push_constants(
                    cmd,
                    self.pt_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    ppc_bytes,
                );
                device.cmd_dispatch(cmd, gx, gy_pt, 1);
                self.pt_accum_spp = self.pt_accum_spp.saturating_add(batch);
                traced += batch;
                if traced < total_to_trace {
                    let accum_bar = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(
                            vk::AccessFlags2::SHADER_STORAGE_READ
                                | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        )];
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&accum_bar),
                    );
                }
            }

            let post_pt_bars = [
                rt_img_barrier(
                    self.pt_hdr_a_img.image,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
                rt_img_barrier(
                    self.pt_gbuf_img.image,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
                rt_img_barrier(
                    self.pt_depth_img.image,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
                rt_img_barrier(
                    self.pt_albedo_img.image,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
            ];
            let post_len = if write_primary { 4 } else { 1 };
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&post_pt_bars[..post_len]),
            );
            if let Some((pool, q)) = after_trace_ts {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, q);
            }

            let mut src_is_b = false;
            let run_denoise = vcfg.pt_denoise && self.pt_accum_spp < 96;
            if run_denoise {
                let (steps, blend): (&[i32], f32) = if self.pt_accum_spp <= 16 {
                    (&[1, 2, 4], 1.0)
                } else if self.pt_accum_spp <= 48 {
                    let t = ((self.pt_accum_spp as f32 - 16.0) / 32.0).clamp(0.0, 1.0);
                    (&[1, 2], 1.0 - 0.35 * t)
                } else {
                    let t = ((self.pt_accum_spp as f32 - 48.0) / 48.0).clamp(0.0, 1.0);
                    (&[1], 0.65 * (1.0 - t))
                };
                let sigma_l = (2.6 / (self.pt_accum_spp.max(1) as f32).sqrt()).clamp(0.32, 2.6);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pt_denoise_pipe_layout,
                    0,
                    std::slice::from_ref(&self.pt_desc_set),
                    &[],
                );

                // First pass transitions initial dst_img (`pt_hdr_b`) to GENERAL; subsequent passes
                // fuse `prev_dst: GENERAL->READ` and `next_dst: UNDEFINED->GENERAL` into ONE barrier!
                let init_dst = self.pt_hdr_b_img.image;
                let init_bar = [rt_img_barrier(
                    init_dst,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                )];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&init_bar),
                );

                let last_idx = steps.len().saturating_sub(1);
                let mut bound_wide = false;
                for (si, &step) in steps.iter().enumerate() {
                    if step == 1 {
                        device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pt_denoise_lds_pipeline,
                        );
                        bound_wide = false;
                    } else if !bound_wide {
                        device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pt_denoise_wide_pipeline,
                        );
                        bound_wide = true;
                    }

                    let dpc = PtDenoisePush {
                        vp_rect,
                        params: [
                            step as f32,
                            if src_is_b { 1.0 } else { 0.0 },
                            if si == last_idx { blend } else { 1.0 },
                            sigma_l,
                        ],
                    };
                    let dpc_bytes = std::slice::from_raw_parts(
                        &dpc as *const PtDenoisePush as *const u8,
                        size_of::<PtDenoisePush>(),
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.pt_denoise_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        dpc_bytes,
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);

                    let cur_dst = if src_is_b {
                        self.pt_hdr_a_img.image
                    } else {
                        self.pt_hdr_b_img.image
                    };
                    if si < last_idx {
                        let next_dst = if src_is_b {
                            self.pt_hdr_b_img.image
                        } else {
                            self.pt_hdr_a_img.image
                        };
                        let fused = [
                            rt_img_barrier(
                                cur_dst,
                                vk::ImageLayout::GENERAL,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_SAMPLED_READ,
                            ),
                            rt_img_barrier(
                                next_dst,
                                vk::ImageLayout::UNDEFINED,
                                vk::ImageLayout::GENERAL,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::NONE,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            ),
                        ];
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&fused),
                        );
                    } else {
                        let to_read = [rt_img_barrier(
                            cur_dst,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        )];
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                        );
                    }
                    src_is_b = !src_is_b;
                }
            }

            self.pt_last_src_is_b = src_is_b;
            src_is_b
        }
    }

    /// Blit path-traced linear HDR color + exact Reverse-Z depth into Pass 1.
    pub unsafe fn record_pt_blit(&self, device: &ash::Device, cmd: vk::CommandBuffer, src_is_b: bool) {
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pt_blit_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pt_blit_pipe_layout,
                0,
                std::slice::from_ref(&self.pt_desc_set),
                &[],
            );
            let bpc = PtBlitPush {
                params: [if src_is_b { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            };
            let bpc_bytes = std::slice::from_raw_parts(
                &bpc as *const PtBlitPush as *const u8,
                size_of::<PtBlitPush>(),
            );
            device.cmd_push_constants(
                cmd,
                self.pt_blit_pipe_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bpc_bytes,
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
        }
    }

    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for b in self.world_stage_blases.drain(..).flatten() {
                b.destroy(device, &self.as_loader);
            }
            for b in self.world_stage_trans_blases.drain(..).flatten() {
                b.destroy(device, &self.as_loader);
            }
            for b in self.submodel_blases.drain(..).flatten() {
                b.destroy(device, &self.as_loader);
            }
            for f in &self.frames {
                self.as_loader.destroy_acceleration_structure(f.tlas, None);
                for slot in &f.dyn_chunks {
                    self.as_loader
                        .destroy_acceleration_structure(slot.accel, None);
                }
                f.tlas_buf.destroy(device);
                f.dyn_blas_buf.destroy(device);
                f.scratch_buf.destroy(device);
                f.tlas_instances_buf.destroy(device);
                f.geo_table_buf.destroy(device);
                f.dyn_draws_buf.destroy(device);
                f.dyn_attr_buf.destroy(device);
                f.dyn_pos_buf.destroy(device);
            }
            self.world_lights_buf.destroy(device);
            self.world_light_grid_buf.destroy(device);
            self.pt_accum_img.destroy(device);
            self.pt_hdr_a_img.destroy(device);
            self.pt_hdr_b_img.destroy(device);
            self.pt_gbuf_img.destroy(device);
            self.pt_depth_img.destroy(device);
            self.pt_albedo_img.destroy(device);
            device.destroy_pipeline(self.pt_blit_pipeline, None);
            device.destroy_pipeline_layout(self.pt_blit_pipe_layout, None);
            device.destroy_pipeline(self.pt_denoise_lds_pipeline, None);
            device.destroy_pipeline(self.pt_denoise_wide_pipeline, None);
            device.destroy_pipeline_layout(self.pt_denoise_pipe_layout, None);
            device.destroy_pipeline(self.pt_pipeline, None);
            device.destroy_pipeline_layout(self.pt_pipe_layout, None);
            device.destroy_descriptor_pool(self.pt_desc_pool, None);
            device.destroy_descriptor_set_layout(self.pt_desc_layout, None);
            device.destroy_pipeline(self.gi_blur_v_pipeline, None);
            device.destroy_pipeline(self.gi_blur_h_pipeline, None);
            device.destroy_pipeline(self.ao_gi_pipeline, None);
            device.destroy_pipeline_layout(self.ao_gi_pipe_layout, None);
            device.destroy_pipeline(self.skin_pipeline, None);
            device.destroy_pipeline_layout(self.skin_pipe_layout, None);
            device.destroy_descriptor_pool(self.skin_desc_pool, None);
            device.destroy_descriptor_set_layout(self.skin_desc_layout, None);
            device.destroy_descriptor_pool(self.rt_desc_pool, None);
            device.destroy_descriptor_set_layout(self.rt_desc_layout, None);
        }
    }
}

/// Slice skinned opaque (`[0..opaque_tris)`) and nocull (`[opaque_tris..opaque_tris+nocull_tris)`)
/// triangle ranges into bounded `<= DYN_BLAS_CHUNK_TRIS` spans so every dynamic BLAS build stays
/// within a single wave residency window (`<= 512` Wave64 workgroups in RADV `encode_gfx12`).
fn plan_dyn_blas_chunks(
    opaque_tris: u32,
    nocull_tris: u32,
    opaque_hashes: &[u64; MAX_DYN_BLAS_CHUNKS],
    nocull_hashes: &[u64; MAX_DYN_BLAS_CHUNKS],
) -> Vec<DynChunkSpan> {
    let chunk_u32 = DYN_BLAS_CHUNK_TRIS as u32;
    let mut spans = Vec::with_capacity(
        ((opaque_tris + chunk_u32 - 1) / chunk_u32 + (nocull_tris + chunk_u32 - 1) / chunk_u32)
            as usize,
    );
    let mut off = 0u32;
    let mut idx = 0usize;
    while off < opaque_tris && spans.len() < MAX_DYN_BLAS_CHUNKS {
        let cnt = (opaque_tris - off).min(chunk_u32);
        spans.push(DynChunkSpan {
            tri_start: off,
            tri_count: cnt,
            is_nocull: false,
            topo_hash: opaque_hashes[idx.min(MAX_DYN_BLAS_CHUNKS - 1)],
        });
        off += cnt;
        idx += 1;
    }
    let mut noff = 0u32;
    let mut nidx = 0usize;
    while noff < nocull_tris && spans.len() < MAX_DYN_BLAS_CHUNKS {
        let cnt = (nocull_tris - noff).min(chunk_u32);
        spans.push(DynChunkSpan {
            tri_start: opaque_tris + noff,
            tri_count: cnt,
            is_nocull: true,
            topo_hash: nocull_hashes[nidx.min(MAX_DYN_BLAS_CHUNKS - 1)],
        });
        noff += cnt;
        nidx += 1;
    }
    spans
}

/// Build the 32x32x8 GPU spatial WorldLight grid (CSR format) using exact sphere-AABB
/// and half-space plane culling so `rt_pathtrace.comp` evaluates only lights that can
/// physically reach the shading cell. Never drops a light: coarsens cell size if needed.
fn build_rt_light_grid_cpu(lights: &[RtWorldLight]) -> (RtLightGridHeader, Vec<u32>) {
    let mut hdr = RtLightGridHeader {
        grid_min_inv_xy: [0.0; 4],
        grid_dims_inv_z: [0.0; 4],
        cells: [[0u32; 2]; RT_LIGHT_GRID_CELLS],
    };
    if lights.is_empty() {
        return (hdr, Vec::new());
    }

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for wl in lights {
        let r = wl.origin_radius[3].max(1.0);
        for a in 0..3 {
            min_p[a] = min_p[a].min(wl.origin_radius[a] - r);
            max_p[a] = max_p[a].max(wl.origin_radius[a] + r);
        }
    }
    for a in 0..3 {
        min_p[a] -= 1.0;
        max_p[a] += 1.0;
    }

    let span_x = (max_p[0] - min_p[0]).max(1.0);
    let span_y = (max_p[1] - min_p[1]).max(1.0);
    let span_z = (max_p[2] - min_p[2]).max(1.0);
    let mut cell_xy = (span_x.max(span_y) / RT_LIGHT_GRID_X as f32).max(128.0);
    let mut cell_z = (span_z / RT_LIGHT_GRID_Z as f32).max(128.0);

    let mut counts = vec![0u32; RT_LIGHT_GRID_CELLS];
    let mut nx = 1usize;
    let mut ny = 1usize;
    let mut nz = 1usize;
    let mut total_indices = 0usize;

    let light_hits_cell = |wl: &RtWorldLight, x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32| -> bool {
        let ox = wl.origin_radius[0];
        let oy = wl.origin_radius[1];
        let oz = wl.origin_radius[2];
        let r = wl.origin_radius[3];
        let dx = if ox < x0 {
            x0 - ox
        } else if ox > x1 {
            ox - x1
        } else {
            0.0
        };
        let dy = if oy < y0 {
            y0 - oy
        } else if oy > y1 {
            oy - y1
        } else {
            0.0
        };
        let dz = if oz < z0 {
            z0 - oz
        } else if oz > z1 {
            oz - z1
        } else {
            0.0
        };
        if dx * dx + dy * dy + dz * dz >= r * r {
            return false;
        }
        let ltype = (wl.intensity_type[3] + 0.5) as i32;
        if ltype == 0 || ltype == 2 {
            let stop2 = if ltype == 2 {
                (((wl.normal_stop[3].to_bits() >> 16) as u16 as i16) as f32) / 32767.0
            } else {
                0.0
            };
            if ltype == 0 || stop2 >= 0.0 {
                let n = [wl.normal_stop[0], wl.normal_stop[1], wl.normal_stop[2]];
                let px = if n[0] >= 0.0 { x1 } else { x0 };
                let py = if n[1] >= 0.0 { y1 } else { y0 };
                let pz = if n[2] >= 0.0 { z1 } else { z0 };
                let max_dot = (px - ox) * n[0] + (py - oy) * n[1] + (pz - oz) * n[2];
                if max_dot <= 0.0 {
                    return false;
                }
            }
        }
        true
    };

    for attempt in 0..8 {
        if attempt > 0 {
            cell_xy *= 1.5;
            cell_z *= 1.5;
        }
        nx = ((span_x / cell_xy).ceil() as usize).clamp(1, RT_LIGHT_GRID_X);
        ny = ((span_y / cell_xy).ceil() as usize).clamp(1, RT_LIGHT_GRID_Y);
        nz = ((span_z / cell_z).ceil() as usize).clamp(1, RT_LIGHT_GRID_Z);
        let n_cells = nx * ny * nz;
        counts[..n_cells].fill(0);
        total_indices = 0;
        let inv_xy = 1.0 / cell_xy;
        let inv_z = 1.0 / cell_z;

        for wl in lights {
            let r = wl.origin_radius[3];
            let cx0 = (((wl.origin_radius[0] - r - min_p[0]) * inv_xy).floor() as isize)
                .clamp(0, (nx - 1) as isize) as usize;
            let cx1 = (((wl.origin_radius[0] + r - min_p[0]) * inv_xy).floor() as isize)
                .clamp(0, (nx - 1) as isize) as usize;
            let cy0 = (((wl.origin_radius[1] - r - min_p[1]) * inv_xy).floor() as isize)
                .clamp(0, (ny - 1) as isize) as usize;
            let cy1 = (((wl.origin_radius[1] + r - min_p[1]) * inv_xy).floor() as isize)
                .clamp(0, (ny - 1) as isize) as usize;
            let cz0 = (((wl.origin_radius[2] - r - min_p[2]) * inv_z).floor() as isize)
                .clamp(0, (nz - 1) as isize) as usize;
            let cz1 = (((wl.origin_radius[2] + r - min_p[2]) * inv_z).floor() as isize)
                .clamp(0, (nz - 1) as isize) as usize;
            for cz in cz0..=cz1 {
                let z0 = min_p[2] + cz as f32 * cell_z;
                let z1 = z0 + cell_z;
                for cy in cy0..=cy1 {
                    let y0 = min_p[1] + cy as f32 * cell_xy;
                    let y1 = y0 + cell_xy;
                    let row = (cz * ny + cy) * nx;
                    for cx in cx0..=cx1 {
                        let x0 = min_p[0] + cx as f32 * cell_xy;
                        let x1 = x0 + cell_xy;
                        if light_hits_cell(wl, x0, x1, y0, y1, z0, z1) {
                            counts[row + cx] += 1;
                            total_indices += 1;
                        }
                    }
                }
            }
        }
        if total_indices <= MAX_RT_LIGHT_GRID_INDICES || (nx == 1 && ny == 1 && nz == 1) {
            break;
        }
    }

    let n_cells = nx * ny * nz;
    let mut cursor = 0u32;
    for c in 0..n_cells {
        let cnt = counts[c];
        hdr.cells[c] = [cursor, cnt];
        cursor = cursor.saturating_add(cnt);
    }
    let mut indices = vec![0u32; total_indices.min(MAX_RT_LIGHT_GRID_INDICES)];
    let mut write_pos = vec![0u32; n_cells];
    for c in 0..n_cells {
        write_pos[c] = hdr.cells[c][0];
    }

    let inv_xy = 1.0 / cell_xy;
    let inv_z = 1.0 / cell_z;
    for (li, wl) in lights.iter().enumerate() {
        let r = wl.origin_radius[3];
        let cx0 = (((wl.origin_radius[0] - r - min_p[0]) * inv_xy).floor() as isize)
            .clamp(0, (nx - 1) as isize) as usize;
        let cx1 = (((wl.origin_radius[0] + r - min_p[0]) * inv_xy).floor() as isize)
            .clamp(0, (nx - 1) as isize) as usize;
        let cy0 = (((wl.origin_radius[1] - r - min_p[1]) * inv_xy).floor() as isize)
            .clamp(0, (ny - 1) as isize) as usize;
        let cy1 = (((wl.origin_radius[1] + r - min_p[1]) * inv_xy).floor() as isize)
            .clamp(0, (ny - 1) as isize) as usize;
        let cz0 = (((wl.origin_radius[2] - r - min_p[2]) * inv_z).floor() as isize)
            .clamp(0, (nz - 1) as isize) as usize;
        let cz1 = (((wl.origin_radius[2] + r - min_p[2]) * inv_z).floor() as isize)
            .clamp(0, (nz - 1) as isize) as usize;
        for cz in cz0..=cz1 {
            let z0 = min_p[2] + cz as f32 * cell_z;
            let z1 = z0 + cell_z;
            for cy in cy0..=cy1 {
                let y0 = min_p[1] + cy as f32 * cell_xy;
                let y1 = y0 + cell_xy;
                let row = (cz * ny + cy) * nx;
                for cx in cx0..=cx1 {
                    let x0 = min_p[0] + cx as f32 * cell_xy;
                    let x1 = x0 + cell_xy;
                    if light_hits_cell(wl, x0, x1, y0, y1, z0, z1) {
                        let cell_idx = row + cx;
                        let dst = write_pos[cell_idx] as usize;
                        if dst < indices.len() {
                            indices[dst] = li as u32;
                            write_pos[cell_idx] += 1;
                        }
                    }
                }
            }
        }
    }

    hdr.grid_min_inv_xy = [min_p[0], min_p[1], min_p[2], inv_xy];
    hdr.grid_dims_inv_z = [nx as f32, ny as f32, nz as f32, inv_z];
    (hdr, indices)
}

unsafe fn upload_rt_light_grid(lights: &[RtWorldLight], mapped_dst: *mut u8) {
    let (hdr, indices) = build_rt_light_grid_cpu(lights);
    unsafe {
        std::ptr::copy_nonoverlapping(
            &hdr as *const RtLightGridHeader as *const u8,
            mapped_dst,
            size_of::<RtLightGridHeader>(),
        );
        if !indices.is_empty() {
            let idx_dst = mapped_dst.add(size_of::<RtLightGridHeader>()) as *mut u32;
            std::ptr::copy_nonoverlapping(indices.as_ptr(), idx_dst, indices.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_light_grid_culls_range_and_backside_without_dropping_valid_lights() {
        let lights = [
            // Point light at origin, r = 200
            RtWorldLight {
                origin_radius: [0.0, 0.0, 0.0, 200.0],
                intensity_type: [100.0, 100.0, 100.0, 1.0],
                normal_stop: [0.0, 0.0, 1.0, 0.0],
                attn_spot: [0.0, 0.0, 1.0, 1.0],
            },
            // Surface light at (1200, 0, 0) pointing +X, r = 250
            RtWorldLight {
                origin_radius: [1200.0, 0.0, 0.0, 250.0],
                intensity_type: [80.0, 80.0, 80.0, 0.0],
                normal_stop: [1.0, 0.0, 0.0, 0.0],
                attn_spot: [0.0, 0.0, 1.0, 1.0],
            },
        ];
        let (hdr, indices) = build_rt_light_grid_cpu(&lights);
        let nx = hdr.grid_dims_inv_z[0] as usize;
        let ny = hdr.grid_dims_inv_z[1] as usize;
        let nz = hdr.grid_dims_inv_z[2] as usize;
        assert!(nx >= 1 && ny >= 1 && nz >= 1);

        let query = |p: [f32; 3]| -> Vec<u32> {
            let cx = ((p[0] - hdr.grid_min_inv_xy[0]) * hdr.grid_min_inv_xy[3]).floor() as isize;
            let cy = ((p[1] - hdr.grid_min_inv_xy[1]) * hdr.grid_min_inv_xy[3]).floor() as isize;
            let cz = ((p[2] - hdr.grid_min_inv_xy[2]) * hdr.grid_dims_inv_z[3]).floor() as isize;
            if cx < 0 || cy < 0 || cz < 0 || cx >= nx as isize || cy >= ny as isize || cz >= nz as isize {
                return Vec::new();
            }
            let [start, cnt] = hdr.cells[(cz as usize * ny + cy as usize) * nx + cx as usize];
            indices[start as usize..(start + cnt) as usize].to_vec()
        };

        // Near point light: light 0 present, light 1 absent
        assert_eq!(query([50.0, 0.0, 0.0]), vec![0]);
        // In front of surface light (+X): light 1 present, light 0 absent
        assert_eq!(query([1350.0, 0.0, 0.0]), vec![1]);
        // Strictly behind surface light (-X beyond 1 cell): light 1 culled
        assert!(query([960.0, 0.0, 0.0]).is_empty());
    }

    #[test]
    fn dyn_blas_chunk_planner_covers_full_budget_within_slot_limit() {
        let oh = [0xAAu64; MAX_DYN_BLAS_CHUNKS];
        let nh = [0xBBu64; MAX_DYN_BLAS_CHUNKS];

        assert!(plan_dyn_blas_chunks(0, 0, &oh, &nh).is_empty());

        for (op, nc) in [
            (1u32, 0u32),
            (0, 1),
            (4096, 4096),
            (4097, 13),
            (MAX_RT_DYN_TRIS as u32, 0),
            (200_001, 62_143),
            ((MAX_RT_DYN_TRIS - MAX_RT_DYN_NOCULL_TRIS) as u32, MAX_RT_DYN_NOCULL_TRIS as u32),
        ] {
            let spans = plan_dyn_blas_chunks(op, nc, &oh, &nh);
            assert!(spans.len() <= MAX_DYN_BLAS_CHUNKS);
            let mut cursor = 0u32;
            let mut op_sum = 0u32;
            let mut nc_sum = 0u32;
            for s in &spans {
                assert!(s.tri_count > 0 && s.tri_count <= DYN_BLAS_CHUNK_TRIS as u32);
                assert_eq!(s.tri_start, cursor);
                cursor += s.tri_count;
                if s.is_nocull {
                    assert_eq!(s.topo_hash, 0xBB);
                    nc_sum += s.tri_count;
                } else {
                    assert_eq!(s.topo_hash, 0xAA);
                    op_sum += s.tri_count;
                }
            }
            assert_eq!(op_sum, op);
            assert_eq!(nc_sum, nc);
            assert_eq!(cursor, op + nc);
        }
    }
}
