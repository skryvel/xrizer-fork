use super::GraphicsBackend;
use ash::vk::{self, Handle};
use log::warn;
use openvr as vr;
use openxr as xr;
use std::collections::HashSet;
use std::ffi::{CString, c_char};
use std::sync::{LazyLock, Mutex};

struct RealSessionData {
    images: Vec<vk::Image>,
    format: vk::Format,
    pool: vk::CommandPool,
    bufs: Vec<vk::CommandBuffer>,
    overlay_pipeline: Option<PipelineData>,
}

/// Grey staircase drawn instead of the game's image when XRIZER_TEST_PATTERN
/// is set, to measure what the rest of the chain does to known values.
///
/// The bands are *stored byte values* in the swapchain, which is the whole
/// point: they are produced by clearing a UNORM image and then copying it into
/// the sRGB swapchain, and a copy reinterprets bits rather than converting
/// them. So band `i` really is byte `PATTERN_BANDS[i]` on the wire. A pipeline
/// that preserves sRGB shows exactly these values; one that applies an extra
/// linear->sRGB encode shows 128 as ~188, 160 as ~206, and so on - the ramp
/// bunches up against white and the dark end lifts.
mod test_pattern {
    /// Evenly spaced stored values. Evenly spaced is deliberate: correct sRGB
    /// handling renders this as a visually even ramp, and an extra encode
    /// makes it visibly top-heavy even without a side-by-side reference.
    pub const BANDS: [u8; 9] = [0, 32, 64, 96, 128, 160, 192, 224, 255];

    pub fn enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("XRIZER_TEST_PATTERN")
                .map(|v| {
                    let v = v.trim().to_ascii_lowercase();
                    v == "1" || v == "true"
                })
                .unwrap_or(false)
        })
    }
}

/// Reads a small block of the texture the game submits straight back to the
/// CPU and logs the raw bytes, so "is the game handing us a bright image?" can
/// be answered with numbers instead of an impression of a headset panel.
///
/// The values logged are the bytes as the game wrote them, before anything
/// downstream touches them, so they can be compared directly against the same
/// pixels in a desktop screenshot.
mod pixel_sample {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Roughly every five seconds at 90Hz. Each sample reads the whole eye
    /// image back and stalls the queue, so this is deliberately infrequent.
    const INTERVAL: u64 = 450;

    /// Distribution of one channel across the whole submitted image. The
    /// percentiles are the point: a game rendering a normal scene puts p1 near
    /// 0 and p99 near 255, because real frames contain something near black and
    /// something near white. A washed out source shows it as a lifted floor -
    /// p1 well above 0 - and that needs no reference image to interpret.
    pub struct Stats {
        pub min: u8,
        pub p1: u8,
        pub p50: u8,
        pub p99: u8,
        pub max: u8,
        pub mean: f64,
    }

    impl std::fmt::Debug for Stats {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                f,
                "min {} p1 {} median {} p99 {} max {} mean {:.1}",
                self.min, self.p1, self.p50, self.p99, self.max, self.mean
            )
        }
    }

    /// Builds Stats from a 256-bin histogram.
    pub fn stats(hist: &[u64; 256], total: u64) -> Stats {
        let at = |frac: f64| -> u8 {
            let target = (total as f64 * frac) as u64;
            let mut seen = 0u64;
            for (v, count) in hist.iter().enumerate() {
                seen += count;
                if seen >= target {
                    return v as u8;
                }
            }
            255
        };
        let sum: u64 = hist
            .iter()
            .enumerate()
            .map(|(v, c)| v as u64 * c)
            .sum();
        Stats {
            min: hist.iter().position(|c| *c > 0).unwrap_or(0) as u8,
            p1: at(0.01),
            p50: at(0.50),
            p99: at(0.99),
            max: hist.iter().rposition(|c| *c > 0).unwrap_or(0) as u8,
            mean: sum as f64 / total.max(1) as f64,
        }
    }

    pub fn enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("XRIZER_SAMPLE_PIXELS")
                .map(|v| {
                    let v = v.trim().to_ascii_lowercase();
                    v == "1" || v == "true"
                })
                .unwrap_or(false)
        })
    }

    /// The readback assumes four bytes per pixel with alpha last, so anything
    /// else has to be turned away rather than silently misread.
    pub fn is_supported_format(format: ash::vk::Format) -> bool {
        matches!(
            format,
            ash::vk::Format::R8G8B8A8_UNORM
                | ash::vk::Format::R8G8B8A8_SRGB
                | ash::vk::Format::B8G8R8A8_UNORM
                | ash::vk::Format::B8G8R8A8_SRGB
        )
    }

    pub fn warn_unsupported_once(format: ash::vk::Format) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            log::warn!("XRIZER_SAMPLE_PIXELS cannot read back {format:?} - only 8-bit RGBA/BGRA");
        });
    }

    pub fn due() -> bool {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        COUNT.fetch_add(1, Ordering::Relaxed).is_multiple_of(INTERVAL)
    }
}

/// Host-visible staging buffer for pixel_sample readback.
struct SampleBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
}

/// Single-sample staging image used to resolve a multisampled game texture
/// before it is copied into the swapchain.
///
/// vkCmdResolveImage requires the source and destination to have the *same*
/// format (VUID-vkCmdResolveImage-srcImage-01386) and the destination to be
/// single sampled (VUID-vkCmdResolveImage-dstImage-00259). The swapchain is
/// neither: it is the sRGB sibling of the game's format, because that is what
/// makes the runtime interpret the game's already gamma-encoded bits
/// correctly. Resolving straight into it is undefined behaviour, and in
/// practice drivers apply an extra linear->sRGB encode, which washes the image
/// out. So resolve into this image, which matches the game's format exactly,
/// and then do a plain copy into the swapchain - a copy only requires
/// size-compatible formats and reinterprets the bits without conversion,
/// exactly like the non-multisampled path.
struct ResolveScratch {
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    extent: vk::Extent3D,
}

pub struct VulkanData {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family_index: u32,
    real_data: Option<RealSessionData>,
    stage: Option<super::vulkan_stage::StageRenderer>,
    stage_failed: bool,
    /// Lazily created on the first multisampled submit. Two array layers, one
    /// per eye: each eye is recorded and submitted in its own command buffer
    /// with no synchronisation between them, so they must not share storage.
    resolve_scratch: Mutex<Option<ResolveScratch>>,
    /// One array layer per band of the XRIZER_TEST_PATTERN staircase. Unused
    /// unless the pattern is turned on.
    pattern_image: Mutex<Option<ResolveScratch>>,
    /// Readback staging for XRIZER_SAMPLE_PIXELS. Unused unless it is set.
    sample_buffer: Mutex<Option<SampleBuffer>>,
}

impl Drop for VulkanData {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
        }
        // Must happen before a temporary session destroys the device below.
        self.stage.take();
        for cache in [&self.resolve_scratch, &self.pattern_image] {
            if let Some(scratch) = cache.lock().unwrap().take() {
                unsafe {
                    self.device.destroy_image(scratch.image, None);
                    self.device.free_memory(scratch.memory, None);
                }
            }
        }
        if let Some(sample) = self.sample_buffer.lock().unwrap().take() {
            unsafe {
                self.device.destroy_buffer(sample.buffer, None);
                self.device.free_memory(sample.memory, None);
            }
        }
        match &self.real_data {
            // Temporary session - we created these handles, so let's destroy them
            None => unsafe {
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            },
            // Real session - the handles come from the app, only destroy the command pool we created
            Some(data) => unsafe {
                self.device.destroy_command_pool(data.pool, None);
                if let Some(data) = &data.overlay_pipeline {
                    self.device.destroy_pipeline(data.pipeline, None);
                    self.device.destroy_pipeline_layout(data.layout, None);
                    self.device.destroy_render_pass(data.renderpass, None);
                    self.device.destroy_descriptor_pool(data.pool, None);
                    self.device.destroy_sampler(data.sampler, None);
                }
            },
        }
    }
}

impl GraphicsBackend for VulkanData {
    type Api = xr::Vulkan;
    type OpenVrTexture = *const vr::VRVulkanTextureData_t;
    type NiceFormat = vk::Format;

    #[inline]
    fn to_nice_format(format: u32) -> Self::NiceFormat {
        vk::Format::from_raw(format as _)
    }

    fn session_create_info(&self) -> <Self::Api as openxr::Graphics>::SessionCreateInfo {
        let queue_families = unsafe {
            self.instance
                .get_physical_device_queue_family_properties(self.physical_device)
        };
        let family = queue_families[self.queue_family_index as usize];
        let queue_index = (0..family.queue_count)
            .find(|idx| {
                let queue = unsafe { self.device.get_device_queue(self.queue_family_index, *idx) };
                queue == self.queue
            })
            .unwrap_or_else(|| {
                panic!(
                    "Could not find queue index for queue {:?} in family {}",
                    self.queue, self.queue_family_index
                )
            });

        xr::vulkan::SessionCreateInfo {
            instance: self.instance.handle().as_raw() as _,
            physical_device: self.physical_device.as_raw() as _,
            device: self.device.handle().as_raw() as _,
            queue_family_index: self.queue_family_index,
            queue_index,
        }
    }

    fn get_texture(texture: &vr::Texture_t) -> Option<Self::OpenVrTexture> {
        if !texture.handle.is_null() {
            Some(texture.handle.cast())
        } else {
            None
        }
    }
    fn store_swapchain_images(&mut self, images: Vec<u64>, format: u32) {
        let images: Vec<vk::Image> = images.into_iter().map(vk::Image::from_raw).collect();
        let pool = unsafe {
            self.device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                        .queue_family_index(self.queue_family_index),
                    None,
                )
                .unwrap()
        };
        let bufs = unsafe {
            self.device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        // We have to copy 2 eyes per swapchain image
                        .command_buffer_count(images.len() as u32 * 2),
                )
                .unwrap()
        };

        if let Some(data) = self.real_data.replace(RealSessionData {
            images,
            format: vk::Format::from_raw(format as _),
            pool,
            bufs,
            overlay_pipeline: Default::default(),
        }) {
            unsafe {
                self.device.destroy_command_pool(data.pool, None);
            }
        }
    }

    fn raw_swapchain_info_for_texture(
        &self,
        texture: *const vr::VRVulkanTextureData_t,
        bounds: vr::VRTextureBounds_t,
        color_space: vr::EColorSpace,
    ) -> xr::SwapchainCreateInfo<Self::Api> {
        let texture = unsafe { texture.as_ref() }.unwrap();
        let (extent, _) = texture_extent_from_bounds(texture, bounds);
        xr::SwapchainCreateInfo {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT
                | xr::SwapchainUsageFlags::TRANSFER_DST,
            format: get_colorspace_corrected_format(
                vk::Format::from_raw(texture.m_nFormat as _),
                color_space,
            )
            .as_raw() as _,
            // We only ever transfer into the swapchain, never render to it, so
            // it must be single sampled: a resolve requires a single sampled
            // destination, and a copy requires the sample counts to match.
            sample_count: 1,
            width: extent.width,
            height: extent.height,
            face_count: 1,
            array_size: 2,
            mip_count: 1,
        }
    }

    fn copy_texture_to_swapchain(
        &self,
        eye: vr::EVREye,
        texture: *const vr::VRVulkanTextureData_t,
        color_space: vr::EColorSpace,
        bounds: vr::VRTextureBounds_t,
        image_index: usize,
        submit_flags: vr::EVRSubmitFlags,
    ) -> xr::Extent2Di {
        let (texture, array_data) =
            if (submit_flags & vr::EVRSubmitFlags::VulkanTextureWithArrayData).0 > 0 {
                let data = unsafe { &*texture.cast::<vr::VRVulkanTextureArrayData_t>() };
                (&data._base, Some(data))
            } else {
                (unsafe { &*texture }, None)
            };

        let raw_format = vk::Format::from_raw(texture.m_nFormat as _);
        // Multisampled images cannot be copied to a buffer, and the resolve
        // happens later in the command buffer, so only plain textures can be
        // sampled here.
        let sampling = pixel_sample::enabled()
            && texture.m_nSampleCount <= 1
            && eye == vr::EVREye::Left
            && pixel_sample::due();
        let sampled: std::cell::Cell<Option<(u32, u32)>> = std::cell::Cell::new(None);

        let data = self.real_data.as_ref().unwrap();
        let swapchain_image = data.images[image_index];
        let buf = data.bufs[2 * image_index + eye as usize];

        let (extent, offset) = texture_extent_from_bounds(texture, bounds);
        log::trace!("{eye:?} extent: {extent:?} | bounds: {bounds:?}");

        self.record_commands(buf, || unsafe {
            // transition swapchain image to TRANSFER_DST
            let swapchain_res = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: eye as u32,
                layer_count: 1,
            };

            self.device.cmd_pipeline_barrier(
                buf,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier {
                    src_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                    old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    image: swapchain_image,
                    subresource_range: swapchain_res,
                    ..Default::default()
                }],
            );

            // transfer image
            let subresource = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };

            let game_image = vk::Image::from_raw(texture.m_nImage);
            let game_layer = array_data.map(|d| d.m_unArrayIndex).unwrap_or(0);

            let copy = vk::ImageResolve {
                src_subresource: vk::ImageSubresourceLayers {
                    base_array_layer: game_layer,
                    ..subresource
                },
                src_offset: offset,
                dst_subresource: vk::ImageSubresourceLayers {
                    base_array_layer: eye as u32,
                    ..subresource
                },
                dst_offset: vk::Offset3D::default(),
                extent,
            };

            // Replaces the game's image entirely, but still has to leave the
            // swapchain image in the layout the barrier below expects, so it
            // sits in the chain rather than returning early.
            let drew_pattern = test_pattern::enabled()
                && self.draw_test_pattern(buf, swapchain_image, eye, extent);

            let game_format = get_colorspace_corrected_format(raw_format, color_space);

            // A multisampled texture has to be resolved, and a resolve cannot
            // convert formats - see ResolveScratch for why that matters here.
            let scratch = (!drew_pattern && texture.m_nSampleCount > 1)
                .then(|| {
                    self.owned_image(
                        &self.resolve_scratch,
                        raw_format,
                        extent,
                        2,
                        "MSAA resolve",
                    )
                })
                .flatten();

            if drew_pattern {
                log_test_pattern_once();
            } else {
                log_submit_path(
                    raw_format,
                    game_format,
                    data.format,
                    texture.m_nSampleCount,
                    color_space,
                    scratch.is_some(),
                );
            }

            if drew_pattern {
                // Nothing else to write - the pattern is already in place.
            } else if let Some(scratch) = scratch {
                let scratch_res = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: eye as u32,
                    layer_count: 1,
                };

                // Contents are fully overwritten by the resolve, so the
                // previous frame's data does not need preserving.
                self.device.cmd_pipeline_barrier(
                    buf,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier {
                        src_access_mask: vk::AccessFlags::empty(),
                        dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                        old_layout: vk::ImageLayout::UNDEFINED,
                        new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        image: scratch,
                        subresource_range: scratch_res,
                        ..Default::default()
                    }],
                );

                self.device.cmd_resolve_image(
                    buf,
                    game_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    scratch,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[copy],
                );

                self.device.cmd_pipeline_barrier(
                    buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier {
                        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                        dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                        old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        image: scratch,
                        subresource_range: scratch_res,
                        ..Default::default()
                    }],
                );

                // Reinterprets the bits rather than converting them, which is
                // what we want: the game's texels are already gamma encoded.
                self.device.cmd_copy_image(
                    buf,
                    scratch,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    swapchain_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageCopy {
                        src_subresource: copy.dst_subresource,
                        src_offset: vk::Offset3D::default(),
                        dst_subresource: copy.dst_subresource,
                        dst_offset: vk::Offset3D::default(),
                        extent,
                    }],
                );
            } else if texture.m_nSampleCount > 1 {
                // Couldn't get a staging image, so resolve straight into the
                // swapchain. Out of spec when the formats differ, but a picture
                // with the wrong gamma beats no picture at all.
                self.device.cmd_resolve_image(
                    buf,
                    game_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    swapchain_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[copy],
                );
            } else if data.format != game_format {
                let end_img_offset = vk::Offset3D {
                    x: extent.width as _,
                    y: extent.height as _,
                    z: 1,
                };
                self.device.cmd_blit_image(
                    buf,
                    game_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    swapchain_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageBlit {
                        src_subresource: copy.src_subresource,
                        src_offsets: [copy.src_offset, end_img_offset],
                        dst_subresource: copy.dst_subresource,
                        dst_offsets: [copy.dst_offset, end_img_offset],
                    }],
                    vk::Filter::NEAREST,
                );
            } else {
                self.device.cmd_copy_image(
                    buf,
                    game_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    swapchain_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[
                        // SAFETY: ImageResolve and ImageCopy have the same fields and layout.
                        #[allow(unused_unsafe, clippy::missing_transmute_annotations)]
                        unsafe {
                            std::mem::transmute(copy)
                        },
                    ],
                );
            }

            if sampling {
                sampled.set(
                    self.record_pixel_sample(buf, game_image, game_layer, offset, extent, raw_format),
                );
            }

            // transition swapchain image back to OPTIMAL
            self.device.cmd_pipeline_barrier(
                buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier {
                    src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::empty(),
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    image: swapchain_image,
                    subresource_range: swapchain_res,
                    ..Default::default()
                }],
            );
        });

        if let Some((w, h)) = sampled.get() {
            self.log_pixel_sample(raw_format, w, h, eye);
        }

        xr::Extent2Di {
            width: extent.width as _,
            height: extent.height as _,
        }
    }

    fn srgba_swapchain_format(&self) -> Option<<Self::Api as xr::Graphics>::Format> {
        Some(vk::Format::R8G8B8A8_SRGB.as_raw() as _)
    }

    fn render_stage(
        &mut self,
        model: &std::sync::Arc<crate::stage::StageModel>,
        image: &u64,
        extent: xr::Extent2Di,
        views: &[xr::View; 2],
    ) -> bool {
        let model_id = std::sync::Arc::as_ptr(model) as usize;
        if self
            .stage
            .as_ref()
            .is_some_and(|s| s.model_id() != model_id)
        {
            // A different stage model was set; rebuild.
            self.stage = None;
            self.stage_failed = false;
        }
        if self.stage.is_none() {
            if self.stage_failed {
                return false;
            }
            match super::vulkan_stage::StageRenderer::new(
                self,
                model,
                model_id,
                vk::Format::R8G8B8A8_SRGB,
                vk::Extent2D {
                    width: extent.width as u32,
                    height: extent.height as u32,
                },
            ) {
                Some(r) => self.stage = Some(r),
                None => {
                    warn!("Failed to create stage renderer");
                    self.stage_failed = true;
                    return false;
                }
            }
        }
        self.stage
            .as_mut()
            .unwrap()
            .render(vk::Image::from_raw(*image), views)
    }

    fn upload_rgba_pixels(&self, image: u64, extent: xr::Extent2Di, data: &[u8]) -> bool {
        let image = vk::Image::from_raw(image);
        let device = &self.device;

        unsafe {
            let Ok(buffer) = device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(data.len() as u64)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            ) else {
                return false;
            };
            let reqs = device.get_buffer_memory_requirements(buffer);
            let props = self
                .instance
                .get_physical_device_memory_properties(self.physical_device);
            let mem_type = (0..props.memory_type_count).find(|i| {
                (reqs.memory_type_bits & (1 << i)) != 0
                    && props.memory_types[*i as usize].property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
            });
            let Some(mem_type) = mem_type else {
                device.destroy_buffer(buffer, None);
                return false;
            };
            let Ok(memory) = device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mem_type),
                None,
            ) else {
                device.destroy_buffer(buffer, None);
                return false;
            };
            let cleanup = |pool: Option<vk::CommandPool>| {
                if let Some(pool) = pool {
                    device.destroy_command_pool(pool, None);
                }
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            };
            if device.bind_buffer_memory(buffer, memory, 0).is_err() {
                cleanup(None);
                return false;
            }
            let Ok(ptr) = device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            else {
                cleanup(None);
                return false;
            };
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast(), data.len());
            device.unmap_memory(memory);

            let Ok(pool) = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family_index),
                None,
            ) else {
                cleanup(None);
                return false;
            };
            let Ok(bufs) = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            ) else {
                cleanup(Some(pool));
                return false;
            };
            let buf = bufs[0];

            let subresource_range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            self.record_commands(buf, || {
                self.device.cmd_pipeline_barrier(
                    buf,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier {
                        src_access_mask: vk::AccessFlags::empty(),
                        dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                        old_layout: vk::ImageLayout::UNDEFINED,
                        new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        image,
                        subresource_range,
                        ..Default::default()
                    }],
                );
                self.device.cmd_copy_buffer_to_image(
                    buf,
                    buffer,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D::default(),
                        image_extent: vk::Extent3D {
                            width: extent.width as u32,
                            height: extent.height as u32,
                            depth: 1,
                        },
                    }],
                );
                self.device.cmd_pipeline_barrier(
                    buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier {
                        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                        dst_access_mask: vk::AccessFlags::empty(),
                        old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        image,
                        subresource_range,
                        ..Default::default()
                    }],
                );
            });
            // The staging buffer must outlive the copy; this is a one-time
            // upload, so a queue stall is acceptable.
            let _ = device.queue_wait_idle(self.queue);
            cleanup(Some(pool));
        }
        true
    }

    fn copy_overlay_to_swapchain(
        &mut self,
        texture: *const vr::VRVulkanTextureData_t,
        bounds: vr::VRTextureBounds_t,
        image_index: usize,
    ) -> xr::Extent2Di {
        let mut data = self.real_data.as_ref().unwrap();
        let buf = data.bufs[image_index];
        let texture = unsafe { texture.as_ref() }.unwrap();
        let (extent, offset) = texture_extent_from_bounds(texture, bounds);
        let rect = vk::Rect2D {
            offset: vk::Offset2D {
                x: offset.x,
                y: offset.y,
            },
            extent: vk::Extent2D {
                width: extent.width,
                height: extent.height,
            },
        };
        let pipeline_data = match &data.overlay_pipeline {
            Some(d) => {
                assert_eq!(
                    d.image_format, data.format,
                    "Overlay image format unexpectedly changed"
                );
                d
            }
            None => {
                self.real_data.as_mut().unwrap().overlay_pipeline = Some(PipelineData::new(
                    &self.device,
                    vk::Format::from_raw(texture.m_nFormat as _),
                    data.format,
                    texture.m_nSampleCount,
                    &data.images,
                ));
                data = self.real_data.as_ref().unwrap();
                data.overlay_pipeline.as_ref().unwrap()
            }
        };

        let swapchain_view = pipeline_data.image_views[image_index];
        let game_view = unsafe {
            self.device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(vk::Image::from_raw(texture.m_nImage))
                        .format(vk::Format::from_raw(texture.m_nFormat as _))
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .components(vk::ComponentMapping::default())
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
                .unwrap()
        };
        let fb = unsafe {
            self.device
                .create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pipeline_data.renderpass)
                        .attachments(&[game_view, swapchain_view])
                        .width(texture.m_nWidth)
                        .height(texture.m_nHeight)
                        .layers(1),
                    None,
                )
                .unwrap()
        };

        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(pipeline_data.set)
                    .dst_binding(0)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&[vk::DescriptorImageInfo {
                        sampler: pipeline_data.sampler,
                        image_view: game_view,
                        image_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    }])],
                &[],
            )
        }

        self.record_commands(buf, || unsafe {
            self.device.cmd_bind_pipeline(
                buf,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_data.pipeline,
            );
            self.device.cmd_set_viewport(
                buf,
                0,
                &[vk::Viewport {
                    width: extent.width as f32,
                    height: extent.height as f32,
                    x: 0.0,
                    y: 0.0,
                    min_depth: 0.0,
                    max_depth: 0.0,
                }],
            );
            self.device.cmd_set_scissor(buf, 0, &[rect]);
            self.device.cmd_bind_descriptor_sets(
                buf,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_data.layout,
                0,
                &[pipeline_data.set],
                &[],
            );
            let pc = [bounds.uMin, bounds.uMax, bounds.vMin, bounds.vMax];
            self.device.cmd_push_constants(
                buf,
                pipeline_data.layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                pc.align_to().1,
            );
            self.device.cmd_begin_render_pass(
                buf,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(pipeline_data.renderpass)
                    .framebuffer(fb)
                    .render_area(rect),
                vk::SubpassContents::INLINE,
            );
            self.device.cmd_draw(buf, 4, 1, 0, 0);

            self.device.cmd_end_render_pass(buf);
        });

        unsafe {
            self.device.destroy_framebuffer(fb, None);
            self.device.destroy_image_view(game_view, None);
        }

        xr::Extent2Di {
            width: extent.width as _,
            height: extent.height as _,
        }
    }
}
impl VulkanData {
    /// Returns a host-visible buffer of at least `size` bytes, creating it if
    /// the cached one is too small.
    fn readback_buffer(&self, size: vk::DeviceSize) -> Option<vk::Buffer> {
        let mut cached = self.sample_buffer.lock().unwrap();
        if let Some(existing) = cached.as_ref()
            && existing.size >= size
        {
            return Some(existing.buffer);
        }

        if let Some(old) = cached.take() {
            unsafe {
                self.device.device_wait_idle().unwrap();
                self.device.destroy_buffer(old.buffer, None);
                self.device.free_memory(old.memory, None);
            }
        }

        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .inspect_err(|e| warn!("Couldn't create pixel readback buffer: {e}"))
        .ok()?;

        let memory = (|| unsafe {
            let reqs = self.device.get_buffer_memory_requirements(buffer);
            let props = self
                .instance
                .get_physical_device_memory_properties(self.physical_device);
            let wanted =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem_type = (0..props.memory_type_count).find(|i| {
                (reqs.memory_type_bits & (1 << i)) != 0
                    && props.memory_types[*i as usize]
                        .property_flags
                        .contains(wanted)
            })?;
            let mem = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(mem_type),
                    None,
                )
                .ok()?;
            match self.device.bind_buffer_memory(buffer, mem, 0) {
                Ok(()) => Some(mem),
                Err(_) => {
                    self.device.free_memory(mem, None);
                    None
                }
            }
        })();

        let Some(memory) = memory else {
            warn!("Couldn't allocate host-visible memory for pixel readback");
            unsafe { self.device.destroy_buffer(buffer, None) };
            return None;
        };

        *cached = Some(SampleBuffer {
            buffer,
            memory,
            size,
        });
        Some(buffer)
    }

    /// Records a copy of a small centred block of the game's texture into the
    /// readback buffer. Returns the block size actually copied, or None if the
    /// sample could not be set up.
    fn record_pixel_sample(
        &self,
        buf: vk::CommandBuffer,
        game_image: vk::Image,
        game_layer: u32,
        offset: vk::Offset3D,
        extent: vk::Extent3D,
        format: vk::Format,
    ) -> Option<(u32, u32)> {
        if !pixel_sample::is_supported_format(format) {
            pixel_sample::warn_unsupported_once(format);
            return None;
        }
        let (w, h) = (extent.width, extent.height);
        if w == 0 || h == 0 {
            return None;
        }
        let buffer = self.readback_buffer((w as vk::DeviceSize) * (h as vk::DeviceSize) * 4)?;

        unsafe {
            self.device.cmd_copy_image_to_buffer(
                buf,
                game_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: game_layer,
                        layer_count: 1,
                    },
                    image_offset: offset,
                    image_extent: extent,
                }],
            );
        }
        Some((w, h))
    }

    /// Waits for the submitted work, then reads the sampled block back and
    /// logs it. Must only be called after the command buffer holding the
    /// matching record_pixel_sample has been submitted.
    fn log_pixel_sample(&self, format: vk::Format, w: u32, h: u32, eye: vr::EVREye) {
        let cached = self.sample_buffer.lock().unwrap();
        let Some(sample) = cached.as_ref() else {
            return;
        };

        // record_commands submits without a fence, so this is what makes the
        // copy visible to the host.
        unsafe { self.device.device_wait_idle() }
            .inspect_err(|e| warn!("Pixel sample wait failed: {e}"))
            .ok();

        let count = w as usize * h as usize;
        let ptr = match unsafe {
            self.device.map_memory(
                sample.memory,
                0,
                (count * 4) as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )
        } {
            Ok(ptr) => ptr.cast::<u8>(),
            Err(e) => {
                warn!("Couldn't map pixel readback buffer: {e}");
                return;
            }
        };
        let bytes = unsafe { std::slice::from_raw_parts(ptr, count * 4) };

        // Which byte holds which channel. Both orderings put alpha last.
        let (ri, gi, bi) = match format {
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => (2, 1, 0),
            _ => (0, 1, 2),
        };

        let mut hists = [[0u64; 256]; 4];
        for px in bytes.as_chunks::<4>().0 {
            for (c, idx) in [ri, gi, bi, 3].into_iter().enumerate() {
                hists[c][px[idx] as usize] += 1;
            }
        }

        unsafe { self.device.unmap_memory(sample.memory) };

        let total = count as u64;
        let [r, g, b, a] = hists.each_ref().map(|h| pixel_sample::stats(h, total));
        log::info!(
            "Pixel sample {eye:?}, whole {w}x{h} {format:?} image:\n  \
             R: {r:?}\n  G: {g:?}\n  B: {b:?}\n  A: {a:?}"
        );
    }

    /// Draws the XRIZER_TEST_PATTERN staircase into `swapchain_image` for one    /// Draws the XRIZER_TEST_PATTERN staircase into `swapchain_image` for one
    /// eye. Returns false if the pattern image could not be made, in which case
    /// the caller should fall back to the game's image.
    ///
    /// Each band is a cleared array layer of a UNORM image copied into the
    /// swapchain. A clear on a UNORM format stores `value/255` back as exactly
    /// `value`, and the copy moves those bytes without converting them, so the
    /// band really does land on the wire as the byte we asked for.
    fn draw_test_pattern(
        &self,
        buf: vk::CommandBuffer,
        swapchain_image: vk::Image,
        eye: vr::EVREye,
        extent: vk::Extent3D,
    ) -> bool {
        let bands = test_pattern::BANDS.len() as u32;
        let band_width = extent.width / bands;
        // Top half is drawn with alpha 255, bottom half with alpha 0, same grey
        // values. If anything downstream misreads alpha, the two halves stop
        // matching and it is visible without a second run to compare against.
        let top = extent.height / 2;
        if band_width == 0 || top == 0 {
            return false;
        }
        let band_extent = vk::Extent3D {
            width: band_width,
            height: extent.height,
            depth: 1,
        };

        // Greyscale, so the swapchain's component order does not matter and a
        // single RGBA image works for both RGBA and BGRA swapchains.
        let Some(pattern) = self.owned_image(
            &self.pattern_image,
            vk::Format::R8G8B8A8_UNORM,
            band_extent,
            bands * 2,
            "test pattern",
        ) else {
            return false;
        };

        let all_bands = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: bands * 2,
        };

        unsafe {
            self.device.cmd_pipeline_barrier(
                buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier {
                    src_access_mask: vk::AccessFlags::empty(),
                    dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    image: pattern,
                    subresource_range: all_bands,
                    ..Default::default()
                }],
            );

            for (i, value) in test_pattern::BANDS.iter().enumerate() {
                let v = *value as f32 / 255.0;
                for (half, alpha) in [(0, 1.0), (bands, 0.0)] {
                    self.device.cmd_clear_color_image(
                        buf,
                        pattern,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue {
                            float32: [v, v, v, alpha],
                        },
                        &[vk::ImageSubresourceRange {
                            base_array_layer: half + i as u32,
                            layer_count: 1,
                            ..all_bands
                        }],
                    );
                }
            }

            self.device.cmd_pipeline_barrier(
                buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier {
                    src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image: pattern,
                    subresource_range: all_bands,
                    ..Default::default()
                }],
            );

            let regions: Vec<vk::ImageCopy> = (0..bands)
                .flat_map(|i| {
                    // (source layer, destination row, rows) for each half.
                    [(i, 0, top), (bands + i, top, extent.height - top)].map(
                        |(layer, y, rows)| vk::ImageCopy {
                            src_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: layer,
                                layer_count: 1,
                            },
                            src_offset: vk::Offset3D::default(),
                            dst_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: eye as u32,
                                layer_count: 1,
                            },
                            dst_offset: vk::Offset3D {
                                x: (i * band_width) as i32,
                                y: y as i32,
                                z: 0,
                            },
                            extent: vk::Extent3D {
                                width: band_width,
                                height: rows,
                                depth: 1,
                            },
                        },
                    )
                })
                .collect();

            self.device.cmd_copy_image(
                buf,
                pattern,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                swapchain_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        true
    }

    /// Returns a single-sample image we own, matching `format` at `extent` with
    /// `layers` array layers, creating (or recreating) it if the one in `cache`
    /// does not match. Returns None if allocation fails, in which case the
    /// caller must fall back to something that does not need it.
    fn owned_image(
        &self,
        cache: &Mutex<Option<ResolveScratch>>,
        format: vk::Format,
        extent: vk::Extent3D,
        layers: u32,
        label: &str,
    ) -> Option<vk::Image> {
        let mut cached = cache.lock().unwrap();
        if let Some(scratch) = cached.as_ref()
            && scratch.format == format
            && scratch.extent == extent
        {
            return Some(scratch.image);
        }

        if let Some(old) = cached.take() {
            unsafe {
                self.device.device_wait_idle().unwrap();
                self.device.destroy_image(old.image, None);
                self.device.free_memory(old.memory, None);
            }
        }

        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(extent)
                    .mip_levels(1)
                    .array_layers(layers)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .inspect_err(|e| warn!("Couldn't create {label} image ({format:?}): {e}"))
        .ok()?;

        let memory = (|| unsafe {
            let reqs = self.device.get_image_memory_requirements(image);
            let props = self
                .instance
                .get_physical_device_memory_properties(self.physical_device);
            let mem_type = (0..props.memory_type_count).find(|i| {
                (reqs.memory_type_bits & (1 << i)) != 0
                    && props.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })?;
            let mem = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(mem_type),
                    None,
                )
                .ok()?;
            match self.device.bind_image_memory(image, mem, 0) {
                Ok(()) => Some(mem),
                Err(_) => {
                    self.device.free_memory(mem, None);
                    None
                }
            }
        })();

        let Some(memory) = memory else {
            warn!("Couldn't allocate memory for {label} image");
            unsafe { self.device.destroy_image(image, None) };
            return None;
        };

        log::info!(
            "Created {label} image: {}x{} x{layers} layers, format = {format:?}",
            extent.width,
            extent.height
        );
        *cached = Some(ResolveScratch {
            image,
            memory,
            format,
            extent,
        });
        Some(image)
    }

    pub fn record_commands(&self, buf: vk::CommandBuffer, cmds: impl FnOnce()) {
        unsafe {
            self.device
                .begin_command_buffer(
                    buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();
        }

        cmds();

        unsafe {
            self.device.end_command_buffer(buf).unwrap();

            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[buf])],
                    vk::Fence::null(),
                )
                .unwrap();
        }
    }

    pub fn new(data: &vr::VRVulkanTextureData_t) -> Self {
        let entry = new_entry();
        let instance = unsafe {
            ash::Instance::load(
                entry.static_fn(),
                vk::Instance::from_raw(data.m_pInstance as _),
            )
        };
        let device = unsafe {
            ash::Device::load(
                instance.fp_v1_0(),
                vk::Device::from_raw(data.m_pDevice as _),
            )
        };

        Self {
            _entry: entry,
            instance,
            physical_device: vk::PhysicalDevice::from_raw(data.m_pPhysicalDevice as _),
            device,
            queue: vk::Queue::from_raw(data.m_pQueue as _),
            queue_family_index: data.m_nQueueFamilyIndex,
            real_data: Default::default(),
            stage: None,
            stage_failed: false,
            resolve_scratch: Default::default(),
            pattern_image: Default::default(),
            sample_buffer: Default::default(),
        }
    }

    pub fn new_temporary(xr_instance: &xr::Instance, system_id: xr::SystemId) -> Self {
        let entry = new_entry();

        let inst_exts = xr_instance
            .vulkan_legacy_instance_extensions(system_id)
            .unwrap();
        let inst_exts: Vec<CString> = inst_exts
            .split_ascii_whitespace()
            .map(|ext| CString::new(ext).unwrap())
            .collect();
        let inst_exts: Vec<*const c_char> = inst_exts.iter().map(|ext| ext.as_ptr()).collect();

        let instance = unsafe {
            entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(
                            &vk::ApplicationInfo::default()
                                .api_version(vk::API_VERSION_1_0)
                                .application_name(c"XRizer temporary session"),
                        )
                        .enabled_extension_names(&inst_exts),
                    None,
                )
                .expect("Failed to create temporary Vulkan instance")
        };

        let physical_device = vk::PhysicalDevice::from_raw(unsafe {
            xr_instance
                .vulkan_graphics_device(system_id, instance.handle().as_raw() as _)
                .expect("Failed to get temporary Vulkan physical device") as _
        });
        let dev_exts = xr_instance
            .vulkan_legacy_device_extensions(system_id)
            .unwrap();
        let dev_exts: Vec<CString> = dev_exts
            .split_ascii_whitespace()
            .map(|ext| CString::new(ext).unwrap())
            .collect();
        let dev_exts: Vec<*const c_char> = dev_exts.iter().map(|ext| ext.as_ptr()).collect();

        // find whatever graphics queue family
        let queue_family_index =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) }
                .into_iter()
                .enumerate()
                .find_map(|(idx, family)| {
                    (family.queue_flags.contains(vk::QueueFlags::GRAPHICS)).then_some(idx)
                })
                .unwrap() as u32;

        let device = unsafe {
            instance
                .create_device(
                    physical_device,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(std::slice::from_ref(
                            &vk::DeviceQueueCreateInfo::default()
                                .queue_family_index(queue_family_index)
                                .queue_priorities(&[1.0]),
                        ))
                        .enabled_extension_names(&dev_exts),
                    None,
                )
                .expect("Could not create temporary vulkan device")
        };

        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            queue_family_index,
            real_data: Default::default(),
            stage: None,
            stage_failed: false,
            resolve_scratch: Default::default(),
            pattern_image: Default::default(),
            sample_buffer: Default::default(),
        }
    }
}

struct PipelineData {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    renderpass: vk::RenderPass,
    image_views: Vec<vk::ImageView>,
    image_format: vk::Format,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    sampler: vk::Sampler,
}

impl PipelineData {
    fn new(
        device: &ash::Device,
        source_format: vk::Format,
        target_format: vk::Format,
        sample_count: u32,
        images: &[vk::Image],
    ) -> Self {
        let samples = match sample_count {
            1 => vk::SampleCountFlags::TYPE_1,
            2 => vk::SampleCountFlags::TYPE_2,
            4 => vk::SampleCountFlags::TYPE_4,
            8 => vk::SampleCountFlags::TYPE_8,
            16 => vk::SampleCountFlags::TYPE_16,
            32 => vk::SampleCountFlags::TYPE_32,
            64 => vk::SampleCountFlags::TYPE_64,
            other => {
                warn!("unexpected sample count {other} for pipeline - using 1");
                vk::SampleCountFlags::TYPE_1
            }
        };
        let attachments = [
            // game image
            vk::AttachmentDescription {
                format: source_format,
                samples,
                load_op: vk::AttachmentLoadOp::LOAD,
                store_op: vk::AttachmentStoreOp::DONT_CARE,
                initial_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                ..Default::default()
            },
            // swapchain image
            vk::AttachmentDescription {
                format: target_format,
                samples,
                load_op: vk::AttachmentLoadOp::DONT_CARE,
                store_op: vk::AttachmentStoreOp::STORE,
                initial_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                final_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                ..Default::default()
            },
        ];

        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .input_attachments(&[vk::AttachmentReference {
                attachment: 0,
                layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }])
            .color_attachments(&[vk::AttachmentReference {
                attachment: 1,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            }]);
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(std::slice::from_ref(&subpass));

        let renderpass = unsafe { device.create_render_pass(&info, None).unwrap() };

        let load_module = |stage, bytes| {
            struct ShaderModule<'a>(&'a ash::Device, vk::ShaderModule);
            impl Drop for ShaderModule<'_> {
                fn drop(&mut self) {
                    unsafe {
                        self.0.destroy_shader_module(self.1, None);
                    }
                }
            }

            let module = unsafe {
                device
                    .create_shader_module(
                        &vk::ShaderModuleCreateInfo::default()
                            .code(&ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap()),
                        None,
                    )
                    .unwrap()
            };

            (
                ShaderModule(device, module),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main"),
            )
        };

        let (_vert_module, vert_stage) = load_module(
            vk::ShaderStageFlags::VERTEX,
            &include_bytes!(concat!(env!("OUT_DIR"), "/vert_overlay.spv"))[..],
        );
        let (_frag_module, frag_stage) = load_module(
            vk::ShaderStageFlags::FRAGMENT,
            &include_bytes!(concat!(env!("OUT_DIR"), "/frag_overlay.spv"))[..],
        );

        let decode: vk::Bool32 = needs_srgb_decode(source_format, target_format).into();
        let decode_bytes = decode.to_ne_bytes();
        let decode_entry = vk::SpecializationMapEntry::default()
            .constant_id(0)
            .offset(0)
            .size(size_of::<vk::Bool32>());
        let decode_spec = vk::SpecializationInfo::default()
            .map_entries(std::slice::from_ref(&decode_entry))
            .data(&decode_bytes);
        let frag_stage = frag_stage.specialization_info(&decode_spec);

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);

        let set_layout = unsafe {
            device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .bindings(std::slice::from_ref(&binding)),
                    None,
                )
                .unwrap()
        };
        let pool = unsafe {
            device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&[vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                            descriptor_count: 1,
                        }]),
                    None,
                )
                .unwrap()
        };
        let set = unsafe {
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[set_layout]),
                )
                .unwrap()[0]
        };

        let texture_coordinates_pc = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<[f32; 4]>() as u32,
        };
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&set_layout))
                        .push_constant_ranges(&[texture_coordinates_pc]),
                    None,
                )
                .unwrap()
        };

        let stages = [vert_stage, frag_stage];
        let input_state = Default::default();
        let assembly_state = vk::PipelineInputAssemblyStateCreateInfo {
            topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
            ..Default::default()
        };
        let tess_state = Default::default();
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast_state = vk::PipelineRasterizationStateCreateInfo::default()
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0)
            .depth_bias_enable(false);
        let multi_state = vk::PipelineMultisampleStateCreateInfo::default();
        let depth_state = vk::PipelineDepthStencilStateCreateInfo::default();
        let blend = vk::PipelineColorBlendAttachmentState {
            blend_enable: vk::FALSE,
            color_write_mask: vk::ColorComponentFlags::RGBA,
            ..Default::default()
        };
        let blend_state = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&blend));
        let d_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&d_states);

        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input_state)
            .input_assembly_state(&assembly_state)
            .tessellation_state(&tess_state)
            .viewport_state(&viewport_state)
            .rasterization_state(&rast_state)
            .multisample_state(&multi_state)
            .depth_stencil_state(&depth_state)
            .color_blend_state(&blend_state)
            .dynamic_state(&dynamic)
            .render_pass(renderpass)
            .subpass(0)
            .layout(pipeline_layout)
            .base_pipeline_handle(vk::Pipeline::null())
            .base_pipeline_index(-1);

        let pipeline = unsafe {
            device
                .create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&pipeline_info),
                    None,
                )
                .unwrap()[0]
        };

        let image_views = images
            .iter()
            .copied()
            .map(|img| unsafe {
                device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(img)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(target_format)
                            .components(vk::ComponentMapping::default())
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                        None,
                    )
                    .unwrap()
            })
            .collect();

        let sampler = unsafe {
            device
                .create_sampler(&vk::SamplerCreateInfo::default(), None)
                .unwrap()
        };

        Self {
            pipeline,
            layout: pipeline_layout,
            renderpass,
            image_views,
            image_format: target_format,
            pool,
            set,
            sampler,
        }
    }
}

/// Announces the test pattern once, loudly, so a log from a patterned run is
/// never mistaken for a normal one.
fn log_test_pattern_once() {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        log::warn!(
            "XRIZER_TEST_PATTERN is set: replacing the game's image with a grey \
             staircase of stored values {:?}. Top half has alpha 255, bottom half \
             alpha 0. Unset it to see the game again.",
            test_pattern::BANDS
        );
    });
}

/// Logs how a submitted texture is getting into the swapchain, once for each
/// distinct configuration. Games change this at runtime (antialiasing
/// settings, resolution changes), so it is keyed on the whole tuple rather
/// than logged a single time.
fn log_submit_path(
    raw_format: vk::Format,
    corrected_format: vk::Format,
    swapchain_format: vk::Format,
    sample_count: u32,
    color_space: vr::EColorSpace,
    resolving_via_scratch: bool,
) {
    /// (raw format, corrected format, swapchain format, samples, via scratch)
    type PathKey = (i32, i32, i32, u32, bool);
    static SEEN: LazyLock<Mutex<HashSet<PathKey>>> = LazyLock::new(Mutex::default);
    let key = (
        raw_format.as_raw(),
        corrected_format.as_raw(),
        swapchain_format.as_raw(),
        sample_count,
        resolving_via_scratch,
    );
    if !SEEN.lock().unwrap().insert(key) {
        return;
    }

    let path = if resolving_via_scratch {
        "resolve to staging image, then copy (no color conversion)"
    } else if sample_count > 1 {
        "resolve directly into swapchain (FORMAT MISMATCH - colors may be too bright)"
    } else if swapchain_format != corrected_format {
        "blit (applies color conversion - colors may be too bright)"
    } else {
        "copy (no color conversion)"
    };

    log::info!(
        "Submitting {raw_format:?} x{sample_count} samples ({color_space:?}) -> \
         swapchain {swapchain_format:?} [wanted {corrected_format:?}]: {path}"
    );
}

#[inline]
fn is_srgb(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB | vk::Format::BC3_SRGB_BLOCK
    )
}

/// The overlay is sampled through a view with the app's raw format, so a UNORM
/// source holding sRGB data has to be decoded in the shader. Using an sRGB view
/// instead would need VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT on the app's image.
fn needs_srgb_decode(source: vk::Format, target: vk::Format) -> bool {
    is_srgb(target) && !is_srgb(source)
}

fn get_colorspace_corrected_format(format: vk::Format, color_space: vr::EColorSpace) -> vk::Format {
    static UNSUPPORTED: LazyLock<Mutex<HashSet<vk::Format>>> = LazyLock::new(Mutex::default);
    // https://github.com/ValveSoftware/openvr/wiki/Vulkan#image-formats
    match color_space {
        vr::EColorSpace::Auto | vr::EColorSpace::Gamma => match format {
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_SRGB,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_SRGB,
            vk::Format::BC3_SRGB_BLOCK => format,
            _ => {
                if UNSUPPORTED.lock().unwrap().insert(format) {
                    warn!("Unhandled texture format: {format:?}");
                }
                format
            }
        },
        vr::EColorSpace::Linear => todo!("Linear colorspace not implemented yet"),
    }
}

fn texture_extent_from_bounds(
    texture: &vr::VRVulkanTextureData_t,
    bounds: vr::VRTextureBounds_t,
) -> (vk::Extent3D, vk::Offset3D) {
    let width_min = bounds.uMin * texture.m_nWidth as f32;
    let width_max = bounds.uMax * texture.m_nWidth as f32;
    let height_min = bounds.vMin * texture.m_nHeight as f32;
    let height_max = bounds.vMax * texture.m_nHeight as f32;

    (
        vk::Extent3D {
            width: (width_max - width_min).abs() as u32,
            height: (height_max - height_min).abs() as u32,
            depth: 1,
        },
        vk::Offset3D {
            x: width_min.min(width_max) as i32,
            y: height_min.min(height_max) as i32,
            z: 0,
        },
    )
}

fn new_entry() -> ash::Entry {
    #[cfg(not(test))]
    unsafe {
        ash::Entry::load().unwrap()
    }

    #[cfg(test)]
    unsafe {
        ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: fakexr::vulkan::get_instance_proc_addr,
        })
    }
}

#[cfg(test)]
mod srgb_decode_tests {
    use super::*;

    #[test]
    fn decodes_only_when_the_view_leaves_it_encoded() {
        assert!(needs_srgb_decode(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_SRGB
        ));
        assert!(needs_srgb_decode(
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::B8G8R8A8_SRGB
        ));
    }

    #[test]
    fn leaves_matching_formats_alone() {
        // The view already decodes, so decoding again would darken the image.
        assert!(!needs_srgb_decode(
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::R8G8B8A8_SRGB
        ));
        // No encode on write, so there is nothing to cancel.
        assert!(!needs_srgb_decode(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM
        ));
    }
}
