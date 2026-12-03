//! Vulkan renderer for compositor stage override models (SetStageOverride_Async).
//!
//! Renders a loaded StageModel into a two-layer (one per eye) swapchain image
//! that the compositor submits as an extra projection layer while the app has
//! faded to the grid. The model transform is baked into the vertex buffer, the
//! render settings tint/vignette are applied in the fragment shader, and
//! single-channel (BC4) textures are broadcast to RGB with an image view
//! swizzle.

use crate::stage::{StageModel, StageTextureFormat, StageVertex};
use ash::vk::{self, Handle};
use glam::{Mat4, Quat, Vec3};
use log::warn;
use openxr as xr;
use std::collections::HashMap;

const NEAR_Z: f32 = 0.05;
const FAR_Z: f32 = 100.0;
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

/// Push constant layout shared by stage.vert/stage.frag: mat4 viewProj,
/// then vec4 primary, vec4 secondary, vec4 vignette params for the fragment
/// stage. 112 bytes total, within the 128 byte minimum limit.
const FRAG_PC_OFFSET: u32 = 64;
const FRAG_PC_SIZE: u32 = 48;

pub struct StageRenderer {
    device: ash::Device,
    queue: vk::Queue,
    /// Identifies the model this renderer was built for (an Arc pointer
    /// address), so a new stage override triggers a rebuild.
    model_id: usize,
    color_format: vk::Format,
    extent: vk::Extent2D,

    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    renderpass: vk::RenderPass,
    desc_pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    sampler: vk::Sampler,

    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,
    index_count: u32,

    texture_image: vk::Image,
    texture_memory: vk::DeviceMemory,
    texture_view: vk::ImageView,

    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_views: [vk::ImageView; 2],

    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,

    frag_pc: [f32; 12],

    /// (swapchain image, eye) -> attachment view + framebuffer
    framebuffers: HashMap<(u64, u32), (vk::ImageView, vk::Framebuffer)>,
}

struct MemoryProps {
    props: vk::PhysicalDeviceMemoryProperties,
}

impl MemoryProps {
    fn find(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.props.memory_type_count).find(|i| {
            (type_bits & (1 << i)) != 0
                && self.props.memory_types[*i as usize]
                    .property_flags
                    .contains(flags)
        })
    }
}

impl StageRenderer {
    pub fn model_id(&self) -> usize {
        self.model_id
    }

    /// Builds all static resources for a model. Returns None (with a warning)
    /// on any failure; the caller should not retry for the same model.
    pub fn new(
        data: &super::VulkanData,
        model: &StageModel,
        model_id: usize,
        color_format: vk::Format,
        extent: vk::Extent2D,
    ) -> Option<Self> {
        let instance = &data.instance;
        let physical_device = data.physical_device;
        let device = &data.device;
        let queue = data.queue;
        let queue_family_index = data.queue_family_index;
        let memory = MemoryProps {
            props: unsafe { instance.get_physical_device_memory_properties(physical_device) },
        };

        // Guard against BC-incapable devices (basically nonexistent on desktop).
        if let Some(tex) = &model.texture {
            let features = unsafe {
                instance.get_physical_device_format_properties(
                    physical_device,
                    texture_vk_format(tex.format),
                )
            };
            if !features
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            {
                warn!("Stage texture format {:?} not sampleable", tex.format);
                return None;
            }
        }

        let device = device.clone();
        let mut guard = CleanupGuard {
            device: device.clone(),
            resources: Vec::new(),
        };

        // Mesh, with the stage transform baked in.
        let t = &model.transform.m;
        let transform = Mat4::from_cols_array_2d(&[
            [t[0][0], t[1][0], t[2][0], 0.0],
            [t[0][1], t[1][1], t[2][1], 0.0],
            [t[0][2], t[1][2], t[2][2], 0.0],
            [t[0][3], t[1][3], t[2][3], 1.0],
        ]);
        let vertices: Vec<StageVertex> = model
            .vertices
            .iter()
            .map(|v| StageVertex {
                position: transform
                    .transform_point3(Vec3::from_array(v.position))
                    .to_array(),
                uv: v.uv,
            })
            .collect();

        let (vertex_buffer, vertex_memory) = create_buffer_with_data(
            &device,
            &memory,
            &mut guard,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            as_bytes(&vertices),
        )?;
        let (index_buffer, index_memory) = create_buffer_with_data(
            &device,
            &memory,
            &mut guard,
            vk::BufferUsageFlags::INDEX_BUFFER,
            as_bytes(&model.indices),
        )?;

        let cmd_pool = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                        .queue_family_index(queue_family_index),
                    None,
                )
                .ok()?
        };
        guard.push(Resource::CommandPool(cmd_pool));
        let cmd_buf = unsafe {
            device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .ok()?[0]
        };

        // Texture (or a 1x1 white fallback so the pipeline is uniform).
        let (texture_image, texture_memory, texture_view) = match &model.texture {
            Some(tex) => {
                let format = texture_vk_format(tex.format);
                let image = unsafe {
                    device
                        .create_image(
                            &vk::ImageCreateInfo::default()
                                .image_type(vk::ImageType::TYPE_2D)
                                .format(format)
                                .extent(vk::Extent3D {
                                    width: tex.width,
                                    height: tex.height,
                                    depth: 1,
                                })
                                .mip_levels(tex.mips.len() as u32)
                                .array_layers(1)
                                .samples(vk::SampleCountFlags::TYPE_1)
                                .tiling(vk::ImageTiling::OPTIMAL)
                                .usage(
                                    vk::ImageUsageFlags::TRANSFER_DST
                                        | vk::ImageUsageFlags::SAMPLED,
                                )
                                .initial_layout(vk::ImageLayout::UNDEFINED),
                            None,
                        )
                        .ok()?
                };
                guard.push(Resource::Image(image));
                let mem = bind_image_memory(&device, &memory, &mut guard, image)?;

                // Stage the compressed data and copy each mip.
                let (staging, staging_mem) = create_buffer_with_data(
                    &device,
                    &memory,
                    &mut guard,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    &tex.data,
                )?;
                let regions: Vec<vk::BufferImageCopy> = tex
                    .mips
                    .iter()
                    .enumerate()
                    .map(|(level, mip)| vk::BufferImageCopy {
                        buffer_offset: mip.offset as u64,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level as u32,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D::default(),
                        image_extent: vk::Extent3D {
                            width: mip.width,
                            height: mip.height,
                            depth: 1,
                        },
                    })
                    .collect();

                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: tex.mips.len() as u32,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                record_and_submit(&device, queue, cmd_buf, || unsafe {
                    device.cmd_pipeline_barrier(
                        cmd_buf,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[vk::ImageMemoryBarrier {
                            dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                            old_layout: vk::ImageLayout::UNDEFINED,
                            new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            image,
                            subresource_range: range,
                            ..Default::default()
                        }],
                    );
                    device.cmd_copy_buffer_to_image(
                        cmd_buf,
                        staging,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &regions,
                    );
                    device.cmd_pipeline_barrier(
                        cmd_buf,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[vk::ImageMemoryBarrier {
                            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                            dst_access_mask: vk::AccessFlags::SHADER_READ,
                            old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            image,
                            subresource_range: range,
                            ..Default::default()
                        }],
                    );
                })?;
                unsafe {
                    let _ = device.queue_wait_idle(queue);
                    device.destroy_buffer(staging, None);
                    device.free_memory(staging_mem, None);
                }
                guard.forget(Resource::Buffer(staging));
                guard.forget(Resource::Memory(staging_mem));

                let components = if tex.format.is_single_channel() {
                    vk::ComponentMapping {
                        r: vk::ComponentSwizzle::R,
                        g: vk::ComponentSwizzle::R,
                        b: vk::ComponentSwizzle::R,
                        a: vk::ComponentSwizzle::ONE,
                    }
                } else {
                    vk::ComponentMapping::default()
                };
                let view = unsafe {
                    device
                        .create_image_view(
                            &vk::ImageViewCreateInfo::default()
                                .image(image)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(format)
                                .components(components)
                                .subresource_range(range),
                            None,
                        )
                        .ok()?
                };
                guard.push(Resource::ImageView(view));
                (image, mem, view)
            }
            None => {
                let image = unsafe {
                    device
                        .create_image(
                            &vk::ImageCreateInfo::default()
                                .image_type(vk::ImageType::TYPE_2D)
                                .format(vk::Format::R8G8B8A8_UNORM)
                                .extent(vk::Extent3D {
                                    width: 1,
                                    height: 1,
                                    depth: 1,
                                })
                                .mip_levels(1)
                                .array_layers(1)
                                .samples(vk::SampleCountFlags::TYPE_1)
                                .tiling(vk::ImageTiling::OPTIMAL)
                                .usage(
                                    vk::ImageUsageFlags::TRANSFER_DST
                                        | vk::ImageUsageFlags::SAMPLED,
                                )
                                .initial_layout(vk::ImageLayout::UNDEFINED),
                            None,
                        )
                        .ok()?
                };
                guard.push(Resource::Image(image));
                let mem = bind_image_memory(&device, &memory, &mut guard, image)?;
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                record_and_submit(&device, queue, cmd_buf, || unsafe {
                    device.cmd_pipeline_barrier(
                        cmd_buf,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[vk::ImageMemoryBarrier {
                            dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                            old_layout: vk::ImageLayout::UNDEFINED,
                            new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            image,
                            subresource_range: range,
                            ..Default::default()
                        }],
                    );
                    device.cmd_clear_color_image(
                        cmd_buf,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue { float32: [1.0; 4] },
                        &[range],
                    );
                    device.cmd_pipeline_barrier(
                        cmd_buf,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[vk::ImageMemoryBarrier {
                            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                            dst_access_mask: vk::AccessFlags::SHADER_READ,
                            old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            image,
                            subresource_range: range,
                            ..Default::default()
                        }],
                    );
                })?;
                unsafe {
                    let _ = device.queue_wait_idle(queue);
                }
                let view = unsafe {
                    device
                        .create_image_view(
                            &vk::ImageViewCreateInfo::default()
                                .image(image)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(vk::Format::R8G8B8A8_UNORM)
                                .subresource_range(range),
                            None,
                        )
                        .ok()?
                };
                guard.push(Resource::ImageView(view));
                (image, mem, view)
            }
        };

        // Depth, one array layer per eye.
        let depth_image = unsafe {
            device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(DEPTH_FORMAT)
                        .extent(vk::Extent3D {
                            width: extent.width,
                            height: extent.height,
                            depth: 1,
                        })
                        .mip_levels(1)
                        .array_layers(2)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )
                .ok()?
        };
        guard.push(Resource::Image(depth_image));
        let depth_memory = bind_image_memory(&device, &memory, &mut guard, depth_image)?;
        let mut depth_views = [vk::ImageView::null(); 2];
        for (eye, view) in depth_views.iter_mut().enumerate() {
            *view = unsafe {
                device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(depth_image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(DEPTH_FORMAT)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: eye as u32,
                                layer_count: 1,
                            }),
                        None,
                    )
                    .ok()?
            };
            guard.push(Resource::ImageView(*view));
        }

        // Render pass: clear color to the secondary (vignette) color, clear
        // depth; leave the color image in COLOR_ATTACHMENT_OPTIMAL as the
        // OpenXR runtime expects.
        let attachments = [
            vk::AttachmentDescription {
                format: color_format,
                samples: vk::SampleCountFlags::TYPE_1,
                load_op: vk::AttachmentLoadOp::CLEAR,
                store_op: vk::AttachmentStoreOp::STORE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                final_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                ..Default::default()
            },
            vk::AttachmentDescription {
                format: DEPTH_FORMAT,
                samples: vk::SampleCountFlags::TYPE_1,
                load_op: vk::AttachmentLoadOp::CLEAR,
                store_op: vk::AttachmentStoreOp::DONT_CARE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                final_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                ..Default::default()
            },
        ];
        let color_ref = vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        };
        let depth_ref = vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(std::slice::from_ref(&color_ref))
            .depth_stencil_attachment(&depth_ref);
        let renderpass = unsafe {
            device
                .create_render_pass(
                    &vk::RenderPassCreateInfo::default()
                        .attachments(&attachments)
                        .subpasses(std::slice::from_ref(&subpass)),
                    None,
                )
                .ok()?
        };
        guard.push(Resource::RenderPass(renderpass));

        // Descriptors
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
                .ok()?
        };
        guard.push(Resource::DescriptorSetLayout(set_layout));
        let desc_pool = unsafe {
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
                .ok()?
        };
        guard.push(Resource::DescriptorPool(desc_pool));
        let set = unsafe {
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&[set_layout]),
                )
                .ok()?[0]
        };
        let sampler = unsafe {
            device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                        .max_lod(vk::LOD_CLAMP_NONE),
                    None,
                )
                .ok()?
        };
        guard.push(Resource::Sampler(sampler));
        unsafe {
            device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&[vk::DescriptorImageInfo {
                        sampler,
                        image_view: texture_view,
                        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    }])],
                &[],
            );
        }

        // Pipeline
        let load_module = |bytes: &[u8]| unsafe {
            device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default()
                        .code(&ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap()),
                    None,
                )
                .ok()
        };
        let vert_module =
            load_module(&include_bytes!(concat!(env!("OUT_DIR"), "/vert_stage.spv"))[..])?;
        let frag_module =
            load_module(&include_bytes!(concat!(env!("OUT_DIR"), "/frag_stage.spv"))[..]);
        let Some(frag_module) = frag_module else {
            unsafe { device.destroy_shader_module(vert_module, None) };
            return None;
        };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_module)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_module)
                .name(c"main"),
        ];

        let pc_ranges = [
            vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: 0,
                size: FRAG_PC_OFFSET,
            },
            vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
                offset: FRAG_PC_OFFSET,
                size: FRAG_PC_SIZE,
            },
        ];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&set_layout))
                    .push_constant_ranges(&pc_ranges),
                None,
            )
        };
        let layout = match layout {
            Ok(l) => l,
            Err(_) => {
                unsafe {
                    device.destroy_shader_module(vert_module, None);
                    device.destroy_shader_module(frag_module, None);
                }
                return None;
            }
        };
        guard.push(Resource::PipelineLayout(layout));

        let vertex_binding = vk::VertexInputBindingDescription {
            binding: 0,
            stride: std::mem::size_of::<StageVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        };
        let vertex_attrs = [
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
        ];
        let input_state = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(std::slice::from_ref(&vertex_binding))
            .vertex_attribute_descriptions(&vertex_attrs);
        let assembly_state = vk::PipelineInputAssemblyStateCreateInfo {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            ..Default::default()
        };
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        // Cull nothing: correctness over the tiny perf win, and it sidesteps
        // winding convention mismatches between OBJ and our Y-flipped
        // projection.
        let rast_state = vk::PipelineRasterizationStateCreateInfo::default()
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multi_state = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_state = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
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
            .viewport_state(&viewport_state)
            .rasterization_state(&rast_state)
            .multisample_state(&multi_state)
            .depth_stencil_state(&depth_state)
            .color_blend_state(&blend_state)
            .dynamic_state(&dynamic)
            .render_pass(renderpass)
            .subpass(0)
            .layout(layout);
        let pipeline = unsafe {
            device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&pipeline_info),
                None,
            )
        };
        unsafe {
            device.destroy_shader_module(vert_module, None);
            device.destroy_shader_module(frag_module, None);
        }
        let pipeline = match pipeline {
            Ok(p) => p[0],
            Err(_) => return None,
        };
        guard.push(Resource::Pipeline(pipeline));

        let fence = unsafe {
            device
                .create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
                .ok()?
        };

        let s = &model.settings;
        let frag_pc = [
            s.m_PrimaryColor.r,
            s.m_PrimaryColor.g,
            s.m_PrimaryColor.b,
            s.m_PrimaryColor.a,
            s.m_SecondaryColor.r,
            s.m_SecondaryColor.g,
            s.m_SecondaryColor.b,
            s.m_SecondaryColor.a,
            s.m_flVignetteInnerRadius,
            s.m_flVignetteOuterRadius,
            0.0,
            0.0,
        ];

        guard.disarm();
        Some(Self {
            device,
            queue,
            model_id,
            color_format,
            extent,
            pipeline,
            layout,
            set_layout,
            renderpass,
            desc_pool,
            set,
            sampler,
            vertex_buffer,
            vertex_memory,
            index_buffer,
            index_memory,
            index_count: model.indices.len() as u32,
            texture_image,
            texture_memory,
            texture_view,
            depth_image,
            depth_memory,
            depth_views,
            cmd_pool,
            cmd_buf,
            fence,
            frag_pc,
            framebuffers: HashMap::new(),
        })
    }

    /// Renders both eyes of the stage into the given two-layer swapchain image.
    pub fn render(&mut self, image: vk::Image, views: &[xr::View; 2]) -> bool {
        let device = &self.device;
        unsafe {
            if device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .is_err()
                || device.reset_fences(&[self.fence]).is_err()
            {
                return false;
            }
        }

        // Get or create per-eye framebuffers for this swapchain image.
        for eye in 0..2u32 {
            if self.framebuffers.contains_key(&(image.as_raw(), eye)) {
                continue;
            }
            let view = unsafe {
                let Ok(view) = device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(self.color_format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: eye,
                            layer_count: 1,
                        }),
                    None,
                ) else {
                    return false;
                };
                view
            };
            let fb = unsafe {
                let attachments = [view, self.depth_views[eye as usize]];
                match device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(self.renderpass)
                        .attachments(&attachments)
                        .width(self.extent.width)
                        .height(self.extent.height)
                        .layers(1),
                    None,
                ) {
                    Ok(fb) => fb,
                    Err(_) => {
                        device.destroy_image_view(view, None);
                        return false;
                    }
                }
            };
            self.framebuffers.insert((image.as_raw(), eye), (view, fb));
        }

        let buf = self.cmd_buf;
        unsafe {
            if device
                .begin_command_buffer(
                    buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .is_err()
            {
                return false;
            }

            for (eye, view) in views.iter().enumerate() {
                let (_, fb) = self.framebuffers[&(image.as_raw(), eye as u32)];
                let clear = [
                    vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [self.frag_pc[4], self.frag_pc[5], self.frag_pc[6], 1.0],
                        },
                    },
                    vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 1.0,
                            stencil: 0,
                        },
                    },
                ];
                device.cmd_begin_render_pass(
                    buf,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(self.renderpass)
                        .framebuffer(fb)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D::default(),
                            extent: self.extent,
                        })
                        .clear_values(&clear),
                    vk::SubpassContents::INLINE,
                );
                device.cmd_bind_pipeline(buf, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
                device.cmd_set_viewport(
                    buf,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: self.extent.width as f32,
                        height: self.extent.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                device.cmd_set_scissor(
                    buf,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: self.extent,
                    }],
                );
                device.cmd_bind_descriptor_sets(
                    buf,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.layout,
                    0,
                    &[self.set],
                    &[],
                );
                device.cmd_bind_vertex_buffers(buf, 0, &[self.vertex_buffer], &[0]);
                device.cmd_bind_index_buffer(buf, self.index_buffer, 0, vk::IndexType::UINT32);

                let view_proj = projection_from_fov(&view.fov) * view_matrix(&view.pose);
                let cols = view_proj.to_cols_array();
                device.cmd_push_constants(
                    buf,
                    self.layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    cols.align_to().1,
                );
                device.cmd_push_constants(
                    buf,
                    self.layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    FRAG_PC_OFFSET,
                    self.frag_pc.align_to().1,
                );
                device.cmd_draw_indexed(buf, self.index_count, 1, 0, 0, 0);
                device.cmd_end_render_pass(buf);
            }

            if device.end_command_buffer(buf).is_err() {
                return false;
            }
            if device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[buf])],
                    self.fence,
                )
                .is_err()
            {
                return false;
            }
        }
        true
    }
}

impl Drop for StageRenderer {
    fn drop(&mut self) {
        let device = &self.device;
        unsafe {
            let _ = device.wait_for_fences(&[self.fence], true, u64::MAX);
            for (view, fb) in self.framebuffers.values() {
                device.destroy_framebuffer(*fb, None);
                device.destroy_image_view(*view, None);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.cmd_pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_descriptor_pool(self.desc_pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_render_pass(self.renderpass, None);
            for view in self.depth_views {
                device.destroy_image_view(view, None);
            }
            device.destroy_image(self.depth_image, None);
            device.free_memory(self.depth_memory, None);
            device.destroy_image_view(self.texture_view, None);
            device.destroy_image(self.texture_image, None);
            device.free_memory(self.texture_memory, None);
            device.destroy_buffer(self.vertex_buffer, None);
            device.free_memory(self.vertex_memory, None);
            device.destroy_buffer(self.index_buffer, None);
            device.free_memory(self.index_memory, None);
        }
    }
}

fn texture_vk_format(format: StageTextureFormat) -> vk::Format {
    match format {
        StageTextureFormat::Bc4 => vk::Format::BC4_UNORM_BLOCK,
        StageTextureFormat::Bc1 => vk::Format::BC1_RGBA_SRGB_BLOCK,
        StageTextureFormat::Bc3 => vk::Format::BC3_SRGB_BLOCK,
        StageTextureFormat::Bc5 => vk::Format::BC5_UNORM_BLOCK,
        StageTextureFormat::Bc7 => vk::Format::BC7_SRGB_BLOCK,
    }
}

/// OpenXR asymmetric FOV to Vulkan clip space (Y down, depth zero to one).
fn projection_from_fov(fov: &xr::Fovf) -> Mat4 {
    let tan_left = fov.angle_left.tan();
    let tan_right = fov.angle_right.tan();
    let tan_up = fov.angle_up.tan();
    let tan_down = fov.angle_down.tan();
    let tan_width = tan_right - tan_left;
    // Vulkan: Y down
    let tan_height = tan_down - tan_up;

    Mat4::from_cols_array(&[
        2.0 / tan_width,
        0.0,
        0.0,
        0.0,
        //
        0.0,
        2.0 / tan_height,
        0.0,
        0.0,
        //
        (tan_right + tan_left) / tan_width,
        (tan_up + tan_down) / tan_height,
        -FAR_Z / (FAR_Z - NEAR_Z),
        -1.0,
        //
        0.0,
        0.0,
        -(FAR_Z * NEAR_Z) / (FAR_Z - NEAR_Z),
        0.0,
    ])
}

fn view_matrix(pose: &xr::Posef) -> Mat4 {
    let rotation = Quat::from_xyzw(
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    );
    let position = Vec3::new(pose.position.x, pose.position.y, pose.position.z);
    Mat4::from_rotation_translation(rotation, position).inverse()
}

fn as_bytes<T: Copy>(data: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

enum Resource {
    Buffer(vk::Buffer),
    Memory(vk::DeviceMemory),
    Image(vk::Image),
    ImageView(vk::ImageView),
    CommandPool(vk::CommandPool),
    RenderPass(vk::RenderPass),
    DescriptorSetLayout(vk::DescriptorSetLayout),
    DescriptorPool(vk::DescriptorPool),
    Sampler(vk::Sampler),
    PipelineLayout(vk::PipelineLayout),
    Pipeline(vk::Pipeline),
}

impl Resource {
    fn matches(&self, other: &Resource) -> bool {
        match (self, other) {
            (Resource::Buffer(a), Resource::Buffer(b)) => a == b,
            (Resource::Memory(a), Resource::Memory(b)) => a == b,
            _ => false,
        }
    }
}

/// Destroys accumulated resources on early return unless disarmed.
struct CleanupGuard {
    device: ash::Device,
    resources: Vec<Resource>,
}

impl CleanupGuard {
    fn push(&mut self, r: Resource) {
        self.resources.push(r);
    }

    fn forget(&mut self, r: Resource) {
        self.resources.retain(|other| !other.matches(&r));
    }

    fn disarm(&mut self) {
        self.resources.clear();
    }
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            // Reverse creation order.
            for r in self.resources.drain(..).rev() {
                match r {
                    Resource::Buffer(b) => self.device.destroy_buffer(b, None),
                    Resource::Memory(m) => self.device.free_memory(m, None),
                    Resource::Image(i) => self.device.destroy_image(i, None),
                    Resource::ImageView(v) => self.device.destroy_image_view(v, None),
                    Resource::CommandPool(p) => self.device.destroy_command_pool(p, None),
                    Resource::RenderPass(r) => self.device.destroy_render_pass(r, None),
                    Resource::DescriptorSetLayout(l) => {
                        self.device.destroy_descriptor_set_layout(l, None)
                    }
                    Resource::DescriptorPool(p) => self.device.destroy_descriptor_pool(p, None),
                    Resource::Sampler(s) => self.device.destroy_sampler(s, None),
                    Resource::PipelineLayout(l) => self.device.destroy_pipeline_layout(l, None),
                    Resource::Pipeline(p) => self.device.destroy_pipeline(p, None),
                }
            }
        }
    }
}

fn create_buffer_with_data(
    device: &ash::Device,
    memory: &MemoryProps,
    guard: &mut CleanupGuard,
    usage: vk::BufferUsageFlags,
    data: &[u8],
) -> Option<(vk::Buffer, vk::DeviceMemory)> {
    unsafe {
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(data.len() as u64)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .ok()?;
        guard.push(Resource::Buffer(buffer));
        let reqs = device.get_buffer_memory_requirements(buffer);
        let mem_type = memory.find(
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mem_type),
                None,
            )
            .ok()?;
        guard.push(Resource::Memory(mem));
        device.bind_buffer_memory(buffer, mem, 0).ok()?;
        let ptr = device
            .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            .ok()?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast(), data.len());
        device.unmap_memory(mem);
        Some((buffer, mem))
    }
}

fn bind_image_memory(
    device: &ash::Device,
    memory: &MemoryProps,
    guard: &mut CleanupGuard,
    image: vk::Image,
) -> Option<vk::DeviceMemory> {
    unsafe {
        let reqs = device.get_image_memory_requirements(image);
        let mem_type = memory.find(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mem_type),
                None,
            )
            .ok()?;
        guard.push(Resource::Memory(mem));
        device.bind_image_memory(image, mem, 0).ok()?;
        Some(mem)
    }
}

fn record_and_submit(
    device: &ash::Device,
    queue: vk::Queue,
    buf: vk::CommandBuffer,
    cmds: impl FnOnce(),
) -> Option<()> {
    unsafe {
        device
            .begin_command_buffer(
                buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .ok()?;
        cmds();
        device.end_command_buffer(buf).ok()?;
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[buf])],
                vk::Fence::null(),
            )
            .ok()?;
    }
    Some(())
}
