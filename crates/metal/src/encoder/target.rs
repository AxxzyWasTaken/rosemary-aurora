//! What a render encoder's Vulkan pass begins with.
//!
//! On a device with dynamic rendering a pass names its attachments as it
//! begins, and a pipeline only their formats, so neither the pass's load,
//! store and resolve actions nor a framebuffer reach pipeline creation.
//! Older devices begin a cached render pass over a framebuffer made per pass.

use super::*;

/// One attachment of a pass begun with dynamic rendering.
#[derive(Clone, Copy)]
pub(super) struct RenderingAttachment {
    view: vk::ImageView,
    load: vk::AttachmentLoadOp,
    store: vk::AttachmentStoreOp,
    clear: vk::ClearValue,
    resolve_mode: vk::ResolveModeFlags,
    resolve_view: vk::ImageView,
}

impl RenderingAttachment {
    /// Whether this depth or stencil attachment performs work on an undrawn
    /// pass (clearing or resolving). Omitting untouched depth/stencil from
    /// `VkRenderingInfo` preserves prior contents with zero load/store work.
    fn active_undrawn(&self) -> bool {
        self.load == vk::AttachmentLoadOp::CLEAR || self.resolve_mode != vk::ResolveModeFlags::NONE
    }

    /// What the pass stored is what its continuation loads.
    ///
    /// When `force_store` is true (first half of a splittable pass), every
    /// bound attachment stores so a mid-pass split can reload it in `resume`
    /// even when the pass's final store action is `DONT_CARE`.
    ///
    /// When `undrawn` is true (no draws execute in this pass), a `LOAD`
    /// attachment with a resolve never writes to its own image, so using
    /// `VK_ATTACHMENT_STORE_OP_NONE` (when supported) preserves existing
    /// samples in memory while skipping the redundant store.
    fn info(
        &self,
        resume: bool,
        force_store: bool,
        undrawn: bool,
        store_op_none: bool,
    ) -> vk::RenderingAttachmentInfo<'static> {
        let bound = self.view != vk::ImageView::null();
        let load = if resume && bound {
            vk::AttachmentLoadOp::LOAD
        } else {
            self.load
        };
        let store = if force_store && bound {
            vk::AttachmentStoreOp::STORE
        } else if undrawn
            && bound
            && store_op_none
            && self.load == vk::AttachmentLoadOp::LOAD
            && self.resolve_mode != vk::ResolveModeFlags::NONE
        {
            vk::AttachmentStoreOp::NONE
        } else {
            self.store
        };
        vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(load)
            .store_op(store)
            .clear_value(self.clear)
            .resolve_mode(self.resolve_mode)
            .resolve_image_view(self.resolve_view)
            .resolve_image_layout(vk::ImageLayout::GENERAL)
    }
}

/// Build the `VkRenderingInfo` attachment lists for a dynamic-rendering pass.
///
/// On an undrawn pass (0 draws), untouched depth and stencil attachments
/// (`load != CLEAR` and no resolve) are omitted so prior depth/stencil stays
/// intact without a load/store cycle, and `LOAD` + resolve attachments use
/// `VK_ATTACHMENT_STORE_OP_NONE` when supported.
fn build_rendering_attachments(
    colors: &[RenderingAttachment],
    depth: Option<RenderingAttachment>,
    stencil: Option<RenderingAttachment>,
    resume: bool,
    force_store: bool,
    undrawn: bool,
    store_op_none: bool,
) -> (
    Vec<vk::RenderingAttachmentInfo<'static>>,
    Option<vk::RenderingAttachmentInfo<'static>>,
    Option<vk::RenderingAttachmentInfo<'static>>,
) {
    let colors = colors
        .iter()
        .map(|color| color.info(resume, force_store, undrawn, store_op_none))
        .collect::<Vec<_>>();
    let depth = depth
        .filter(|depth| !undrawn || depth.active_undrawn())
        .map(|depth| depth.info(resume, force_store, undrawn, store_op_none));
    let stencil = stencil
        .filter(|stencil| !undrawn || stencil.active_undrawn())
        .map(|stencil| stencil.info(resume, force_store, undrawn, store_op_none));
    (colors, depth, stencil)
}

pub(super) enum PassTarget {
    RenderPass {
        key: RenderPassKey,
        pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        clears: Vec<vk::ClearValue>,
    },
    Rendering {
        colors: Vec<RenderingAttachment>,
        depth: Option<RenderingAttachment>,
        stencil: Option<RenderingAttachment>,
    },
}

/// The views and clear values of one pass's attachments, in the order
/// `RenderPassKey` lists them: colours, then depth/stencil.
pub(super) struct AttachmentViews {
    pub views: Vec<vk::ImageView>,
    /// One per colour `RenderPassKey::color_resolves` names, in order.
    pub resolve_views: Vec<vk::ImageView>,
    pub depth_resolve_view: Option<vk::ImageView>,
    pub stencil_resolve_view: Option<vk::ImageView>,
    pub clears: Vec<vk::ClearValue>,
}

impl PassTarget {
    /// The target a pass of shape `key` over `attachments` begins with on
    /// `gpu`. A framebuffer made for it is the caller's to destroy once the
    /// command buffer has retired.
    pub(super) fn new(
        gpu: &Gpu,
        key: &RenderPassKey,
        attachments: AttachmentViews,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let AttachmentViews {
            mut views,
            resolve_views,
            depth_resolve_view,
            stencil_resolve_view,
            clears,
        } = attachments;
        if key.depth.is_some() && key.stencil.is_some() && !key.depth_stencil_shared {
            return Err(
                "Vulkan requires depth and stencil to share one attachment image".to_owned(),
            );
        }
        if !gpu.dynamic_rendering {
            // The render pass declares the colour resolve attachments after
            // the depth one, and the depth resolve after those.
            views.extend(resolve_views);
            views.extend(depth_resolve_view.or(stencil_resolve_view));
            let pass = gpu
                .render_pass(key)
                .map_err(|reason| format!("render pass creation failed: {reason}"))?;
            let framebuffer = gpu
                .create_framebuffer(pass, &views, width, height, 1)
                .map_err(|reason| format!("framebuffer creation failed: {reason}"))?;
            return Ok(Self::RenderPass {
                key: key.clone(),
                pass,
                framebuffer,
                clears,
            });
        }
        let mut resolve_views = resolve_views.into_iter();
        let packed_colors = key
            .colors
            .iter()
            .zip(&key.color_resolves)
            .enumerate()
            .map(|(index, (&(format, load, store), resolve))| {
                let (resolve_mode, resolve_view) = match resolve {
                    // Vulkan's render pass resolve takes sample zero of an
                    // integer format, which is what Metal leaves there too.
                    Some(_) if gpu::is_integer(format) => (
                        vk::ResolveModeFlags::SAMPLE_ZERO,
                        resolve_views.next().expect("a colour resolve view"),
                    ),
                    Some(_) => (
                        vk::ResolveModeFlags::AVERAGE,
                        resolve_views.next().expect("a colour resolve view"),
                    ),
                    None => (vk::ResolveModeFlags::NONE, vk::ImageView::null()),
                };
                RenderingAttachment {
                    view: views[index],
                    load,
                    store,
                    clear: clears[index],
                    resolve_mode,
                    resolve_view,
                }
            })
            .collect::<Vec<_>>();
        let colors = key
            .color_slots
            .iter()
            .map(|slot| match slot {
                Some(index) => packed_colors[*index as usize],
                None => RenderingAttachment {
                    view: vk::ImageView::null(),
                    load: vk::AttachmentLoadOp::DONT_CARE,
                    store: vk::AttachmentStoreOp::DONT_CARE,
                    clear: vk::ClearValue::default(),
                    resolve_mode: vk::ResolveModeFlags::NONE,
                    resolve_view: vk::ImageView::null(),
                },
            })
            .collect();
        let depth_mode = key
            .depth_resolve
            .map_or(vk::ResolveModeFlags::NONE, |resolve| resolve.depth_mode);
        let stencil_mode = key
            .depth_resolve
            .map_or(vk::ResolveModeFlags::NONE, |resolve| resolve.stencil_mode);
        let attachment = |index: usize,
                          load,
                          store,
                          mode: vk::ResolveModeFlags,
                          resolve_view: Option<vk::ImageView>| {
            RenderingAttachment {
                view: views[index],
                load,
                store,
                clear: clears[index],
                resolve_mode: mode,
                resolve_view: match mode.is_empty() {
                    true => vk::ImageView::null(),
                    false => resolve_view.expect("an attachment resolve view"),
                },
            }
        };
        let depth = key.depth.map(|(_, load, store)| {
            attachment(
                key.colors.len(),
                load,
                store,
                depth_mode,
                depth_resolve_view,
            )
        });
        let stencil = key.stencil.map(|(_, load, store)| {
            let index =
                key.colors.len() + usize::from(key.depth.is_some() && !key.depth_stencil_shared);
            attachment(index, load, store, stencil_mode, stencil_resolve_view)
        });
        Ok(Self::Rendering {
            colors,
            depth,
            stencil,
        })
    }

    /// The framebuffer the command buffer has to destroy once it retires.
    pub(super) fn framebuffer(&self) -> Option<vk::Framebuffer> {
        match self {
            Self::RenderPass { framebuffer, .. } => Some(*framebuffer),
            Self::Rendering { .. } => None,
        }
    }

    /// Whether the pass produces any observable output with nothing drawn:
    /// clearing a stored attachment, or performing a subpass resolve.
    pub(super) fn works_undrawn(&self) -> bool {
        let keeps_clear = |load: vk::AttachmentLoadOp, store: vk::AttachmentStoreOp| {
            load == vk::AttachmentLoadOp::CLEAR && store == vk::AttachmentStoreOp::STORE
        };
        match self {
            Self::RenderPass { key, .. } => {
                key.colors
                    .iter()
                    .any(|&(_, load, store)| keeps_clear(load, store))
                    || key
                        .depth
                        .is_some_and(|(_, load, store)| keeps_clear(load, store))
                    || key
                        .stencil
                        .is_some_and(|(_, load, store)| keeps_clear(load, store))
                    || key.color_resolves.iter().any(Option::is_some)
                    || key.depth_resolve.is_some()
            }
            Self::Rendering {
                colors,
                depth,
                stencil,
            } => {
                colors.iter().any(|color| {
                    color.view != vk::ImageView::null()
                        && (keeps_clear(color.load, color.store)
                            || color.resolve_mode != vk::ResolveModeFlags::NONE)
                }) || depth.is_some_and(|depth| {
                    keeps_clear(depth.load, depth.store)
                        || depth.resolve_mode != vk::ResolveModeFlags::NONE
                }) || stencil.is_some_and(|stencil| {
                    keeps_clear(stencil.load, stencil.store)
                        || stencil.resolve_mode != vk::ResolveModeFlags::NONE
                })
            }
        }
    }

    /// Begin the pass over `area`; `secondary` a pass whose draws are
    /// recorded into secondary command buffers.
    ///
    /// When `splittable` is true, earlier pending hazards mean a later
    /// binding could split this pass; attachments are stored in the first half
    /// so `resume` can reload them, then discarded with their true `store` op
    /// when the continuation ends.
    pub(super) fn begin(
        &self,
        gpu: &Gpu,
        command_buffer: vk::CommandBuffer,
        area: vk::Rect2D,
        secondary: bool,
        splittable: bool,
        undrawn: bool,
    ) {
        let split_pass = match self {
            Self::RenderPass { key, .. } if splittable && key.has_discard_store() => {
                let mut stored = key.clone();
                stored.force_store_all();
                gpu.render_pass(&stored).ok()
            }
            _ => None,
        };
        self.record(
            gpu,
            command_buffer,
            area,
            split_pass,
            false,
            splittable,
            secondary,
            undrawn,
        );
    }

    /// Begin the pass's continuation after a split, which keeps what it drew
    /// so far. A render pass needs one of its own for that, which can fail.
    pub(super) fn resume(
        &self,
        gpu: &Gpu,
        command_buffer: vk::CommandBuffer,
        area: vk::Rect2D,
    ) -> Result<(), String> {
        let pass = match self {
            Self::RenderPass { key, .. } => {
                let mut key = key.clone();
                for color in &mut key.colors {
                    color.1 = vk::AttachmentLoadOp::LOAD;
                }
                if let Some(depth) = &mut key.depth {
                    depth.1 = vk::AttachmentLoadOp::LOAD;
                }
                if let Some(stencil) = &mut key.stencil {
                    stencil.1 = vk::AttachmentLoadOp::LOAD;
                }
                // Load operations aside the pass is the same one, so the
                // framebuffer and every pipeline made for it still fit.
                Some(gpu.render_pass(&key)?)
            }
            Self::Rendering { .. } => None,
        };
        self.record(gpu, command_buffer, area, pass, true, false, false, false);
        Ok(())
    }

    /// `override_pass` replaces the cached `vk::RenderPass` for a splittable
    /// first half or a resumed continuation.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        gpu: &Gpu,
        command_buffer: vk::CommandBuffer,
        area: vk::Rect2D,
        override_pass: Option<vk::RenderPass>,
        resume: bool,
        force_store: bool,
        secondary: bool,
        undrawn: bool,
    ) {
        match self {
            Self::RenderPass {
                pass,
                framebuffer,
                clears,
                ..
            } => {
                let mut begin = vk::RenderPassBeginInfo::default()
                    .render_pass(override_pass.unwrap_or(*pass))
                    .framebuffer(*framebuffer)
                    .render_area(area);
                if !resume {
                    begin = begin.clear_values(clears);
                }
                let contents = if secondary {
                    vk::SubpassContents::SECONDARY_COMMAND_BUFFERS
                } else {
                    vk::SubpassContents::INLINE
                };
                // SAFETY: recording into this command buffer, outside a pass.
                unsafe {
                    gpu.device
                        .cmd_begin_render_pass(command_buffer, &begin, contents)
                };
            }
            Self::Rendering {
                colors,
                depth,
                stencil,
            } => {
                let (colors, depth, stencil) = build_rendering_attachments(
                    colors,
                    *depth,
                    *stencil,
                    resume,
                    force_store,
                    undrawn,
                    gpu.store_op_none,
                );
                let mut info = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&colors);
                if let Some(depth) = &depth {
                    info = info.depth_attachment(depth);
                }
                if let Some(stencil) = &stencil {
                    info = info.stencil_attachment(stencil);
                }
                if secondary {
                    info = info.flags(vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS);
                }
                // SAFETY: recording into this command buffer, outside a pass;
                // every borrowed attachment lives across the call.
                unsafe { gpu.device.cmd_begin_rendering(command_buffer, &info) };
            }
        }
    }

    /// What a secondary command buffer recording into this pass inherits.
    pub(super) fn inheritance(&self, key: &RenderPassKey) -> Inheritance {
        match self {
            Self::RenderPass {
                pass, framebuffer, ..
            } => Inheritance::RenderPass {
                pass: *pass,
                framebuffer: *framebuffer,
            },
            Self::Rendering { .. } => {
                let (depth, stencil) = key.depth_stencil_formats();
                Inheritance::Rendering {
                    colors: key
                        .color_slots
                        .iter()
                        .map(|slot| {
                            slot.map_or(vk::Format::UNDEFINED, |index| key.colors[index as usize].0)
                        })
                        .collect(),
                    depth,
                    stencil,
                    samples: key.samples,
                }
            }
        }
    }
}

/// End the pass recording into `command_buffer`, however it began.
pub(super) fn end_pass(gpu: &Gpu, command_buffer: vk::CommandBuffer) {
    // SAFETY: a pass began in this command buffer, as `PassTarget::begin`
    // begins one on this device.
    unsafe {
        if gpu.dynamic_rendering {
            gpu.device.cmd_end_rendering(command_buffer);
        } else {
            gpu.device.cmd_end_render_pass(command_buffer);
        }
    }
}

/// The pass a parallel encoder began, as its sub-encoders' secondary command
/// buffers inherit it.
pub(super) enum Inheritance {
    RenderPass {
        pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
    },
    Rendering {
        colors: Vec<vk::Format>,
        depth: vk::Format,
        stencil: vk::Format,
        samples: vk::SampleCountFlags,
    },
}

impl Inheritance {
    /// Begin recording `command_buffer` as a continuation of this pass.
    pub(super) fn begin_secondary(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
    ) -> Result<(), vk::Result> {
        let mut rendering = vk::CommandBufferInheritanceRenderingInfo::default();
        let mut inheritance = vk::CommandBufferInheritanceInfo::default();
        match self {
            Self::RenderPass { pass, framebuffer } => {
                inheritance = inheritance
                    .render_pass(*pass)
                    .subpass(0)
                    .framebuffer(*framebuffer);
            }
            Self::Rendering {
                colors,
                depth,
                stencil,
                samples,
            } => {
                rendering = rendering
                    .color_attachment_formats(colors)
                    .depth_attachment_format(*depth)
                    .stencil_attachment_format(*stencil)
                    .rasterization_samples(*samples);
                inheritance = inheritance.push_next(&mut rendering);
            }
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(
                vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                    | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
            )
            .inheritance_info(&inheritance);
        // SAFETY: the command buffer is fresh or was reset with its pool, and
        // the inheritance structures live across the call.
        unsafe { device.begin_command_buffer(command_buffer, &begin) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rendering_attachment_force_store_and_resume_preserve_dont_care_splits() {
        use vk::Handle;
        let attachment = RenderingAttachment {
            view: vk::ImageView::from_raw(7),
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::DONT_CARE,
            clear: vk::ClearValue::default(),
            resolve_mode: vk::ResolveModeFlags::AVERAGE,
            resolve_view: vk::ImageView::from_raw(9),
        };
        // Normal (non-splittable) begin keeps CLEAR + DONT_CARE.
        let normal = attachment.info(false, false, false, true);
        assert_eq!(normal.load_op, vk::AttachmentLoadOp::CLEAR);
        assert_eq!(normal.store_op, vk::AttachmentStoreOp::DONT_CARE);

        // Splittable half-1 forces STORE so half-2 can reload it.
        let half1 = attachment.info(false, true, false, true);
        assert_eq!(half1.load_op, vk::AttachmentLoadOp::CLEAR);
        assert_eq!(half1.store_op, vk::AttachmentStoreOp::STORE);

        // Resumed half-2 loads with LOAD and finishes with true DONT_CARE.
        let half2 = attachment.info(true, false, false, true);
        assert_eq!(half2.load_op, vk::AttachmentLoadOp::LOAD);
        assert_eq!(half2.store_op, vk::AttachmentStoreOp::DONT_CARE);

        // Unbound (gap) attachment stays DONT_CARE even under force_store/resume.
        let gap = RenderingAttachment {
            view: vk::ImageView::null(),
            load: vk::AttachmentLoadOp::DONT_CARE,
            store: vk::AttachmentStoreOp::DONT_CARE,
            ..attachment
        };
        assert_eq!(
            gap.info(false, true, false, true).store_op,
            vk::AttachmentStoreOp::DONT_CARE
        );
        assert_eq!(
            gap.info(true, false, false, true).load_op,
            vk::AttachmentLoadOp::DONT_CARE
        );
    }

    #[test]
    fn undrawn_msaa_resolve_pass_omits_untouched_depth_stencil_and_uses_store_op_none() {
        use vk::Handle;
        let color = RenderingAttachment {
            view: vk::ImageView::from_raw(1),
            load: vk::AttachmentLoadOp::LOAD,
            store: vk::AttachmentStoreOp::STORE,
            clear: vk::ClearValue::default(),
            resolve_mode: vk::ResolveModeFlags::AVERAGE,
            resolve_view: vk::ImageView::from_raw(2),
        };
        let untouched_depth = RenderingAttachment {
            view: vk::ImageView::from_raw(3),
            load: vk::AttachmentLoadOp::LOAD,
            store: vk::AttachmentStoreOp::STORE,
            clear: vk::ClearValue::default(),
            resolve_mode: vk::ResolveModeFlags::NONE,
            resolve_view: vk::ImageView::null(),
        };
        let untouched_stencil = RenderingAttachment {
            view: vk::ImageView::from_raw(4),
            load: vk::AttachmentLoadOp::DONT_CARE,
            store: vk::AttachmentStoreOp::DONT_CARE,
            clear: vk::ClearValue::default(),
            resolve_mode: vk::ResolveModeFlags::NONE,
            resolve_view: vk::ImageView::null(),
        };

        // Drawn pass keeps depth/stencil and color STORE.
        let (drawn_colors, drawn_depth, drawn_stencil) = build_rendering_attachments(
            &[color],
            Some(untouched_depth),
            Some(untouched_stencil),
            false,
            false,
            false,
            true,
        );
        assert_eq!(drawn_colors[0].store_op, vk::AttachmentStoreOp::STORE);
        assert!(drawn_depth.is_some());
        assert!(drawn_stencil.is_some());

        // Undrawn resolve pass with STORE_OP_NONE omits untouched depth/stencil
        // and switches the LOAD+resolve color attachment to STORE_OP_NONE.
        let (undrawn_colors, undrawn_depth, undrawn_stencil) = build_rendering_attachments(
            &[color],
            Some(untouched_depth),
            Some(untouched_stencil),
            false,
            false,
            true,
            true,
        );
        assert_eq!(undrawn_colors[0].load_op, vk::AttachmentLoadOp::LOAD);
        assert_eq!(undrawn_colors[0].store_op, vk::AttachmentStoreOp::NONE);
        assert_eq!(
            undrawn_colors[0].resolve_mode,
            vk::ResolveModeFlags::AVERAGE
        );
        assert!(undrawn_depth.is_none());
        assert!(undrawn_stencil.is_none());

        // Without device STORE_OP_NONE support, color safely falls back to STORE
        // while untouched depth/stencil are still omitted.
        let (fallback_colors, fallback_depth, fallback_stencil) = build_rendering_attachments(
            &[color],
            Some(untouched_depth),
            Some(untouched_stencil),
            false,
            false,
            true,
            false,
        );
        assert_eq!(fallback_colors[0].store_op, vk::AttachmentStoreOp::STORE);
        assert!(fallback_depth.is_none());
        assert!(fallback_stencil.is_none());

        // Undrawn pass clearing depth or resolving stencil keeps those
        // attachments; a CLEAR+resolve color writes to the attachment so it
        // keeps STORE rather than STORE_OP_NONE.
        let cleared_color = RenderingAttachment {
            load: vk::AttachmentLoadOp::CLEAR,
            ..color
        };
        let cleared_depth = RenderingAttachment {
            load: vk::AttachmentLoadOp::CLEAR,
            ..untouched_depth
        };
        let resolved_stencil = RenderingAttachment {
            load: vk::AttachmentLoadOp::LOAD,
            store: vk::AttachmentStoreOp::STORE,
            resolve_mode: vk::ResolveModeFlags::SAMPLE_ZERO,
            resolve_view: vk::ImageView::from_raw(5),
            ..untouched_stencil
        };
        let (active_colors, active_depth, active_stencil) = build_rendering_attachments(
            &[cleared_color],
            Some(cleared_depth),
            Some(resolved_stencil),
            false,
            false,
            true,
            true,
        );
        assert_eq!(active_colors[0].store_op, vk::AttachmentStoreOp::STORE);
        assert_eq!(
            active_depth.expect("cleared depth kept").load_op,
            vk::AttachmentLoadOp::CLEAR
        );
        let kept_stencil = active_stencil.expect("resolved stencil kept");
        assert_eq!(kept_stencil.resolve_mode, vk::ResolveModeFlags::SAMPLE_ZERO);
        assert_eq!(kept_stencil.store_op, vk::AttachmentStoreOp::NONE);
    }
}
