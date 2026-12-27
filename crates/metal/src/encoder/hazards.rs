//! Ordering render passes and blits by the resources they share.
//!
//! Metal orders one pass after another only where they conflict: where one
//! writes a tracked resource the other reads or writes. Passes which share
//! nothing may overlap on the device. So a render pass which wrote nothing
//! but its attachments leaves no barrier behind it; its attachments, and the
//! textures it read, are remembered here, and the first later work which
//! touches them waits. A blit encoder which wrote only images is remembered
//! the same way, and each of its copies waits only for the earlier work it
//! conflicts with.
//!
//! A pass's attachments are known when it is made, but what it samples is
//! only known as its textures are bound, so its Vulkan render pass begins
//! at its first draw. A texture an earlier pass wrote which is bound after
//! drawing began ends the Vulkan pass, waits, and continues it. Where that
//! would move every sample out of tile memory and back, the pass waits for
//! all pending work as it begins instead.
//!
//! Only images are tracked. A pass or blit which writes anything else waits
//! for all the work before it and ends with a full barrier, and so does every
//! compute encoder, as do resources an argument buffer reaches
//! (`-useResource:`) and fence waits, which name no image.

use super::*;

/// The accesses a render pass writes its attachments through.
pub(super) const ATTACHMENT_WRITES: vk::AccessFlags = vk::AccessFlags::from_raw(
    vk::AccessFlags::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
);

/// An image written by work not yet ordered against what follows it.
#[derive(Clone, Copy)]
struct Written {
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    /// The accesses which wrote it.
    access: vk::AccessFlags,
}

/// Image writes and reads of render passes and blit encoders which ended
/// since the command buffer's last full barrier.
#[derive(Default)]
pub(super) struct Hazards {
    written: Vec<Written>,
    /// Images that work read, which later work may write.
    read: Vec<vk::Image>,
    /// Pipeline stages that read images in `read`, so WAR barriers narrow
    /// `srcStageMask` instead of stalling `ALL_COMMANDS`.
    read_stages: vk::PipelineStageFlags,
}

impl Hazards {
    pub(super) fn is_empty(&self) -> bool {
        self.written.is_empty() && self.read.is_empty()
    }

    fn wrote(&self, image: vk::Image) -> bool {
        self.written.iter().any(|written| written.image == image)
    }

    /// Whether a copy wrote an image.
    fn copied(&self) -> bool {
        self.written
            .iter()
            .any(|written| written.access.contains(vk::AccessFlags::TRANSFER_WRITE))
    }

    pub(super) fn note_written(
        &mut self,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        access: vk::AccessFlags,
    ) {
        match self
            .written
            .iter_mut()
            .find(|written| written.image == image)
        {
            Some(written) => {
                written.aspect |= aspect;
                written.access |= access;
            }
            None => self.written.push(Written {
                image,
                aspect,
                access,
            }),
        }
    }

    fn note_read(&mut self, image: vk::Image, stage: vk::PipelineStageFlags) {
        if !self.read.contains(&image) {
            self.read.push(image);
        }
        self.read_stages |= stage;
    }

    /// Add what `other` touched.
    fn merge(&mut self, other: &Hazards) {
        for written in &other.written {
            self.note_written(written.image, written.aspect, written.access);
        }
        for &image in &other.read {
            if !self.read.contains(&image) {
                self.read.push(image);
            }
        }
        self.read_stages |= other.read_stages;
    }

    /// Minimal `srcStageMask` covering every pending write and read in this
    /// tracker, avoiding broad `ALL_COMMANDS` stalls on tile pipelines.
    pub(super) fn src_stages(&self) -> vk::PipelineStageFlags {
        let mut stages = self.read_stages;
        for written in &self.written {
            if written.access.intersects(ATTACHMENT_WRITES) {
                stages |= ATTACHMENT_STAGES;
            }
            if written.access.contains(vk::AccessFlags::TRANSFER_WRITE) {
                stages |= vk::PipelineStageFlags::TRANSFER;
            }
        }
        if stages.is_empty() {
            vk::PipelineStageFlags::ALL_COMMANDS
        } else {
            stages
        }
    }

    pub(super) fn clear(&mut self) {
        self.written.clear();
        self.read.clear();
        self.read_stages = vk::PipelineStageFlags::empty();
    }
}

/// The texels of an image a copy reaches: whole levels and layers, and a box
/// within each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Texels {
    pub aspect: vk::ImageAspectFlags,
    pub levels: (u32, u32),
    pub layers: (u32, u32),
    pub origin: [u32; 3],
    pub size: [u32; 3],
}

impl Texels {
    /// One level and slice of a copy's region, `size` texels from its origin.
    pub(super) fn of(
        aspect: vk::ImageAspectFlags,
        region: &gpu::CheckedRegion,
        size: [u32; 3],
    ) -> Self {
        Texels {
            aspect,
            levels: (region.level, region.level + 1),
            layers: (region.slice, region.slice + 1),
            origin: region.origin,
            size,
        }
    }

    /// Every texel of `image`.
    pub(super) fn all(image: &gpu::GpuImage) -> Self {
        Texels {
            aspect: image.aspect,
            levels: (image.base_level, image.base_level + image.levels),
            layers: (image.base_layer, image.base_layer + image.layers),
            origin: [0; 3],
            size: [u32::MAX; 3],
        }
    }

    fn overlaps(&self, other: &Texels) -> bool {
        let span = |(a, b): (u32, u32), (c, d): (u32, u32)| a < d && c < b;
        let extent = |axis: usize, texels: &Texels| {
            let start = texels.origin[axis];
            (start, start.saturating_add(texels.size[axis]))
        };
        self.aspect.intersects(other.aspect)
            && span(self.levels, other.levels)
            && span(self.layers, other.layers)
            && (0..3).all(|axis| span(extent(axis, self), extent(axis, other)))
    }
}

/// What a blit reads or writes, as the copy reaches it on the device.
#[derive(Clone, Copy)]
pub(super) enum Operand {
    /// `length` bytes from `offset` of a Vulkan buffer.
    Buffer(vk::Buffer, u64, u64),
    /// A texture and the texels of its image the copy reaches.
    Texture(Id, vk::Image, Texels),
}

impl Operand {
    fn tracked(self) -> Option<(vk::Image, vk::ImageAspectFlags)> {
        match self {
            Operand::Buffer(..) => None,
            Operand::Texture(texture, _, texels) => {
                tracked_image(texture).map(|image| (image, texels.aspect))
            }
        }
    }

    fn memory(self) -> (Memory, Extent) {
        match self {
            Operand::Buffer(buffer, offset, length) => (
                Memory::Buffer(buffer),
                Extent::Bytes(offset, offset.saturating_add(length)),
            ),
            Operand::Texture(_, image, texels) => (Memory::Image(image), Extent::Texels(texels)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Memory {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

#[derive(Clone, Copy)]
enum Extent {
    /// `start..end` bytes.
    Bytes(u64, u64),
    Texels(Texels),
}

impl Extent {
    fn overlaps(&self, other: &Extent) -> bool {
        match (self, other) {
            (Extent::Bytes(a, b), Extent::Bytes(c, d)) => a < d && c < b,
            (Extent::Texels(a), Extent::Texels(b)) => a.overlaps(b),
            // One handle is a buffer or an image, never both.
            _ => true,
        }
    }
}

#[derive(Default)]
struct Touched {
    written: Vec<Extent>,
    read: Vec<Extent>,
}

/// What a blit encoder's copies touched since they were last ordered.
///
/// Metal orders a blit after an earlier one in the same encoder which wrote
/// what it touches, or read what it writes. Vulkan transfers have no such
/// order, so a copy which conflicts with an earlier one waits for it.
/// Copies are compared by the Vulkan handle and the range they reach: two
/// handles that alias are resources placed in a heap, which Metal does not
/// track either.
#[derive(Default)]
pub(super) struct CopyAccesses {
    touched: std::collections::HashMap<Memory, Touched>,
}

impl CopyAccesses {
    fn conflicts(&self, operand: Operand, writes: bool) -> bool {
        let (memory, extent) = operand.memory();
        let Some(touched) = self.touched.get(&memory) else {
            return false;
        };
        let overlaps = |extents: &[Extent]| extents.iter().any(|other| other.overlaps(&extent));
        overlaps(&touched.written) || (writes && overlaps(&touched.read))
    }

    fn note(&mut self, operand: Operand, writes: bool) {
        let (memory, extent) = operand.memory();
        let touched = self.touched.entry(memory).or_default();
        match writes {
            true => touched.written.push(extent),
            false => touched.read.push(extent),
        }
    }

    pub(super) fn clear(&mut self) {
        self.touched.clear();
    }
}

/// A render pass whose Vulkan pass begins at its first draw.
pub(super) struct LazyPass {
    pub target: PassTarget,
    pub area: vk::Rect2D,
    /// Whether the Vulkan pass has begun.
    pub begun: bool,
    /// Whether the pass changes its attachments with nothing drawn: a clear
    /// or a resolve.
    pub works_undrawn: bool,
    /// Images this pass reads which a later pass could attach.
    pub reads: Vec<vk::Image>,
    /// Whether a texture an earlier pass wrote has been bound since this
    /// pass was last ordered after the passes before it.
    pub read_hazard: bool,
    /// Whether this pass began while `command.hazards` was non-empty and
    /// therefore stored all attachments in case a later binding splits it.
    pub splittable: bool,
    /// Whether a split would write every sample out of tile memory and read
    /// it back. That costs more than waiting for all pending work as the pass
    /// begins, which such a pass does instead.
    pub costly_split: bool,
}

/// The image a texture's memory is reached through, where no other image
/// shares that memory: `None` for a texture buffer, whose memory is a
/// buffer's, and for a texture placed in a heap, which another may alias.
pub(super) fn tracked_image(texture: Id) -> Option<vk::Image> {
    let mut texture = texture;
    while !texture.is_null() {
        // SAFETY: only textures of this crate's are bound or attached, and
        // a view retains the texture it sees into.
        let body = unsafe { object::body_ref::<Texture>(texture) };
        if body.parent.is_null() {
            let image = &body.image;
            return (image.image != vk::Image::null() && image.placement.is_none())
                .then_some(image.image);
        }
        texture = body.parent;
    }
    None
}

/// Image barriers making the writes to `images` visible to `access`.
fn image_barriers(
    images: &[Written],
    access: vk::AccessFlags,
) -> Vec<vk::ImageMemoryBarrier<'static>> {
    images
        .iter()
        .map(|written| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(written.access)
                .dst_access_mask(access)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(written.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: written.aspect,
                    base_mip_level: 0,
                    level_count: vk::REMAINING_MIP_LEVELS,
                    base_array_layer: 0,
                    layer_count: vk::REMAINING_ARRAY_LAYERS,
                })
        })
        .collect()
}

/// The stages a render pass reaches its attachments in, loads and stores
/// included.
const ATTACHMENT_STAGES: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT.as_raw(),
);

pub(super) fn count_barrier() {
    stats::count(Counter::Barriers);
    #[cfg(test)]
    TEST_RECORDED_BARRIERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// All GPU stages that can consume a tracked image (graphics, compute, transfer).
const IMAGE_CONSUMER_STAGES: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::ALL_GRAPHICS.as_raw()
        | vk::PipelineStageFlags::COMPUTE_SHADER.as_raw()
        | vk::PipelineStageFlags::TRANSFER.as_raw(),
);

/// All valid GPU image accesses across [`IMAGE_CONSUMER_STAGES`].
const IMAGE_CONSUMER_ACCESS: vk::AccessFlags = vk::AccessFlags::from_raw(
    vk::AccessFlags::SHADER_READ.as_raw()
        | vk::AccessFlags::SHADER_WRITE.as_raw()
        | vk::AccessFlags::COLOR_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags::TRANSFER_READ.as_raw()
        | vk::AccessFlags::TRANSFER_WRITE.as_raw(),
);

impl CommandBuffer {
    /// Make every write recorded so far visible to the CPU once the batch it
    /// ends is done. A fence or semaphore wait alone does not; Metal's
    /// completion and shared-event waits do.
    pub(super) fn make_writes_host_visible(&self) {
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE);
        // SAFETY: recording into this command buffer, outside a render pass.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[memory],
                &[],
                &[],
            )
        };
        count_barrier();
    }

    /// Order the copies recorded so far before the ones recorded next.
    pub(super) fn order_copies(&self) {
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        // SAFETY: recording into this command buffer, outside a render pass.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[memory],
                &[],
                &[],
            )
        };
        count_barrier();
    }

    /// Wait for the pending render-pass and blit work recorded since the last
    /// flush, and make the images it wrote visible to subsequent GPU consumers.
    /// Answers whether a barrier was recorded.
    pub(super) fn flush_hazards(&mut self) -> bool {
        if self.hazards.is_empty() {
            return false;
        }
        let src_stage = self.hazards.src_stages();
        let barriers = image_barriers(&self.hazards.written, IMAGE_CONSUMER_ACCESS);
        // SAFETY: recording into this command buffer, outside a render pass;
        // every image lives in GENERAL.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.command_buffer,
                src_stage,
                IMAGE_CONSUMER_STAGES,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            )
        };
        self.hazards.clear();
        count_barrier();
        true
    }

    /// Order a pass's attachment accesses after earlier passes' writes to
    /// the same images. Only attachment stages wait, and the writes stay
    /// pending for a later read through a shader or a copy.
    fn order_attachment_writes(&mut self, images: &[Written]) {
        let barriers = image_barriers(
            images,
            vk::AccessFlags::COLOR_ATTACHMENT_READ
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
        // SAFETY: as in `flush_hazards`.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.command_buffer,
                ATTACHMENT_STAGES,
                ATTACHMENT_STAGES,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            )
        };
        count_barrier();
    }
}

impl Encoder {
    /// Note that the render pass being recorded binds `texture` for reading.
    pub(super) fn note_read(&mut self, texture: Id) {
        if self.lazy.is_none() {
            return;
        }
        let Some(image) = tracked_image(texture) else {
            return;
        };
        let wrote = self.command().hazards.wrote(image);
        let lazy = self.lazy.as_mut().expect("a lazy pass");
        lazy.read_hazard |= wrote;
        // Every image can be a blit's destination.
        if !lazy.reads.contains(&image) {
            lazy.reads.push(image);
        }
    }

    /// Whether the pass must wait for every pass before it: it reads what
    /// one wrote, or writes memory other than its attachments, which an
    /// earlier pass may have read.
    fn must_flush(&self, lazy: &LazyPass) -> bool {
        let hazards = &self.command().hazards;
        lazy.read_hazard || (self.writes_elsewhere && !hazards.is_empty())
    }

    /// Begin the Vulkan render pass, ordered after the earlier passes it
    /// conflicts with. Once it has begun, a conflict which arose since ends
    /// it, waits, and continues it.
    ///
    /// `false` where the pass could not continue, and records nothing more.
    pub(super) fn ensure_pass(&mut self) -> bool {
        let Some(lazy) = self.lazy.as_ref() else {
            return true;
        };
        let must_flush = self.must_flush(lazy);
        if lazy.begun {
            if !must_flush {
                return true;
            }
            debug_assert!(
                lazy.splittable,
                "a pass can only split when hazards were pending when it began"
            );
            let command = self.command();
            command
                .occlusion
                .pause(&command.gpu.device, command.command_buffer);
            end_pass(command.gpu, command.command_buffer);
            // What the pass drew so far is what its continuation loads.
            for &(image, aspect) in &self.attachments {
                command
                    .hazards
                    .note_written(image, aspect, ATTACHMENT_WRITES);
            }
            command.flush_hazards();
            let lazy = self.lazy.as_mut().expect("a lazy pass");
            lazy.read_hazard = false;
            lazy.splittable = false;
            let resumed = lazy
                .target
                .resume(command.gpu, command.command_buffer, lazy.area);
            match resumed {
                Ok(()) => stats::count(Counter::PassSplits),
                Err(reason) => {
                    // Beginning the original pass again would clear what it
                    // drew, so the rest of the pass is dropped instead.
                    gpu::trace(format!(
                        "render pass continuation creation failed, dropping the rest of the \
                         pass: {reason}"
                    ));
                    self.lazy = None;
                    self.in_render_pass = false;
                    return false;
                }
            }
            return true;
        }
        self.begin_lazy_pass(must_flush, true, false);
        true
    }

    /// Begin a lazy pass that has not started yet. `allow_split` is false and
    /// `undrawn` is true when ending an undrawn pass immediately, where no
    /// draws execute and no later draw can trigger a mid-pass split.
    fn begin_lazy_pass(&mut self, must_flush: bool, allow_split: bool, undrawn: bool) {
        let command = self.command();
        let rereads = self
            .attachments
            .iter()
            .any(|(image, _)| command.hazards.read.contains(image));
        // Copies usually fill textures passes sample, and what this pass
        // samples is only known as it binds them: waiting for copies now is
        // cheaper than splitting the pass at a later binding. Independent
        // passes that share no resources stay unordered (so vertex work on
        // shadow cascades / atlas tiles still overlaps); `splittable` ensures
        // any `DONT_CARE` attachment stores on half-1 if a split later occurs.
        let costly_split = self.lazy.as_ref().expect("a lazy pass").costly_split;
        if must_flush || rereads || command.hazards.copied() || (allow_split && costly_split) {
            command.flush_hazards();
        } else {
            let rewritten: Vec<_> = self
                .attachments
                .iter()
                .filter(|(image, _)| command.hazards.wrote(*image))
                .map(|&(image, aspect)| Written {
                    image,
                    aspect,
                    access: ATTACHMENT_WRITES,
                })
                .collect();
            if !rewritten.is_empty() {
                command.order_attachment_writes(&rewritten);
            }
        }
        let splittable = allow_split && !command.hazards.is_empty();
        let lazy = self.lazy.as_mut().expect("a lazy pass");
        lazy.read_hazard = false;
        lazy.begun = true;
        lazy.splittable = splittable;
        lazy.target.begin(
            command.gpu,
            command.command_buffer,
            lazy.area,
            false,
            splittable,
            undrawn,
        );
    }

    /// Begin a lazy pass which ends without another draw, so nothing splits it.
    pub(super) fn begin_undrawn_pass(&mut self) {
        let Some(lazy) = self.lazy.as_ref().filter(|lazy| !lazy.begun) else {
            return;
        };
        let must_flush = self.must_flush(lazy);
        self.begin_lazy_pass(must_flush, false, true);
    }

    /// End a render pass which began lazily. A pass which drew nothing and
    /// neither clears a stored attachment nor resolves changes nothing, and is
    /// not recorded.
    ///
    /// `false` where the pass was dropped.
    pub(super) fn end_lazy_pass(&mut self) -> bool {
        let Some(lazy) = self.lazy.as_ref() else {
            return true;
        };
        if !lazy.begun {
            if !lazy.works_undrawn {
                stats::count(Counter::EmptyPasses);
                return false;
            }
            self.begin_undrawn_pass();
        }
        let command = self.command();
        end_pass(command.gpu, command.command_buffer);
        true
    }

    /// Leave a lazily begun pass which wrote only its attachments to be
    /// ordered against later work by what it touched, rather than by a
    /// barrier now.
    pub(super) fn leave_pending(&mut self) {
        let Some(lazy) = self.lazy.take() else {
            return;
        };
        let hazards = &mut self.command().hazards;
        for &(image, aspect) in &self.attachments {
            hazards.note_written(image, aspect, ATTACHMENT_WRITES);
        }
        for image in lazy.reads {
            hazards.note_read(image, vk::PipelineStageFlags::ALL_GRAPHICS);
        }
    }

    /// Order a blit's copy from `source` to `destination` after the earlier
    /// work it conflicts with, the encoder's own earlier copies included, and
    /// remember what it touches for the work after the encoder.
    pub(super) fn track_copy(&mut self, from: Operand, to: Operand) {
        let hazards = &self.command().hazards;
        let source = from.tracked();
        let destination = to.tracked();
        // Earlier work writes only tracked images, which no buffer or placed
        // texture shares memory with, so only a tracked source can conflict.
        let conflicts = source.is_some_and(|(image, _)| hazards.wrote(image))
            || match destination {
                Some((image, _)) => hazards.wrote(image) || hazards.read.contains(&image),
                // Earlier work may have read memory no tracked image names.
                None => true,
            };
        // A full barrier orders this encoder's earlier copies too.
        if conflicts && self.command().flush_hazards() {
            self.copy_accesses.clear();
        }
        if self.copy_accesses.conflicts(from, false) || self.copy_accesses.conflicts(to, true) {
            self.command().order_copies();
            self.copy_accesses.clear();
        }
        self.copy_accesses.note(from, false);
        self.copy_accesses.note(to, true);
        match destination {
            Some((image, aspect)) => {
                self.copies
                    .note_written(image, aspect, vk::AccessFlags::TRANSFER_WRITE)
            }
            None => {
                self.writes_elsewhere = true;
                self.command().writes_host_visible = true;
            }
        }
        if let Some((image, _)) = source {
            self.copies
                .note_read(image, vk::PipelineStageFlags::TRANSFER);
        }
    }

    /// Leave what a blit encoder which wrote only tracked images touched to
    /// be ordered against later work by a later conflict.
    pub(super) fn leave_copies_pending(&mut self) {
        let copies = std::mem::take(&mut self.copies);
        self.command().hazards.merge(&copies);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texels(level: u32, origin: [u32; 3], size: [u32; 3]) -> Texels {
        Texels {
            aspect: vk::ImageAspectFlags::COLOR,
            levels: (level, level + 1),
            layers: (0, 1),
            origin,
            size,
        }
    }

    #[test]
    fn texel_regions_overlap_only_where_they_share_texels() {
        let corner = texels(0, [0, 0, 0], [4, 4, 1]);
        assert!(corner.overlaps(&texels(0, [3, 3, 0], [4, 4, 1])));
        assert!(
            !corner.overlaps(&texels(0, [4, 0, 0], [4, 4, 1])),
            "beside it"
        );
        assert!(
            !corner.overlaps(&texels(1, [0, 0, 0], [4, 4, 1])),
            "another level"
        );
        let depth = Texels {
            aspect: vk::ImageAspectFlags::DEPTH,
            ..corner
        };
        assert!(!corner.overlaps(&depth), "another aspect");
    }

    #[test]
    fn hazard_src_stages_narrow_to_exact_producers() {
        use vk::Handle;
        let img = vk::Image::from_raw(1);

        let empty = Hazards::default();
        assert_eq!(empty.src_stages(), vk::PipelineStageFlags::ALL_COMMANDS);

        let mut render_only = Hazards::default();
        render_only.note_written(img, vk::ImageAspectFlags::COLOR, ATTACHMENT_WRITES);
        assert_eq!(render_only.src_stages(), ATTACHMENT_STAGES);

        let mut blit_only = Hazards::default();
        blit_only.note_written(
            img,
            vk::ImageAspectFlags::COLOR,
            vk::AccessFlags::TRANSFER_WRITE,
        );
        assert_eq!(blit_only.src_stages(), vk::PipelineStageFlags::TRANSFER);

        let mut read_only = Hazards::default();
        read_only.note_read(img, vk::PipelineStageFlags::ALL_GRAPHICS);
        assert_eq!(read_only.src_stages(), vk::PipelineStageFlags::ALL_GRAPHICS);

        let mut combined = Hazards::default();
        combined.merge(&render_only);
        combined.merge(&blit_only);
        assert_eq!(
            combined.src_stages(),
            ATTACHMENT_STAGES | vk::PipelineStageFlags::TRANSFER
        );
        combined.clear();
        assert!(combined.is_empty());
        assert_eq!(combined.src_stages(), vk::PipelineStageFlags::ALL_COMMANDS);
    }
}
