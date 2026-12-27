use super::*;

/// Every Metal buffer can be bound or copied any way, so every one is made
/// with every use.
pub(super) const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw()
        | vk::BufferUsageFlags::VERTEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// The share of a heap's budget, one part in this many, which optional
/// device copies leave to textures, render targets and swapchain images.
const OPTIONAL_COPY_RESERVE_DIVISOR: u64 = 4;

/// What a new buffer must hold before anything is written to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fill {
    /// Zero, as Metal's are: a guest may read one before writing it.
    Zero,
    /// Nothing, because the caller writes all of it before the device or the
    /// guest can read it.
    Overwritten,
}

impl Gpu {
    /// Usage flags for every Metal buffer created on this device, including
    /// `SHADER_DEVICE_ADDRESS` when `bufferDeviceAddress` is enabled and
    /// `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR` when ray tracing is
    /// enabled.
    pub(super) fn buffer_usage(&self) -> vk::BufferUsageFlags {
        let mut usage = BUFFER_USAGE;
        if self.buffer_device_address {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        if self.raytracing.is_some() {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        usage
    }

    /// 64-bit GPU device address of `buffer`, or `0` if BDA is unavailable or
    /// `buffer` is null.
    pub fn buffer_device_address(&self, buffer: vk::Buffer) -> u64 {
        if !self.buffer_device_address || buffer == vk::Buffer::null() {
            return 0;
        }
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: `buffer` belongs to this live device, was created with
        // `SHADER_DEVICE_ADDRESS`, and is bound to memory allocated with
        // `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`.
        unsafe { self.device.get_buffer_device_address(&info) }
    }

    pub(super) fn shared_memory_type(&self, bits: u32) -> Option<u32> {
        select_shared_memory_type(&self.memory, bits, self.unified_memory)
    }

    /// Device-local memory the host cannot see where there is some, which on
    /// a discrete adapter is video memory rather than the small mappable
    /// window into it; otherwise device-local host-coherent memory on UMA,
    /// otherwise any device-local type, otherwise any.
    pub(super) fn private_memory_type(&self, bits: u32) -> Option<u32> {
        select_private_memory_type(&self.memory, bits)
    }

    /// A Metal buffer: host visible so `-contents` can hand the guest a
    /// pointer, and usable by every stage Metal allows a buffer in.
    ///
    /// The memory is ordinary host memory, cached where the device offers it.
    /// A heap which is host-visible *and* device-local looks like the better
    /// answer and is the worse one: on a discrete adapter that is the PCI
    /// aperture, a few hundred megabytes wide and uncached, so a game which
    /// streams its world in overruns it and every byte the guest reads back
    /// through `-contents` crosses the bus. `MTLStorageModeShared` on a Mac
    /// with a discrete GPU is system memory too.
    pub fn create_buffer(&self, length: u64) -> Result<GpuBuffer, String> {
        self.create_buffer_with(length, true, false)
    }

    /// An `MTLStorageModePrivate` buffer, in device memory.
    ///
    /// Only the device reads and writes it, and only the device should hold
    /// it: a compute pass over host memory crosses the bus for every access,
    /// which made an FFT over a few megabytes take forty milliseconds a
    /// dispatch. Its `-contents` is null, as Metal's is.
    pub fn create_private_buffer(&self, length: u64, fill: Fill) -> Result<GpuBuffer, String> {
        self.create_buffer_with(length, fill == Fill::Zero, true)
    }

    fn create_buffer_with(
        &self,
        length: u64,
        zeroed: bool,
        private: bool,
    ) -> Result<GpuBuffer, String> {
        let info = vk::BufferCreateInfo::default()
            .size(length.max(4))
            .usage(self.buffer_usage())
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a well-formed create info on this live device.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|error| format!("vkCreateBuffer failed with {error:?}"))?;
        // Nothing is bound to the buffer until the guard is taken, so every
        // failure below destroys it on the way out.
        let buffer = Guard::new(buffer, |buffer| {
            // SAFETY: a buffer of this device's which was never bound.
            unsafe { self.device.destroy_buffer(buffer, None) };
        });
        // SAFETY: the buffer was just created by this device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(*buffer) };
        let heap = match private {
            true => self.private_buffer_heap(requirements.memory_type_bits)?,
            false => self.buffer_heap(requirements.memory_type_bits)?,
        };
        let allocation = heap.allocate(&self.device, requirements.size, requirements.alignment)?;
        let allocation = Guard::new(allocation, |allocation| {
            heap.free(&self.device, allocation);
        });
        // SAFETY: a fresh, unbound buffer and a range nothing else holds.
        unsafe {
            self.device
                .bind_buffer_memory(*buffer, allocation.memory, allocation.offset())
        }
        .map_err(|error| format!("vkBindBufferMemory failed with {error:?}"))?;
        let (buffer, allocation) = (buffer.take(), allocation.take());
        // A guest which reads a fresh buffer before writing it must not see the
        // bytes of a buffer this block last held. Memory the driver has just
        // handed over is already zero, and during a streaming burst - which is
        // where this matters, because it is gigabytes a second - almost all of
        // it is, so only a reused range is written over.
        let gpu_buffer = GpuBuffer {
            buffer,
            allocation,
            // Metal requires `-[MTLBuffer contents]` to be null for private
            // buffers even on unified memory where `allocation.contents` is
            // mapped internally for direct zeroing and initialization.
            contents: match private {
                true => std::ptr::null_mut(),
                false => allocation.contents,
            },
            length,
            private,
            placement: None,
        };
        if zeroed && !allocation.pristine {
            if allocation.contents.is_null() {
                // Unmapped, so the device zeroes it ahead of any work which
                // could read it.
                let filled = self.defer(|gpu, batch| {
                    batch.touch_buffer(gpu, buffer, None);
                    // SAFETY: the batch is recording, and the buffer lives
                    // until it has run: see `destroy_buffer`.
                    unsafe {
                        gpu.device.cmd_fill_buffer(
                            batch.command_buffer(),
                            buffer,
                            0,
                            vk::WHOLE_SIZE,
                            0,
                        )
                    };
                    Ok(())
                });
                if let Err(reason) = filled {
                    self.destroy_buffer(gpu_buffer);
                    return Err(reason);
                }
            } else {
                // SAFETY: the mapping covers this whole range.
                crate::stats::timed(crate::stats::Counter::BufferZeroMicros, || unsafe {
                    std::ptr::write_bytes(allocation.contents, 0, length as usize)
                });
            }
        }
        Ok(gpu_buffer)
    }

    /// Copy `bytes` into the start of a private buffer, ahead of whatever is
    /// submitted next.
    ///
    /// On unified-memory devices whose private heap is coherently mapped, write
    /// straight into the allocation and skip staging memory and deferred queue
    /// work (Vulkan guarantees host writes to `HOST_COHERENT` memory completed
    /// before `vkQueueSubmit` are visible to the device). Discrete GPUs and
    /// unmapped placement buffers keep the deferred staging copy.
    pub fn upload_to_private(&self, buffer: &GpuBuffer, bytes: &[u8]) -> Result<(), String> {
        let length = (bytes.len() as u64).min(buffer.length);
        if length == 0 {
            return Ok(());
        }
        if !buffer.allocation.contents.is_null() {
            // SAFETY: `allocation.contents` permanently maps at least
            // `buffer.length` bytes, `length <= buffer.length`, and this
            // newly created private buffer is not yet referenced by the GPU.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buffer.allocation.contents,
                    length as usize,
                )
            };
            return Ok(());
        }
        let target = buffer.buffer;
        self.defer(|gpu, batch| {
            let (staging, offset) = batch.stage(gpu, &bytes[..length as usize], 4)?;
            batch.touch_buffer(gpu, target, buffer.placement.as_deref());
            let region = vk::BufferCopy::default()
                .src_offset(offset)
                .dst_offset(0)
                .size(length);
            // SAFETY: the batch is recording; both buffers outlive it.
            unsafe {
                gpu.device
                    .cmd_copy_buffer(batch.command_buffer(), staging, target, &[region])
            };
            Ok(())
        })
    }

    /// A host-visible buffer whose bytes the caller overwrites in full before
    /// the device reads them, so a reused range is not zeroed first.
    pub fn create_staging_buffer(&self, length: u64) -> Result<GpuBuffer, String> {
        self.create_buffer_with(length, false, false)
    }

    /// Backing storage for a `VkAccelerationStructureKHR`, with 256-byte
    /// memory alignment (`VUID-VkAccelerationStructureCreateInfoKHR-offset-03734`)
    /// and `ACCELERATION_STRUCTURE_STORAGE_KHR | SHADER_DEVICE_ADDRESS` usage.
    pub fn create_accel_storage_buffer(&self, size: u64) -> Result<GpuBuffer, String> {
        let length = size.max(256);
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let info = vk::BufferCreateInfo::default()
            .size(length)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a well-formed create info on this live device.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|error| format!("vkCreateBuffer (accel storage) failed with {error:?}"))?;
        let buffer = Guard::new(buffer, |buffer| {
            // SAFETY: an unbound buffer of this device's.
            unsafe { self.device.destroy_buffer(buffer, None) };
        });
        // SAFETY: the buffer was just created by this device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(*buffer) };
        let (heap, private) = match self.private_buffer_heap(requirements.memory_type_bits) {
            Ok(heap) => (heap, true),
            Err(_) => (self.buffer_heap(requirements.memory_type_bits)?, false),
        };
        let alignment = requirements.alignment.max(256);
        let allocation = heap.allocate(&self.device, requirements.size, alignment)?;
        let allocation = Guard::new(allocation, |allocation| {
            heap.free(&self.device, allocation);
        });
        // SAFETY: a fresh, unbound buffer and an exclusive 256B-aligned range.
        unsafe {
            self.device
                .bind_buffer_memory(*buffer, allocation.memory, allocation.offset())
        }
        .map_err(|error| format!("vkBindBufferMemory (accel storage) failed with {error:?}"))?;
        Ok(GpuBuffer {
            buffer: buffer.take(),
            allocation: allocation.take(),
            contents: std::ptr::null_mut(),
            length,
            private,
            placement: None,
        })
    }

    /// Destroy a buffer this device made and return its range to the heap.
    ///
    /// The caller must have waited for every submission which referred to it.
    ///
    /// A private buffer a deferred transfer still names is kept until the
    /// device has run that transfer.
    pub fn destroy_buffer(&self, buffer: GpuBuffer) {
        // Only unmapped private buffers (discrete GPUs and placement buffers)
        // can ever be recorded into a deferred fill/upload batch.
        let buffer = match buffer.private && buffer.allocation.contents.is_null() {
            true => match self.defer_buffer_destruction(buffer) {
                Some(buffer) => buffer,
                None => return,
            },
            false => buffer,
        };
        self.destroy_buffer_now(buffer);
    }

    pub(super) fn destroy_buffer_now(&self, buffer: GpuBuffer) {
        // SAFETY: the caller guarantees the buffer is idle.
        unsafe { self.device.destroy_buffer(buffer.buffer, None) };
        let heap = match buffer.private {
            true => self.private_buffers.get(),
            false => self.buffers.get(),
        };
        if let Some(heap) = heap {
            heap.free(&self.device, buffer.allocation);
        }
        // Only now that the buffer is gone may its heap's memory go.
        drop(buffer.placement);
    }

    /// What the buffer heaps hold, for `ROSEMARY_METAL_STATS`: blocks, their
    /// size and the free part of it, or `None` while both are empty. Held
    /// minus free is what live buffers occupy, so a heap that grows while
    /// little of it is free is a guest holding buffers, and one that grows
    /// while much is free is fragmentation.
    pub fn heap_report(&self) -> Option<String> {
        let shared = self.buffers.get().map_or((0, 0, 0), Heap::usage);
        let private = self.private_buffers.get().map_or((0, 0, 0), Heap::usage);
        let images = self
            .private_images
            .iter()
            .filter_map(OnceLock::get)
            .map(Heap::usage)
            .fold((0, 0, 0), |sum, usage| {
                (sum.0 + usage.0, sum.1 + usage.1, sum.2 + usage.2)
            });
        let imported = self
            .host_imported
            .load(std::sync::atomic::Ordering::Relaxed);
        if shared.0 + private.0 + images.0 == 0 && imported == 0 {
            return None;
        }
        let usage = |(blocks, bytes, free): (usize, u64, u64)| {
            format!("{blocks}/{}MiB/{}MiB", bytes >> 20, free >> 20)
        };
        Some(format!(
            "shared_heap(blocks/held/free)={} private_heap={} image_heap={} host_imported={}MiB",
            usage(shared),
            usage(private),
            usage(images),
            imported >> 20,
        ))
    }

    /// The heap every Metal buffer is cut from.
    ///
    /// One heap, not one per requirement mask: every buffer this crate makes is
    /// created with the same usage flags, so every one of them reports the same
    /// admissible memory types.
    fn buffer_heap(&self, bits: u32) -> Result<&Heap, String> {
        if let Some(heap) = self.buffers.get() {
            return Ok(heap);
        }
        let index = self
            .shared_memory_type(bits)
            .ok_or("no Vulkan memory type is host visible and coherent")?;
        Ok(self
            .buffers
            .get_or_init(|| Heap::new(index, true, self.buffer_device_address)))
    }

    /// Whether the private-buffer heap can take `length` more bytes for an
    /// optional copy and keep [`OPTIONAL_COPY_RESERVE_DIVISOR`] of its budget.
    ///
    /// Metal's driver evicts a managed buffer's device copy under pressure; a
    /// Vulkan allocation cannot be evicted, so a guest holding thousands of
    /// managed buffers would otherwise fill device memory with copies and
    /// starve allocations which have no host fallback.
    pub(crate) fn private_memory_to_spare(&self, length: u64) -> bool {
        if !self.memory_budget {
            return true;
        }
        let Some(instance) = crate::vulkan::instance() else {
            return true;
        };
        let Some(memory_type) = self
            .private_buffers
            .get()
            .map(Heap::memory_type)
            .or_else(|| self.private_memory_type(u32::MAX))
        else {
            return true;
        };
        let heap = self.memory.memory_types[memory_type as usize].heap_index as usize;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: the extension is enabled on this device, and both structures
        // live across the call.
        unsafe { instance.get_physical_device_memory_properties2(self.physical, &mut properties) };
        let limit =
            budget.heap_budget[heap] - budget.heap_budget[heap] / OPTIONAL_COPY_RESERVE_DIVISOR;
        budget.heap_usage[heap].saturating_add(length) <= limit
    }

    /// The heap private buffers are cut from, of `private_memory_type`.
    /// Every buffer reports the same admissible types, so one heap serves.
    fn private_buffer_heap(&self, bits: u32) -> Result<&Heap, String> {
        if let Some(heap) = self.private_buffers.get() {
            return Ok(heap);
        }
        let index = self
            .private_memory_type(bits)
            .ok_or("no Vulkan memory type admits a private buffer")?;
        let flags = self.memory.memory_types[index as usize].property_flags;
        let mapped = self.unified_memory
            && flags.contains(
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
        Ok(self
            .private_buffers
            .get_or_init(|| Heap::new(index, mapped, self.buffer_device_address)))
    }

    /// What `image` needs, and whether the driver prefers or requires it to
    /// have memory of its own.
    fn image_memory_requirements(&self, image: vk::Image) -> (vk::MemoryRequirements, bool) {
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        let info = vk::ImageMemoryRequirementsInfo2::default().image(image);
        // SAFETY: an image of this device's, and a well-formed query chain.
        unsafe {
            self.device
                .get_image_memory_requirements2(&info, &mut requirements)
        };
        let requirements = requirements.memory_requirements;
        let dedicated = dedicated.prefers_dedicated_allocation == vk::TRUE
            || dedicated.requires_dedicated_allocation == vk::TRUE;
        (requirements, dedicated)
    }

    /// Bind a fresh image into a range of the private-image heap, or into
    /// memory of its own where the driver asks for that or the heap cannot
    /// grow. Transient attachments prefer `LAZILY_ALLOCATED` memory where the
    /// device exposes it.
    fn bind_private_image(
        &self,
        image: vk::Image,
        requirements: &vk::MemoryRequirements,
        dedicated: bool,
        transient: bool,
    ) -> Result<(Option<vk::DeviceMemory>, Option<(u32, Allocation)>), String> {
        let memory_type = if transient {
            select_transient_image_memory_type(&self.memory, requirements.memory_type_bits)
        } else {
            self.private_memory_type(requirements.memory_type_bits)
        }
        .ok_or("no Vulkan memory type admits the texture")?;
        let lazy_memory = self.memory.memory_types[memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED);
        let heap = &self.private_images[memory_type as usize];
        let heap = heap.get_or_init(|| Heap::new(memory_type, false, false));
        // A heap which cannot allocate another block may still leave room
        // for an allocation of exactly this image's size. Lazily allocated
        // memory is bound directly so tile-only attachments do not reserve a
        // 64 MiB suballocator block.
        let pooled = match dedicated || lazy_memory {
            true => None,
            false => heap
                .allocate(&self.device, requirements.size, requirements.alignment)
                .ok(),
        };
        if let Some(allocation) = pooled {
            let allocation = Guard::new(allocation, |allocation| {
                heap.free(&self.device, allocation);
            });
            // SAFETY: a fresh, unbound image and a range nothing else holds.
            unsafe {
                self.device
                    .bind_image_memory(image, allocation.memory, allocation.offset())
            }
            .map_err(|error| format!("vkBindImageMemory failed with {error:?}"))?;
            return Ok((None, Some((memory_type, allocation.take()))));
        }
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push_next(&mut dedicated);
        // SAFETY: a well-formed allocation on this live device, dedicated to
        // an image of its own.
        let memory = unsafe { self.device.allocate_memory(&info, None) }
            .map_err(|error| format!("vkAllocateMemory failed with {error:?}"))?;
        let memory = Guard::new(memory, |memory| {
            // SAFETY: memory of this device's, bound to nothing which survives.
            unsafe { self.device.free_memory(memory, None) };
        });
        // SAFETY: fresh, unbound image and memory from this device.
        unsafe { self.device.bind_image_memory(image, *memory, 0) }
            .map_err(|error| format!("vkBindImageMemory failed with {error:?}"))?;
        Ok((Some(memory.take()), None))
    }

    /// The buffer of zeros `zero_image` copies from.
    fn zero_source(&self) -> Result<vk::Buffer, String> {
        if let Some(buffer) = self.zeros.get() {
            return Ok(*buffer);
        }
        let made = self.create_buffer(ZERO_SOURCE)?;
        let kept = *self.zeros.get_or_init(|| made.buffer);
        if kept != made.buffer {
            self.destroy_buffer(made);
        }
        Ok(kept)
    }

    /// Record zeroing every texel of `image`, as fresh memory would read. It
    /// must already be in `GENERAL`.
    fn zero_image(
        &self,
        batch: &mut super::deferred::Batch,
        image: vk::Image,
        description: &ImageDescription,
        range: vk::ImageSubresourceRange,
        zeros: Option<vk::Buffer>,
    ) {
        batch.touch_image(self, image);
        let command_buffer = batch.command_buffer();
        let layout = vk::ImageLayout::GENERAL;
        if range
            .aspect_mask
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        {
            let value = vk::ClearDepthStencilValue::default();
            // SAFETY: the batch is recording, and the image is this device's.
            unsafe {
                self.device.cmd_clear_depth_stencil_image(
                    command_buffer,
                    image,
                    layout,
                    &value,
                    &[range],
                )
            };
            return;
        }
        // Vulkan cannot clear a block-compressed image, so it is copied over.
        let Some(zeros) = zeros else {
            let value = vk::ClearColorValue::default();
            // SAFETY: as above.
            unsafe {
                self.device
                    .cmd_clear_color_image(command_buffer, image, layout, &value, &[range])
            };
            return;
        };
        let regions = zeroing_copies(description, ZERO_SOURCE);
        // SAFETY: as above; every region reads within the zero source.
        unsafe {
            self.device
                .cmd_copy_buffer_to_image(command_buffer, zeros, image, layout, &regions)
        };
    }

    pub fn create_image(&self, description: &ImageDescription) -> Result<GpuImage, String> {
        self.create_image_in(description, None)
    }

    /// The memory an image of this description needs, which is what a heap
    /// quotes for it.
    pub fn image_requirements(
        &self,
        description: &ImageDescription,
    ) -> Result<vk::MemoryRequirements, String> {
        self.image_requirements_with(description, false)
    }

    /// The memory an image of this description needs when placed in a shared
    /// placement heap: covers both the `VK_EXT_host_image_copy` layout (when
    /// supported) and the plain fallback layout so placement always fits.
    pub fn shared_placement_image_requirements(
        &self,
        description: &ImageDescription,
    ) -> Result<vk::MemoryRequirements, String> {
        let base = self.image_requirements_with(description, false)?;
        if self.host_image_copy.is_none() {
            return Ok(base);
        }
        let Ok(host) = self.image_requirements_with(description, true) else {
            return Ok(base);
        };
        let shared_bits = base.memory_type_bits & host.memory_type_bits;
        if shared_bits == 0 {
            return Ok(base);
        }
        Ok(vk::MemoryRequirements {
            size: base.size.max(host.size),
            alignment: base.alignment.max(host.alignment),
            memory_type_bits: shared_bits,
        })
    }

    fn image_requirements_with(
        &self,
        description: &ImageDescription,
        request_host_transfer: bool,
    ) -> Result<vk::MemoryRequirements, String> {
        let (image, _) = self.new_image(description, request_host_transfer)?;
        // SAFETY: the image was just created by this device.
        let requirements = unsafe { self.device.get_image_memory_requirements(image) };
        // SAFETY: never bound or used.
        unsafe { self.device.destroy_image(image, None) };
        Ok(requirements)
    }

    /// Whether `VK_EXT_host_image_copy` permits adding `HOST_TRANSFER_EXT` to
    /// an image with `description`, `flags`, `usage`, and `samples`.
    fn supports_host_transfer(
        &self,
        description: &ImageDescription,
        flags: vk::ImageCreateFlags,
        usage: vk::ImageUsageFlags,
        samples: vk::SampleCountFlags,
    ) -> bool {
        if self.host_image_copy.is_none()
            || samples != vk::SampleCountFlags::TYPE_1
            || usage.contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
        {
            return false;
        }
        let Some(instance) = crate::vulkan::instance() else {
            return false;
        };
        let mut format3 = vk::FormatProperties3::default();
        let mut format2 = vk::FormatProperties2::default().push_next(&mut format3);
        // SAFETY: `host_image_copy` is only enabled on Vulkan 1.3+, where
        // `FormatProperties3` is core, and both structs live across the call.
        unsafe {
            instance.get_physical_device_format_properties2(
                self.physical,
                description.format,
                &mut format2,
            );
        }
        if !format3
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER_EXT)
        {
            return false;
        }
        // SAFETY: `self.physical` belongs to `instance`.
        unsafe {
            instance.get_physical_device_image_format_properties(
                self.physical,
                description.format,
                description.image_type,
                vk::ImageTiling::OPTIMAL,
                usage | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
                flags,
            )
        }
        .is_ok()
    }

    /// An unbound image for `description`, and the usage it was made with.
    fn new_image(
        &self,
        description: &ImageDescription,
        request_host_transfer: bool,
    ) -> Result<(vk::Image, vk::ImageUsageFlags), String> {
        let samples = sample_count(description.samples).ok_or_else(|| {
            format!(
                "texture has invalid Metal sample count {}",
                description.samples
            )
        })?;
        let mut usage = select_image_usage(description.format, description.usage);
        let mut flags = vk::ImageCreateFlags::empty();
        if description.cube {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        // A texture view of another format needs a mutable-format image.
        // `PixelFormatView` asks for any compatible format; without it Metal
        // still allows the sRGB twin, which a format list names so the driver
        // can keep its compression.
        let twin = [
            description.format,
            srgb_twin(description.format).unwrap_or_default(),
        ];
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&twin);
        let any_format = description.usage & USAGE_PIXEL_FORMAT_VIEW != 0;
        if any_format || twin[1] != vk::Format::UNDEFINED {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        // A storage image whose twin is sRGB needs the extended usage flag:
        // the sRGB format is never a storage format.
        if usage.contains(vk::ImageUsageFlags::STORAGE)
            && (any_format || is_srgb(twin[1]) || is_srgb(twin[0]))
        {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        if request_host_transfer && self.supports_host_transfer(description, flags, usage, samples)
        {
            usage |= vk::ImageUsageFlags::HOST_TRANSFER_EXT;
        }
        let mut info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(description.image_type)
            .format(description.format)
            .extent(vk::Extent3D {
                width: description.width.max(1),
                height: description.height.max(1),
                depth: description.depth.max(1),
            })
            .mip_levels(description.levels.max(1))
            .array_layers(description.layers.max(1))
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if !any_format && twin[1] != vk::Format::UNDEFINED {
            info = info.push_next(&mut format_list);
        }
        // SAFETY: a well-formed create info on this live device.
        let image = unsafe { self.device.create_image(&info, None) }
            .map_err(|error| format!("vkCreateImage failed with {error:?}"))?;
        Ok((image, usage))
    }

    /// An image in memory of its own, or `placed` at an offset into a
    /// placement heap's.
    pub fn create_image_in(
        &self,
        description: &ImageDescription,
        placed: Option<(Arc<Placement>, u64)>,
    ) -> Result<GpuImage, String> {
        let samples = sample_count(description.samples).ok_or_else(|| {
            format!(
                "texture has invalid Metal sample count {}",
                description.samples
            )
        })?;
        let shared_placement = placed.as_ref().is_some_and(|(p, _)| p.is_shared());
        let (mut raw_image, mut usage) = self.new_image(description, shared_placement)?;
        let (mut requirements, mut dedicated) = self.image_memory_requirements(raw_image);
        // If the `HOST_TRANSFER_EXT` layout does not fit the placement heap's
        // bounds, alignment, or memory type, retry without `HOST_TRANSFER_EXT`.
        if let Some((placement, offset)) = placed.as_ref()
            && usage.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT)
            && placement.admits(&requirements, *offset).is_err()
        {
            // SAFETY: freshly created image, never bound or used.
            unsafe { self.device.destroy_image(raw_image, None) };
            (raw_image, usage) = self.new_image(description, false)?;
            (requirements, dedicated) = self.image_memory_requirements(raw_image);
        }
        // Everything below can fail; the guards unwind what has been made so
        // far, and only the last statement of the function takes them.
        let image = Guard::new(raw_image, |image| {
            // SAFETY: an image of this device's, referred to by nothing.
            unsafe { self.device.destroy_image(image, None) };
        });
        let transient = usage.contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT);
        let (memory, placement) = match placed {
            None => {
                let memory =
                    self.bind_private_image(*image, &requirements, dedicated, transient)?;
                let memory = Guard::new(memory, |(memory, heap)| {
                    if let Some(memory) = memory {
                        // SAFETY: memory of this device's, bound to nothing
                        // which survives.
                        unsafe { self.device.free_memory(memory, None) };
                    }
                    if let Some((memory_type, allocation)) = heap {
                        self.private_images[memory_type as usize]
                            .get()
                            .expect("the heap the range came from")
                            .free(&self.device, allocation);
                    }
                });
                (Some(memory), None)
            }
            Some((placement, offset)) => {
                placement.admits(&requirements, offset)?;
                // SAFETY: a fresh, unbound image, and a range of the heap's
                // memory `admits` checked.
                unsafe {
                    self.device
                        .bind_image_memory(*image, placement.memory, offset)
                }
                .map_err(|error| format!("vkBindImageMemory failed with {error:?}"))?;
                (None, Some(placement))
            }
        };
        let aspect = aspect_of(description.format);
        let levels = description.levels.max(1);
        let layers = description.layers.max(1);
        // Metal's new textures read as zeros; a reused heap range does not.
        // Transient (memoryless) attachments omit TRANSFER_DST per Vulkan
        // VUID-VkImageCreateInfo-usage-00963 and have undefined initial contents
        // in Metal, so they are never cleared via transfer commands.
        let reused = !transient
            && memory
                .as_ref()
                .and_then(|memory| memory.1)
                .is_some_and(|(_, allocation)| !allocation.pristine);
        let zeros = match reused && block_extent(description.format) != (1, 1) {
            true => Some(self.zero_source()?),
            false => None,
        };
        let view = self.create_view(*image, description, usage)?;
        let view = Guard::new(view, |view| {
            // SAFETY: a view of this device's which nothing has used.
            unsafe { self.device.destroy_image_view(view, None) };
        });
        // Every texture stays in `GENERAL` from creation: see `render_pass`.
        // Textures placed in a shared placement heap must transition
        // synchronously before returning so a deferred `UNDEFINED -> GENERAL`
        // layout transition can never execute after subsequent CPU writes to an
        // aliasing buffer at the same heap offset.
        let range = vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: levels,
            base_array_layer: 0,
            layer_count: layers,
        };
        let mut need_defer = true;
        if let Some(shared_placement) = placement.as_ref().filter(|p| p.is_shared()) {
            if usage.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT)
                && let Some(hic) = &self.host_image_copy
            {
                // Host-side layout transition completes synchronously on the
                // CPU with zero queue submission or fence wait, so it never
                // deadlocks behind an in-flight `MTLSharedEvent` wait and never
                // races subsequent CPU writes to an aliasing buffer.
                let transition = vk::HostImageLayoutTransitionInfoEXT::default()
                    .image(*image)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .subresource_range(range);
                // SAFETY: `image` is bound, created with `HOST_TRANSFER_EXT`,
                // and `GENERAL` was verified in `pCopyDstLayouts`.
                unsafe { hic.transition_image_layout(&[transition]) }
                    .map_err(|error| format!("vkTransitionImageLayoutEXT failed with {error:?}"))?;
                need_defer = false;
            } else {
                // Drain commits so `event_waits_in_flight` reflects any wait
                // encoded before this call.
                self.recorder.wait_for_commits();
                if self
                    .event_waits_in_flight
                    .load(std::sync::atomic::Ordering::Acquire)
                    == 0
                {
                    struct SharedTransitionOwner {
                        device: Device,
                        image: vk::Image,
                        _placement: Arc<Placement>,
                        destroy_on_drop: std::sync::atomic::AtomicBool,
                    }
                    impl Drop for SharedTransitionOwner {
                        fn drop(&mut self) {
                            if self
                                .destroy_on_drop
                                .load(std::sync::atomic::Ordering::Acquire)
                            {
                                // SAFETY: the immediate command buffer referencing this
                                // image either never submitted or has been retired.
                                unsafe { self.device.destroy_image(self.image, None) };
                            }
                        }
                    }
                    let owner = Arc::new(SharedTransitionOwner {
                        device: self.device.clone(),
                        image: *image,
                        _placement: Arc::clone(shared_placement),
                        destroy_on_drop: std::sync::atomic::AtomicBool::new(false),
                    });
                    let barrier = vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(range)
                        .dst_access_mask(
                            vk::AccessFlags::MEMORY_READ
                                | vk::AccessFlags::MEMORY_WRITE
                                | vk::AccessFlags::HOST_READ
                                | vk::AccessFlags::HOST_WRITE,
                        );
                    if let Err(reason) =
                        self.one_shot_owned(Arc::clone(&owner), |device, command_buffer, _| {
                            // SAFETY: recording into the immediate command buffer;
                            // `owner` keeps the image and placement memory alive until
                            // the submission completes or retires from quarantine.
                            unsafe {
                                device.cmd_pipeline_barrier(
                                    command_buffer,
                                    vk::PipelineStageFlags::TOP_OF_PIPE,
                                    vk::PipelineStageFlags::ALL_COMMANDS
                                        | vk::PipelineStageFlags::HOST,
                                    vk::DependencyFlags::empty(),
                                    &[],
                                    &[],
                                    &[barrier],
                                )
                            };
                        })
                    {
                        // Hand image destruction to `owner` so a quarantined submission
                        // never sees its image destroyed before retirement.
                        let _ = image.take();
                        owner
                            .destroy_on_drop
                            .store(true, std::sync::atomic::Ordering::Release);
                        return Err(reason);
                    }
                    need_defer = false;
                } else {
                    // FIXME (ACCURACY): without `VK_EXT_host_image_copy`,
                    // submitting and waiting on the single Vulkan queue while an
                    // `MTLSharedEvent` wait is in flight would deadlock before
                    // the host can signal the event. Falling back to the
                    // deferred batch avoids the deadlock, though a subsequent
                    // CPU write to an aliasing buffer before commit can race
                    // the deferred transition.
                    super::trace(
                        "shared placement texture creation behind in-flight MTLSharedEvent wait: \
                         deferring layout transition to avoid deadlock",
                    );
                }
            }
        }
        if need_defer {
            // Nothing below may fail once the transition is recorded, because
            // the batch then names the image.
            self.defer(|gpu, batch| {
                batch.name(gpu, *image, placement.as_deref());
                let barrier = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(*image)
                    .subresource_range(range)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                // SAFETY: recording into the batch's command buffer, which the
                // batch lock gives this thread alone.
                unsafe {
                    gpu.device.cmd_pipeline_barrier(
                        batch.command_buffer(),
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier],
                    )
                };
                if reused {
                    gpu.zero_image(batch, *image, description, range, zeros);
                }
                Ok(())
            })?;
        }
        let view = view.take();
        let (memory, heap) = memory.map_or((None, None), Guard::take);
        Ok(GpuImage {
            image: image.take(),
            memory,
            heap,
            placement,
            view,
            components: view_components(description.components, usage),
            format: description.format,
            aspect: aspect_of(description.format),
            width: description.width.max(1),
            height: description.height.max(1),
            depth: description.depth.max(1),
            levels: description.levels.max(1),
            layers: description.layers.max(1),
            samples,
            base_level: 0,
            base_layer: 0,
            usage,
        })
    }

    fn create_view(
        &self,
        image: vk::Image,
        description: &ImageDescription,
        usage: vk::ImageUsageFlags,
    ) -> Result<vk::ImageView, String> {
        let view_type = description.view_type;
        let mut view_usage = vk::ImageViewUsageCreateInfo::default()
            .usage(usage & !vk::ImageUsageFlags::HOST_TRANSFER_EXT);
        let mut info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(description.format)
            .components(view_components(description.components, usage))
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: single_aspect(aspect_of(description.format)),
                base_mip_level: 0,
                level_count: description.levels.max(1),
                base_array_layer: 0,
                layer_count: description.layers.max(1),
            });
        if usage.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT) {
            info = info.push_next(&mut view_usage);
        }
        // SAFETY: the image belongs to this device and outlives the view.
        unsafe { self.device.create_image_view(&info, None) }
            .map_err(|error| format!("vkCreateImageView failed with {error:?}"))
    }

    /// A texture view: `source`'s image seen through another format, view
    /// type, or range of its levels and layers. The image is still `source`'s,
    /// and so is its memory; only the view is this image's own.
    #[allow(clippy::too_many_arguments)]
    pub fn create_texture_view(
        &self,
        source: &GpuImage,
        format: vk::Format,
        view_type: vk::ImageViewType,
        levels: std::ops::Range<u32>,
        layers: std::ops::Range<u32>,
        components: vk::ComponentMapping,
        view_aspect: vk::ImageAspectFlags,
    ) -> Result<GpuImage, String> {
        let aspect = aspect_of(format);
        // An sRGB format is never a storage format, so a view of one cannot
        // carry the storage usage its image may have. Views never carry
        // `HOST_TRANSFER_EXT` because host copies target `VkImage` directly.
        let mut usage = source.usage & !vk::ImageUsageFlags::HOST_TRANSFER_EXT;
        if is_srgb(format) {
            usage &= !vk::ImageUsageFlags::STORAGE;
        }
        let components = view_components(components, usage);
        let mut view_usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(source.image)
            .view_type(view_type)
            .format(format)
            .components(components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: view_aspect,
                base_mip_level: levels.start,
                level_count: levels.len().max(1) as u32,
                base_array_layer: layers.start,
                layer_count: layers.len().max(1) as u32,
            })
            .push_next(&mut view_usage);
        // SAFETY: the image belongs to this device and outlives the view,
        // because the view texture retains the texture that owns it.
        let view = unsafe { self.device.create_image_view(&info, None) }
            .map_err(|error| format!("vkCreateImageView failed with {error:?}"))?;
        Ok(GpuImage {
            image: source.image,
            memory: None,
            heap: None,
            placement: None,
            view,
            components,
            format,
            aspect,
            width: source.width,
            height: source.height,
            depth: source.depth,
            levels: levels.len().max(1) as u32,
            layers: layers.len().max(1) as u32,
            samples: source.samples,
            base_level: levels.start,
            base_layer: layers.start,
            usage,
        })
    }

    /// Destroy only the view of a texture view; the image is its parent's.
    pub fn destroy_view(&self, image: GpuImage) {
        let image = GpuImage {
            image: vk::Image::null(),
            memory: None,
            heap: None,
            placement: None,
            ..image
        };
        if let Some(image) = self.defer_destruction(image) {
            self.destroy_image_now(image);
        }
    }

    /// A view of one mip level of one array slice, which is what a framebuffer
    /// attachment must be.
    ///
    /// A texture's own view covers every level and every layer, and is what a
    /// shader samples. Metal names a level and a slice on a render pass
    /// attachment, and a game which renders a blur pyramid names a different
    /// one in every pass.
    pub fn create_attachment_view(
        &self,
        image: &GpuImage,
        level: u32,
        slice: u32,
    ) -> Result<vk::ImageView, String> {
        let mut view_usage = vk::ImageViewUsageCreateInfo::default()
            .usage(image.usage & !vk::ImageUsageFlags::HOST_TRANSFER_EXT);
        let mut info = vk::ImageViewCreateInfo::default()
            .image(image.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(image.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: image.aspect,
                base_mip_level: level
                    .clamp(image.base_level, image.base_level + image.levels.max(1) - 1),
                level_count: 1,
                base_array_layer: slice
                    .clamp(image.base_layer, image.base_layer + image.layers.max(1) - 1),
                layer_count: 1,
            });
        if !view_usage.usage.is_empty() {
            info = info.push_next(&mut view_usage);
        }
        // SAFETY: the image belongs to this device and outlives the view.
        unsafe { self.device.create_image_view(&info, None) }
            .map_err(|error| format!("vkCreateImageView failed with {error:?}"))
    }

    /// Destroy an image this device made. The caller must have waited for
    /// every submission which referred to it; a deferred transfer which
    /// still names it keeps it until the device has run that transfer.
    pub fn destroy_image(&self, image: GpuImage) {
        if let Some(image) = self.defer_destruction(image) {
            self.destroy_image_now(image);
        }
    }

    pub(super) fn destroy_image_now(&self, image: GpuImage) {
        // SAFETY: the caller guarantees the image is idle.
        unsafe {
            self.device.destroy_image_view(image.view, None);
            self.device.destroy_image(image.image, None);
            if let Some(memory) = image.memory {
                self.device.free_memory(memory, None);
            }
        }
        if let Some((memory_type, allocation)) = image.heap
            && let Some(heap) = self.private_images[memory_type as usize].get()
        {
            heap.free(&self.device, allocation);
        }
        // Only now that the image is gone may its heap's memory go.
        drop(image.placement);
    }

    pub fn create_shader_module(
        &self,
        words: &[u32],
        entry: &str,
    ) -> Result<vk::ShaderModule, String> {
        dump_spirv(entry, words);
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: `words` lives across the call and is SPIR-V this process emitted.
        unsafe { self.device.create_shader_module(&info, None) }
            .map_err(|error| format!("vkCreateShaderModule failed with {error:?}"))
    }

    /// One descriptor-set layout per distinct binding shape, shared across the
    /// pipelines which declare it.
    pub fn descriptor_set_layout(
        &self,
        bindings: &[(u32, vk::DescriptorType)],
        stages: vk::ShaderStageFlags,
        push: bool,
    ) -> Result<vk::DescriptorSetLayout, String> {
        let mut key = bindings.to_vec();
        key.sort_unstable();
        key.dedup();
        let key = (key, stages, push);
        // Not held across creation, so a miss cannot block other threads'
        // hits; see `RenderPipeline::variant`.
        if let Some(layout) = self
            .layouts
            .lock()
            .expect("descriptor layout cache")
            .get(&key)
        {
            return Ok(*layout);
        }
        let entries = key
            .0
            .iter()
            .map(|(binding, kind)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(*binding)
                    .descriptor_type(*kind)
                    .descriptor_count(1)
                    .stage_flags(stages)
            })
            .collect::<Vec<_>>();
        let flags = if push {
            vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
        } else {
            vk::DescriptorSetLayoutCreateFlags::empty()
        };
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(flags)
            .bindings(&entries);
        let layout = crate::stats::timed(crate::stats::Counter::DescriptorLayoutMicros, || {
            // SAFETY: the bindings live across the call.
            unsafe { self.device.create_descriptor_set_layout(&info, None) }
                .map_err(|error| format!("vkCreateDescriptorSetLayout failed with {error:?}"))
        })?;
        crate::stats::count(crate::stats::Counter::DescriptorLayoutsCreated);
        let mut cache = self.layouts.lock().expect("descriptor layout cache");
        match cache.entry(key) {
            std::collections::hash_map::Entry::Occupied(made) => {
                // Another thread made it first; this one was never recorded.
                // SAFETY: a layout of this device's which nothing refers to.
                unsafe { self.device.destroy_descriptor_set_layout(layout, None) };
                Ok(*made.get())
            }
            std::collections::hash_map::Entry::Vacant(slot) => Ok(*slot.insert(layout)),
        }
    }

    /// Every attachment is used in `GENERAL` layout.
    ///
    /// Metal has no image layouts: a texture is a texture, and a game rebinds
    /// one as an attachment, a sampled texture and a blit source in any order.
    /// Reconstructing Vulkan's optimal layouts would need per-subresource
    /// tracking across command buffers and threads. `GENERAL` is valid for
    /// every use and costs bandwidth on some hardware, not correctness.
    ///
    /// Using the optimal layout inside the pass and `GENERAL` outside it, which
    /// needs no tracking at all, was measured and is much worse: the home page
    /// went from 6.65 ms of device time a frame to 12.0 ms on a GTX 1660 SUPER,
    /// because each of the twenty-five passes in a frame then decompresses its
    /// attachments on the way out.
    pub fn render_pass(&self, key: &RenderPassKey) -> Result<vk::RenderPass, String> {
        // Not held across creation, so a miss cannot block other threads'
        // hits; see `RenderPipeline::variant`.
        if let Some(pass) = self
            .render_passes
            .lock()
            .expect("render pass cache")
            .get(key)
        {
            return Ok(*pass);
        }
        let mut attachments = Vec::new();
        let mut packed_colors = Vec::new();
        for (format, load, store) in &key.colors {
            packed_colors.push(
                vk::AttachmentReference::default()
                    .attachment(attachments.len() as u32)
                    .layout(vk::ImageLayout::GENERAL),
            );
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(*format)
                    .samples(key.samples)
                    .load_op(*load)
                    .store_op(*store)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::GENERAL)
                    .final_layout(vk::ImageLayout::GENERAL),
            );
        }
        let colors = key
            .color_slots
            .iter()
            .map(|slot| match slot {
                Some(index) => packed_colors[*index as usize],
                None => vk::AttachmentReference::default().attachment(vk::ATTACHMENT_UNUSED),
            })
            .collect::<Vec<_>>();
        if key.depth.is_some() && key.stencil.is_some() && !key.depth_stencil_shared {
            return Err(
                "Vulkan requires depth and stencil to share one attachment image".to_owned(),
            );
        }
        let depth_stencil = match (key.depth, key.stencil) {
            (
                Some((depth_format, depth_load, depth_store)),
                Some((stencil_format, stencil_load, stencil_store)),
            ) => {
                if depth_format != stencil_format {
                    return Err(
                        "one legacy depth/stencil attachment cannot have two formats".to_owned(),
                    );
                }
                Some((
                    depth_format,
                    depth_load,
                    depth_store,
                    stencil_load,
                    stencil_store,
                ))
            }
            (Some((format, load, store)), None) => Some((
                format,
                load,
                store,
                vk::AttachmentLoadOp::DONT_CARE,
                vk::AttachmentStoreOp::DONT_CARE,
            )),
            (None, Some((format, load, store))) => Some((
                format,
                vk::AttachmentLoadOp::DONT_CARE,
                vk::AttachmentStoreOp::DONT_CARE,
                load,
                store,
            )),
            (None, None) => None,
        };
        let depth = depth_stencil.map(|(format, load, store, stencil_load, stencil_store)| {
            let reference = vk::AttachmentReference::default()
                .attachment(attachments.len() as u32)
                .layout(vk::ImageLayout::GENERAL);
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(format)
                    .samples(key.samples)
                    .load_op(load)
                    .store_op(store)
                    .stencil_load_op(stencil_load)
                    .stencil_store_op(stencil_store)
                    .initial_layout(vk::ImageLayout::GENERAL)
                    .final_layout(vk::ImageLayout::GENERAL),
            );
            reference
        });
        // Metal resolves a multisampled attachment by naming the destination
        // on the pass descriptor; Vulkan does it with a second attachment the
        // subpass names positionally, so a colour without a resolve still needs
        // an entry. The resolve attachments follow the depth one, which is the
        // order `begin_render_pass` builds the framebuffer's views in.
        let mut packed_resolves = Vec::new();
        if key.color_resolves.iter().any(Option::is_some) {
            for format in &key.color_resolves {
                let Some(format) = format else {
                    packed_resolves
                        .push(vk::AttachmentReference::default().attachment(vk::ATTACHMENT_UNUSED));
                    continue;
                };
                packed_resolves.push(
                    vk::AttachmentReference::default()
                        .attachment(attachments.len() as u32)
                        .layout(vk::ImageLayout::GENERAL),
                );
                attachments.push(
                    vk::AttachmentDescription::default()
                        .format(*format)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                        .initial_layout(vk::ImageLayout::GENERAL)
                        .final_layout(vk::ImageLayout::GENERAL),
                );
            }
        }
        let resolves = if packed_resolves.is_empty() {
            Vec::new()
        } else {
            key.color_slots
                .iter()
                .map(|slot| match slot {
                    Some(index) => packed_resolves[*index as usize],
                    None => vk::AttachmentReference::default().attachment(vk::ATTACHMENT_UNUSED),
                })
                .collect::<Vec<_>>()
        };
        // Vulkan's depth/stencil resolve destination is one further
        // attachment, after the colour resolves, and the subpass names it
        // through an extension structure `vkCreateRenderPass` cannot carry.
        let depth_resolve = key.depth_resolve.map(|resolve| {
            let reference = vk::AttachmentReference::default()
                .attachment(attachments.len() as u32)
                .layout(vk::ImageLayout::GENERAL);
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(resolve.format)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::GENERAL)
                    .final_layout(vk::ImageLayout::GENERAL),
            );
            (resolve, reference)
        });
        let pass = crate::stats::timed(crate::stats::Counter::RenderPassMicros, || {
            match depth_resolve {
                Some((resolve, reference)) => self.create_depth_resolving_pass(
                    &attachments,
                    &colors,
                    &resolves,
                    depth,
                    resolve,
                    reference,
                ),
                None => {
                    let mut subpass = vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&colors);
                    if !resolves.is_empty() {
                        subpass = subpass.resolve_attachments(&resolves);
                    }
                    if let Some(depth) = &depth {
                        subpass = subpass.depth_stencil_attachment(depth);
                    }
                    let subpasses = [subpass];
                    let info = vk::RenderPassCreateInfo::default()
                        .attachments(&attachments)
                        .subpasses(&subpasses);
                    // SAFETY: every borrowed slice lives across the call.
                    unsafe { self.device.create_render_pass(&info, None) }
                        .map_err(|error| format!("vkCreateRenderPass failed with {error:?}"))
                }
            }
        })?;
        crate::stats::count(crate::stats::Counter::RenderPassesCreated);
        let mut cache = self.render_passes.lock().expect("render pass cache");
        match cache.entry(key.clone()) {
            std::collections::hash_map::Entry::Occupied(made) => {
                // Another thread made it first; this one was never recorded.
                // SAFETY: a render pass of this device's which nothing refers to.
                unsafe { self.device.destroy_render_pass(pass, None) };
                Ok(*made.get())
            }
            std::collections::hash_map::Entry::Vacant(slot) => Ok(*slot.insert(pass)),
        }
    }

    /// The same subpass through `vkCreateRenderPass2`, which is the only form
    /// that can name a depth/stencil resolve attachment.
    ///
    /// The version-two structures carry exactly the version-one fields plus a
    /// `pNext`, so the descriptions and references are converted rather than
    /// described twice: one shape of render pass, whichever call creates it.
    fn create_depth_resolving_pass(
        &self,
        attachments: &[vk::AttachmentDescription],
        colors: &[vk::AttachmentReference],
        resolves: &[vk::AttachmentReference],
        depth: Option<vk::AttachmentReference>,
        resolve: DepthResolve,
        reference: vk::AttachmentReference,
    ) -> Result<vk::RenderPass, String> {
        let creation = self
            .depth_stencil_resolve
            .as_ref()
            .ok_or("a render pass resolves depth on a device without depth/stencil resolve")?;
        let attachments = attachments.iter().map(description2).collect::<Vec<_>>();
        let colors = colors.iter().map(reference2).collect::<Vec<_>>();
        let resolves = resolves.iter().map(reference2).collect::<Vec<_>>();
        let depth = depth.map(|depth| reference2(&depth));
        let destination = reference2(&reference);
        let mut resolve_state = vk::SubpassDescriptionDepthStencilResolve::default()
            .depth_resolve_mode(resolve.depth_mode)
            .stencil_resolve_mode(resolve.stencil_mode)
            .depth_stencil_resolve_attachment(&destination);
        let mut subpass = vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colors);
        if !resolves.is_empty() {
            subpass = subpass.resolve_attachments(&resolves);
        }
        if let Some(depth) = &depth {
            subpass = subpass.depth_stencil_attachment(depth);
        }
        subpass = subpass.push_next(&mut resolve_state);
        let subpasses = [subpass];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&subpasses);
        // SAFETY: every borrowed slice and the extension structure live across
        // the call, and the entry point is the device's own or the one loaded
        // for `VK_KHR_create_renderpass2`.
        unsafe {
            match &creation.renderpass2 {
                Some(api) => api.create_render_pass2(&info, None),
                None => self.device.create_render_pass2(&info, None),
            }
        }
        .map_err(|error| format!("vkCreateRenderPass2 failed with {error:?}"))
    }

    pub fn create_framebuffer(
        &self,
        pass: vk::RenderPass,
        views: &[vk::ImageView],
        width: u32,
        height: u32,
        layers: u32,
    ) -> Result<vk::Framebuffer, String> {
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(pass)
            .attachments(views)
            .width(width.max(1))
            .height(height.max(1))
            .layers(layers.max(1));
        // SAFETY: the views outlive the framebuffer's use in this frame.
        unsafe { self.device.create_framebuffer(&info, None) }
            .map_err(|error| format!("vkCreateFramebuffer failed with {error:?}"))
    }
}

/// One attachment description in the form `vkCreateRenderPass2` takes.
/// Copies of `source` zero bytes over every texel of a block-compressed
/// image, a band of block rows at a time, every one reading from offset 0.
fn zeroing_copies(description: &ImageDescription, source: u64) -> Vec<vk::BufferImageCopy> {
    let (block_width, block_height) = block_extent(description.format);
    let block_bytes = u64::from(texel_size(description.format));
    let mut copies = Vec::new();
    for level in 0..description.levels.max(1) {
        let width = (description.width >> level).max(1);
        let height = (description.height >> level).max(1);
        let depth = (description.depth >> level).max(1);
        let row_bytes = u64::from(width.div_ceil(block_width)) * block_bytes;
        let band = (source / row_bytes).max(1) as u32 * block_height;
        for layer in 0..description.layers.max(1) {
            for z in 0..depth {
                for y in (0..height).step_by(band as usize) {
                    copies.push(vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level,
                            base_array_layer: layer,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D {
                            x: 0,
                            y: y as i32,
                            z: z as i32,
                        },
                        image_extent: vk::Extent3D {
                            width,
                            height: band.min(height - y),
                            depth: 1,
                        },
                    });
                }
            }
        }
    }
    copies
}

fn description2(description: &vk::AttachmentDescription) -> vk::AttachmentDescription2<'static> {
    vk::AttachmentDescription2::default()
        .flags(description.flags)
        .format(description.format)
        .samples(description.samples)
        .load_op(description.load_op)
        .store_op(description.store_op)
        .stencil_load_op(description.stencil_load_op)
        .stencil_store_op(description.stencil_store_op)
        .initial_layout(description.initial_layout)
        .final_layout(description.final_layout)
}

/// One attachment reference in the same form. `aspectMask` is read only for an
/// input attachment, which this runtime never declares, so it stays empty.
fn reference2(reference: &vk::AttachmentReference) -> vk::AttachmentReference2<'static> {
    vk::AttachmentReference2::default()
        .attachment(reference.attachment)
        .layout(reference.layout)
}

/// A storage or attachment view must not swizzle, so an image used that way
/// keeps the identity and a shader writing it sees the stored channel.
fn view_components(
    components: vk::ComponentMapping,
    usage: vk::ImageUsageFlags,
) -> vk::ComponentMapping {
    let identity = vk::ComponentMapping::default();
    let swizzled = [components.r, components.g, components.b, components.a]
        .iter()
        .any(|swizzle| *swizzle != vk::ComponentSwizzle::IDENTITY);
    if swizzled && usage.contains(vk::ImageUsageFlags::STORAGE) {
        super::trace_once("an alpha-only texture is also a storage image, so it is not swizzled");
        return identity;
    }
    components
}

/// The aspect of a texture's own view, which is what a shader reads: depth
/// alone of a depth/stencil image, because a sampled view may name only one.
fn single_aspect(aspect: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        aspect
    }
}

fn find_memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    required: vk::MemoryPropertyFlags,
    forbidden: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..memory.memory_type_count).find(|index| {
        let flags = memory.memory_types[*index as usize].property_flags;
        bits & (1 << index) != 0 && flags.contains(required) && !flags.intersects(forbidden)
    })
}

/// Choose the memory type for host-visible coherent buffers.
///
/// On unified-memory architectures (Apple Silicon, integrated GPUs), system
/// RAM is device-local, host-visible, coherent, and cached, so preferring
/// `DEVICE_LOCAL` avoids any bounce path. On discrete GPUs, preferring
/// `!DEVICE_LOCAL` keeps shared buffers out of small PCIe BAR apertures and
/// keeps CPU readbacks cached in system memory.
pub(super) fn select_shared_memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    unified_memory: bool,
) -> Option<u32> {
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let cached = host | vk::MemoryPropertyFlags::HOST_CACHED;
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let empty = vk::MemoryPropertyFlags::empty();
    if unified_memory {
        find_memory_type(memory, bits, local | cached, empty)
            .or_else(|| find_memory_type(memory, bits, cached, empty))
            .or_else(|| find_memory_type(memory, bits, local | host, empty))
            .or_else(|| find_memory_type(memory, bits, host, empty))
    } else {
        find_memory_type(memory, bits, cached, local)
            .or_else(|| find_memory_type(memory, bits, host, local))
            .or_else(|| find_memory_type(memory, bits, cached, empty))
            .or_else(|| find_memory_type(memory, bits, host, empty))
    }
}

/// Choose the memory type for `MTLStorageModePrivate` allocations.
///
/// Discrete GPUs prefer non-host-visible VRAM so private allocations stay out
/// of the small PCIe BAR aperture. Unified-memory GPUs have no non-host-visible
/// device-local type and fall through to cached, coherent device-local memory.
pub(super) fn select_private_memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
) -> Option<u32> {
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let empty = vk::MemoryPropertyFlags::empty();
    find_memory_type(memory, bits, local, vk::MemoryPropertyFlags::HOST_VISIBLE)
        .or_else(|| {
            find_memory_type(
                memory,
                bits,
                local | host | vk::MemoryPropertyFlags::HOST_CACHED,
                empty,
            )
        })
        .or_else(|| find_memory_type(memory, bits, local | host, empty))
        .or_else(|| find_memory_type(memory, bits, local, empty))
        .or_else(|| find_memory_type(memory, bits, empty, empty))
}

/// Choose Vulkan `VkImageUsageFlags` for an `ImageDescription`.
///
/// Render-target-only `MTLStorageModeMemoryless` attachments receive
/// `TRANSIENT_ATTACHMENT` without `TRANSFER`/`SAMPLED`/`STORAGE` usages so
/// TBDR drivers can keep them entirely in on-chip tile memory while obeying
/// VUID-VkImageCreateInfo-usage-00963.
pub(super) fn select_image_usage(
    format: vk::Format,
    description_usage: u64,
) -> vk::ImageUsageFlags {
    let attachment = match aspect_of(format) {
        aspect
            if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) =>
        {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        }
        _ => vk::ImageUsageFlags::COLOR_ATTACHMENT,
    };
    let transient = (description_usage & USAGE_TRANSIENT_ATTACHMENT != 0)
        && (description_usage & USAGE_RENDER_TARGET != 0)
        && (description_usage & (USAGE_SHADER_READ | USAGE_SHADER_WRITE) == 0);
    if transient {
        return attachment | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
    }
    let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    if description_usage & USAGE_SHADER_READ != 0 {
        usage |= vk::ImageUsageFlags::SAMPLED;
    }
    if description_usage & USAGE_SHADER_WRITE != 0 {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    if description_usage & USAGE_RENDER_TARGET != 0 || description_usage == 0 {
        usage |= attachment;
    }
    if description_usage == 0 {
        usage |= vk::ImageUsageFlags::SAMPLED;
    }
    usage
}

/// Choose the memory type for a `VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT`
/// image: prefer `LAZILY_ALLOCATED` memory when the device offers it, falling
/// back to the standard private device-local memory type otherwise.
pub(super) fn select_transient_image_memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
) -> Option<u32> {
    let lazy = vk::MemoryPropertyFlags::LAZILY_ALLOCATED;
    let empty = vk::MemoryPropertyFlags::empty();
    find_memory_type(
        memory,
        bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL | lazy,
        empty,
    )
    .or_else(|| find_memory_type(memory, bits, lazy, empty))
    .or_else(|| select_private_memory_type(memory, bits))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory_properties(types: &[vk::MemoryPropertyFlags]) -> vk::PhysicalDeviceMemoryProperties {
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: types.len() as u32,
            ..Default::default()
        };
        for (index, flags) in types.iter().copied().enumerate() {
            props.memory_types[index] = vk::MemoryType {
                property_flags: flags,
                heap_index: 0,
            };
        }
        props
    }

    #[test]
    fn memory_type_selection_handles_uma_and_discrete_layouts() {
        use vk::MemoryPropertyFlags as F;
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        let cached = host | F::HOST_CACHED;
        let local = F::DEVICE_LOCAL;

        // Apple Silicon / Borealis layout: single device-local system heap with
        // cached and uncached host-coherent types.
        let borealis = memory_properties(&[local | cached, local | host]);
        assert_eq!(
            select_shared_memory_type(&borealis, u32::MAX, true),
            Some(0)
        );
        assert_eq!(select_private_memory_type(&borealis, u32::MAX), Some(0));
        // Even if only the uncached UMA type is admissible, both succeed.
        assert_eq!(select_shared_memory_type(&borealis, 1 << 1, true), Some(1));
        assert_eq!(select_private_memory_type(&borealis, 1 << 1), Some(1));

        // Discrete GPU where a small host-visible BAR appears before cached
        // system RAM: discrete shared buffers must avoid DEVICE_LOCAL BAR,
        // while private buffers must pick pure non-host-visible VRAM.
        let discrete = memory_properties(&[
            F::empty(),
            local | host,   // 1: small PCIe BAR (uncached)
            local | cached, // 2: small PCIe BAR (cached)
            local,          // 3: pure VRAM
            cached,         // 4: cached system RAM
            host,           // 5: uncached system RAM
        ]);
        assert_eq!(
            select_shared_memory_type(&discrete, u32::MAX, false),
            Some(4)
        );
        assert_eq!(
            select_shared_memory_type(&discrete, !(1 << 4), false),
            Some(5)
        );
        assert_eq!(select_private_memory_type(&discrete, u32::MAX), Some(3));
        // On a UMA device with the same table, shared buffers prefer local cached.
        assert_eq!(
            select_shared_memory_type(&discrete, u32::MAX, true),
            Some(2)
        );
        // On an iGPU whose local type is uncached (WC BAR) alongside a cached
        // system-RAM type, prefer cached host memory so CPU reads stay fast.
        let igpu_uncached_bar = memory_properties(&[local | host, cached]);
        assert_eq!(
            select_shared_memory_type(&igpu_uncached_bar, u32::MAX, true),
            Some(1)
        );
        // Fallback when only DEVICE_LOCAL host-visible types are admissible
        // even with unified_memory = false (e.g. Lavapipe discrete test mode).
        assert_eq!(
            select_shared_memory_type(&borealis, u32::MAX, false),
            Some(0)
        );
    }

    #[test]
    fn transient_image_usage_and_memory_type_obey_vuid_and_prefer_lazily_allocated() {
        use vk::ImageUsageFlags as U;
        use vk::MemoryPropertyFlags as M;

        let color = select_image_usage(
            vk::Format::B8G8R8A8_UNORM,
            USAGE_RENDER_TARGET | USAGE_TRANSIENT_ATTACHMENT,
        );
        assert_eq!(color, U::COLOR_ATTACHMENT | U::TRANSIENT_ATTACHMENT);
        assert!(!color.intersects(U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED | U::STORAGE));

        let depth = select_image_usage(
            vk::Format::D32_SFLOAT_S8_UINT,
            USAGE_RENDER_TARGET | USAGE_TRANSIENT_ATTACHMENT,
        );
        assert_eq!(depth, U::DEPTH_STENCIL_ATTACHMENT | U::TRANSIENT_ATTACHMENT);

        // Combining SHADER_READ or SHADER_WRITE must drop TRANSIENT_ATTACHMENT
        // to stay compliant with VUID-VkImageCreateInfo-usage-00963.
        let sampled = select_image_usage(
            vk::Format::B8G8R8A8_UNORM,
            USAGE_RENDER_TARGET | USAGE_SHADER_READ | USAGE_TRANSIENT_ATTACHMENT,
        );
        assert!(!sampled.contains(U::TRANSIENT_ATTACHMENT));
        assert!(
            sampled.contains(U::COLOR_ATTACHMENT | U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST)
        );

        // Prefer DEVICE_LOCAL | LAZILY_ALLOCATED when available, otherwise fall
        // back cleanly to the Borealis/private memory type.
        let with_lazy = memory_properties(&[
            M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED,
            M::DEVICE_LOCAL | M::LAZILY_ALLOCATED,
        ]);
        assert_eq!(
            select_transient_image_memory_type(&with_lazy, u32::MAX),
            Some(1)
        );

        let borealis = memory_properties(&[
            M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED,
            M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT,
        ]);
        assert_eq!(
            select_transient_image_memory_type(&borealis, u32::MAX),
            Some(0)
        );
    }

    #[test]
    fn zeroing_copies_cover_every_texel_within_the_source() {
        const SOURCE: u64 = 64 << 10;
        let description = ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D_ARRAY,
            format: vk::Format::BC7_UNORM_BLOCK,
            width: 1030,
            height: 2050,
            depth: 1,
            levels: 12,
            layers: 2,
            samples: 1,
            usage: 0,
            cube: false,
            components: vk::ComponentMapping::default(),
        };
        let copies = zeroing_copies(&description, SOURCE);
        for level in 0..description.levels {
            let width = (description.width >> level).max(1);
            let height = (description.height >> level).max(1);
            for layer in 0..description.layers {
                let mut covered = 0;
                for copy in copies.iter().filter(|copy| {
                    copy.image_subresource.mip_level == level
                        && copy.image_subresource.base_array_layer == layer
                }) {
                    let extent = copy.image_extent;
                    assert_eq!(extent.width, width);
                    assert_eq!(copy.image_offset.y as u32, covered, "bands are contiguous");
                    let bytes = u64::from(extent.width.div_ceil(4))
                        * u64::from(extent.height.div_ceil(4))
                        * 16;
                    assert!(bytes <= SOURCE, "level {level} reads past the source");
                    covered += extent.height;
                }
                assert_eq!(covered, height, "level {level}, layer {layer}");
            }
        }
    }
}
