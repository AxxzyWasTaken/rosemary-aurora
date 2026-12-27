//! Placement heaps: one block of device memory the guest lays resources out
//! in itself, at offsets it chooses and may overlap.

use std::sync::Arc;

use super::*;

/// A placement heap's memory. Every resource placed in it holds a reference,
/// so the memory outlives the heap until the last of them is destroyed -
/// which can be after the guest released it, behind work still in flight.
pub struct Placement {
    gpu: &'static Gpu,
    pub(super) memory: vk::DeviceMemory,
    contents: *mut u8,
    size: u64,
    memory_type: u32,
}

// SAFETY: `contents` is either null or a permanent mapping of coherent
// host-visible device memory, matching `heap::Allocation`.
unsafe impl Send for Placement {}
unsafe impl Sync for Placement {}

impl Placement {
    /// Device memory of `size` bytes that buffers and images can both be
    /// bound into, as a Metal private placement heap holds either.
    pub fn new(gpu: &'static Gpu, size: u64) -> Result<Arc<Self>, String> {
        let bits = gpu.buffer_memory_bits()? & gpu.image_memory_bits()?;
        let memory_type = gpu
            .private_memory_type(bits)
            .ok_or("no device-local Vulkan memory type holds both buffers and images")?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type);
        if gpu.buffer_device_address {
            info = info.push_next(&mut flags);
        }
        // SAFETY: a well-formed allocation on this live device.
        let memory = unsafe { gpu.device.allocate_memory(&info, None) }
            .map_err(|error| format!("vkAllocateMemory failed with {error:?}"))?;
        Ok(Arc::new(Self {
            gpu,
            memory,
            contents: std::ptr::null_mut(),
            size,
            memory_type,
        }))
    }

    /// Host-visible coherent device memory of `size` bytes for an
    /// `MTLStorageModeShared` placement heap on a unified-memory device.
    pub fn new_shared(gpu: &'static Gpu, size: u64) -> Result<Arc<Self>, String> {
        if !gpu.unified_memory {
            return Err("shared placement heaps require unified memory".into());
        }
        let bits = gpu.buffer_memory_bits()? & gpu.image_memory_bits()?;
        let memory_type = gpu
            .shared_memory_type(bits)
            .ok_or("no host-visible coherent memory type holds both buffers and images")?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type);
        if gpu.buffer_device_address {
            info = info.push_next(&mut flags);
        }
        // SAFETY: a well-formed allocation on this live device.
        let memory = unsafe { gpu.device.allocate_memory(&info, None) }
            .map_err(|error| format!("vkAllocateMemory failed with {error:?}"))?;
        // SAFETY: host-visible memory nothing else has mapped.
        let contents = unsafe {
            gpu.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|error| {
            // SAFETY: nothing is bound to it yet.
            unsafe { gpu.device.free_memory(memory, None) };
            format!("vkMapMemory failed with {error:?}")
        })? as *mut u8;
        Ok(Arc::new(Self {
            gpu,
            memory,
            contents,
            size,
            memory_type,
        }))
    }

    pub(crate) fn is_shared(&self) -> bool {
        !self.contents.is_null()
    }

    /// Whether a resource with these requirements can be bound at `offset`.
    pub(super) fn admits(
        &self,
        requirements: &vk::MemoryRequirements,
        offset: u64,
    ) -> Result<(), String> {
        if requirements.memory_type_bits & (1 << self.memory_type) == 0 {
            return Err("the resource cannot live in the heap's Vulkan memory type".into());
        }
        if !offset.is_multiple_of(requirements.alignment.max(1)) {
            return Err(format!(
                "offset {offset} is not aligned to {}",
                requirements.alignment
            ));
        }
        if offset
            .checked_add(requirements.size)
            .is_none_or(|end| end > self.size)
        {
            return Err(format!(
                "{} bytes at offset {offset} do not fit a heap of {}",
                requirements.size, self.size
            ));
        }
        Ok(())
    }
}

impl Drop for Placement {
    fn drop(&mut self) {
        // SAFETY: the heap and every resource bound into it are gone, and
        // each waited for the device before letting its reference go.
        unsafe {
            if !self.contents.is_null() {
                self.gpu.device.unmap_memory(self.memory);
            }
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

impl Gpu {
    /// The memory types a Metal buffer can be bound to.
    fn buffer_memory_bits(&self) -> Result<u32, String> {
        Ok(self.buffer_requirements(1)?.memory_type_bits)
    }

    /// The memory types an ordinary colour texture can be bound to; other
    /// textures are checked as they are placed.
    fn image_memory_bits(&self) -> Result<u32, String> {
        let description = ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            width: 1,
            height: 1,
            depth: 1,
            levels: 1,
            layers: 1,
            samples: 1,
            usage: USAGE_SHADER_READ | USAGE_RENDER_TARGET,
            cube: false,
            components: vk::ComponentMapping::default(),
        };
        Ok(self.image_requirements(&description)?.memory_type_bits)
    }

    /// The memory a Metal buffer of `length` bytes needs.
    pub fn buffer_requirements(&self, length: u64) -> Result<vk::MemoryRequirements, String> {
        let buffer = self.new_buffer(length)?;
        // SAFETY: the buffer was just created by this device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        // SAFETY: never bound or used.
        unsafe { self.device.destroy_buffer(buffer, None) };
        Ok(requirements)
    }

    fn new_buffer(&self, length: u64) -> Result<vk::Buffer, String> {
        let info = vk::BufferCreateInfo::default()
            .size(length.max(4))
            .usage(self.buffer_usage())
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a well-formed create info on this live device.
        unsafe { self.device.create_buffer(&info, None) }
            .map_err(|error| format!("vkCreateBuffer failed with {error:?}"))
    }

    /// A buffer bound at `offset` into a placement heap's memory.
    ///
    /// Its bytes are whatever the heap held there, as Metal's are. Shared
    /// placement heaps on unified memory expose `-contents` at `offset`.
    pub fn create_placed_buffer(
        &self,
        length: u64,
        placement: Arc<Placement>,
        offset: u64,
    ) -> Result<GpuBuffer, String> {
        let buffer = self.new_buffer(length)?;
        let buffer = Guard::new(buffer, |buffer| {
            // SAFETY: a buffer of this device's which was never bound.
            unsafe { self.device.destroy_buffer(buffer, None) };
        });
        // SAFETY: the buffer was just created by this device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(*buffer) };
        placement.admits(&requirements, offset)?;
        // SAFETY: a fresh, unbound buffer, and a range `admits` checked.
        unsafe {
            self.device
                .bind_buffer_memory(*buffer, placement.memory, offset)
        }
        .map_err(|error| format!("vkBindBufferMemory failed with {error:?}"))?;
        let private = placement.contents.is_null();
        let contents = match private {
            true => std::ptr::null_mut(),
            // SAFETY: `admits` checked `offset + requirements.size <= placement.size`
            // and `requirements.size >= length`, so `offset..offset + length` lies
            // inside `placement.contents`'s mapping.
            false => unsafe { placement.contents.add(offset as usize) },
        };
        Ok(GpuBuffer {
            buffer: buffer.take(),
            contents,
            length,
            private,
            placement: Some(placement),
            ..GpuBuffer::none()
        })
    }
}
