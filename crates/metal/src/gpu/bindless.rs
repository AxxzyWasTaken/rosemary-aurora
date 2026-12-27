//! Global bindless 2D texture descriptor table and static sampler set for
//! Metal 3 PhysicalStorageBuffer64 (PSB) compute pipelines.
//!
//! Layout of Set 0 (must match `crates/metal_translate/`):
//! - Binding 0: `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE` (`PARTIALLY_BOUND |
//!   UPDATE_AFTER_BIND`), up to `MAX_BINDLESS_TEXTURES` (16384) slots; slot 0
//!   is reserved as null.
//! - Binding 1: `VK_DESCRIPTOR_TYPE_SAMPLER`, 8 immutable static samplers
//!   matching Cycles' `metal_samplers[0..7]` ordering.

use std::collections::VecDeque;
use std::sync::Mutex;

use ash::{Device, vk};

/// Maximum bindless sampled-image slots in Set 0 Binding 0 (slot 0 is reserved
/// as null, valid slots are `1..capacity`).
pub const MAX_BINDLESS_TEXTURES: u32 = 16_384;

/// Static sampler specifications matching Cycles `metal_samplers[0..7]`:
/// 4 address modes (`repeat`, `clamp_to_edge`, `clamp_to_zero`,
/// `mirrored_repeat`) x 2 filters (`nearest`, `linear`).
pub(crate) const STATIC_SAMPLER_SPECS: [(vk::SamplerAddressMode, vk::Filter); 8] = [
    (vk::SamplerAddressMode::REPEAT, vk::Filter::NEAREST),
    (vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::Filter::NEAREST),
    (vk::SamplerAddressMode::CLAMP_TO_BORDER, vk::Filter::NEAREST),
    (vk::SamplerAddressMode::MIRRORED_REPEAT, vk::Filter::NEAREST),
    (vk::SamplerAddressMode::REPEAT, vk::Filter::LINEAR),
    (vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::Filter::LINEAR),
    (vk::SamplerAddressMode::CLAMP_TO_BORDER, vk::Filter::LINEAR),
    (vk::SamplerAddressMode::MIRRORED_REPEAT, vk::Filter::LINEAR),
];

struct SlotAllocator {
    /// Next never-used slot index (starts at 1; 0 is reserved as null).
    next_slot: u32,
    /// Retired slots whose GPU submissions have completed and are safe to reuse.
    free: VecDeque<u32>,
    /// Slots released by texture deallocation, waiting for the GPU submission
    /// `retire_after` (and any in-flight deferred batch) to finish before reuse.
    retired: VecDeque<(u32, u64)>,
}

/// Device-wide bindless descriptor table for Set 0 of PSB compute pipelines.
pub(crate) struct BindlessTable {
    pub layout: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
    _pool: vk::DescriptorPool,
    _samplers: [vk::Sampler; 8],
    capacity: u32,
    slots: Mutex<SlotAllocator>,
}

impl BindlessTable {
    pub(crate) fn new(device: &Device, max_sampled_images: u32) -> Result<Self, String> {
        let capacity = max_sampled_images.min(MAX_BINDLESS_TEXTURES);
        if capacity < 2 {
            return Err(format!(
                "device supports only {max_sampled_images} update-after-bind sampled images"
            ));
        }

        let mut samplers = [vk::Sampler::null(); 8];
        for (i, &(address, filter)) in STATIC_SAMPLER_SPECS.iter().enumerate() {
            // Metal's `metal::sampler(address, filter)` leaves `mip_filter` at
            // `mip_filter::none` (level 0 only, clamped to 0.0..0.25) and
            // `clamp_to_zero` uses transparent black border.
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(address)
                .address_mode_v(address)
                .address_mode_w(address)
                .anisotropy_enable(false)
                .max_anisotropy(1.0)
                .compare_enable(false)
                .min_lod(0.0)
                .max_lod(0.25)
                .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK)
                .unnormalized_coordinates(false);
            // SAFETY: well-formed create info on this live device.
            match unsafe { device.create_sampler(&info, None) } {
                Ok(sampler) => samplers[i] = sampler,
                Err(error) => {
                    for created in samplers.into_iter().take(i) {
                        // SAFETY: just created above, never bound.
                        unsafe { device.destroy_sampler(created, None) };
                    }
                    return Err(format!("bindless static vkCreateSampler failed: {error:?}"));
                }
            }
        }

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(capacity)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(samplers.len() as u32)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(&samplers),
        ];
        // Note: `VARIABLE_DESCRIPTOR_COUNT` is restricted by Vulkan VUID-03004
        // to the highest-numbered binding; here binding 0 has fixed `capacity`
        // (usable with SPIR-V `OpTypeRuntimeArray` via `RuntimeDescriptorArray`)
        // alongside binding 1's 8 static samplers.
        let binding_flags = [
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::empty(),
        ];
        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut flags_info);
        // SAFETY: all borrowed slices and `samplers` live across the call.
        let layout = match unsafe { device.create_descriptor_set_layout(&layout_info, None) } {
            Ok(layout) => layout,
            Err(error) => {
                for sampler in samplers {
                    unsafe { device.destroy_sampler(sampler, None) };
                }
                return Err(format!(
                    "bindless vkCreateDescriptorSetLayout failed: {error:?}"
                ));
            }
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(capacity),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(samplers.len() as u32),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: well-formed create info on this live device.
        let pool = match unsafe { device.create_descriptor_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(error) => {
                unsafe {
                    device.destroy_descriptor_set_layout(layout, None);
                    for sampler in samplers {
                        device.destroy_sampler(sampler, None);
                    }
                }
                return Err(format!(
                    "bindless vkCreateDescriptorPool failed: {error:?}"
                ));
            }
        };

        let layouts = [layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: `pool` and `layout` are live and have capacity for 1 set.
        let set = match unsafe { device.allocate_descriptor_sets(&alloc_info) } {
            Ok(mut sets) => sets.pop().expect("one bindless descriptor set"),
            Err(error) => {
                unsafe {
                    device.destroy_descriptor_pool(pool, None);
                    device.destroy_descriptor_set_layout(layout, None);
                    for sampler in samplers {
                        device.destroy_sampler(sampler, None);
                    }
                }
                return Err(format!(
                    "bindless vkAllocateDescriptorSets failed: {error:?}"
                ));
            }
        };

        Ok(Self {
            layout,
            set,
            _pool: pool,
            _samplers: samplers,
            capacity,
            slots: Mutex::new(SlotAllocator {
                next_slot: 1,
                free: VecDeque::new(),
                retired: VecDeque::new(),
            }),
        })
    }

    /// Allocate a non-zero slot in `1..capacity` and write `view` into binding 0.
    pub(crate) fn allocate(
        &self,
        device: &Device,
        view: vk::ImageView,
        completed_serial: u64,
        deferred_idle: bool,
    ) -> Option<u32> {
        if view == vk::ImageView::null() {
            return None;
        }
        let slot = {
            let mut state = self.slots.lock().expect("bindless slot allocator");
            Self::reclaim_locked(&mut state, completed_serial, deferred_idle);
            if let Some(slot) = state.free.pop_front() {
                slot
            } else if state.next_slot < self.capacity {
                let slot = state.next_slot;
                state.next_slot += 1;
                slot
            } else {
                return None;
            }
        };
        let image_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(0)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&image_info));
        // SAFETY: `self.set` was created with `UPDATE_AFTER_BIND` and
        // `PARTIALLY_BOUND`, `slot` is freshly allocated and not referenced by
        // any in-flight command buffer, and `view` is live.
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Some(slot)
    }

    /// Queue `slot` for recycling only once every GPU submission up to
    /// `retire_after` has completed.
    pub(crate) fn retire(&self, slot: u32, retire_after: u64) {
        if slot == 0 || slot >= self.capacity {
            return;
        }
        let mut state = self.slots.lock().expect("bindless slot allocator");
        state.retired.push_back((slot, retire_after));
    }

    /// Move retired slots whose GPU work has finished into the reusable free list.
    pub(crate) fn reclaim(&self, completed_serial: u64, deferred_idle: bool) {
        let mut state = self.slots.lock().expect("bindless slot allocator");
        Self::reclaim_locked(&mut state, completed_serial, deferred_idle);
    }

    fn reclaim_locked(state: &mut SlotAllocator, completed_serial: u64, deferred_idle: bool) {
        if !deferred_idle {
            return;
        }
        while let Some(&(slot, retire_after)) = state.retired.front() {
            if retire_after <= completed_serial {
                state.retired.pop_front();
                state.free.push_back(slot);
            } else {
                break;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> u32 {
        self.capacity
    }
}
