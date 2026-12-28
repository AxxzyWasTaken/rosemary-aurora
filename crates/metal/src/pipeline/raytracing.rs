//! Metal 3 Ray Tracing linked functions, function handles, and
//! `MTLIntersectionFunctionTable`.

use std::collections::HashMap;
use std::sync::Mutex;

use ash::vk;
use objc::object::Id;
use objc::sel::Sel;

use crate::constants::{MTL_RESOURCE_STORAGE_MODE_SHIFT, MTL_STORAGE_MODE_SHARED};
use crate::encoder::NsRange;
use crate::gpu::{self, Gpu, GpuBuffer};
use crate::object::{self, methods};
use crate::resource::Buffer;

use super::ComputePipeline;

/// Fixed 128-byte GPU layout backing every `RosemaryMTLIntersectionFunctionTable`.
///
/// The shader reads `buffers[slot]` as a 64-bit BDA (e.g., Cycles binds
/// `KernelParamsMetal` at slot 1) and `fn_ids[i]` as a pipeline-local 1-based
/// function ID (`0` = empty slot).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct RosemaryIft {
    pub buffers: [u64; 4],
    pub fn_ids: [u32; 16],
    pub _pad: [u32; 8],
}

const _: () = assert!(size_of::<RosemaryIft>() == 128);
const _: () = assert!(std::mem::offset_of!(RosemaryIft, buffers) == 0);
const _: () = assert!(std::mem::offset_of!(RosemaryIft, fn_ids) == 32);
const _: () = assert!(std::mem::offset_of!(RosemaryIft, _pad) == 96);

/// Deterministic 1-based pipeline-local function ID table for linked
/// intersection functions on a [`ComputePipeline`].
#[derive(Default)]
pub(crate) struct LinkedFunctionTable {
    ids: HashMap<String, u32>,
}

impl LinkedFunctionTable {
    pub(crate) fn assign(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.ids.get(name) {
            return id;
        }
        let id = metal_translate::intersection_fn_id(name);
        self.ids.insert(name.to_owned(), id);
        id
    }

    pub(crate) fn seed_from_linked(&mut self, linked_functions: Id) {
        for name in linked_function_names(linked_functions) {
            self.assign(&name);
        }
    }
}

fn replace_retained(slot: &mut Id, value: Id) {
    objc::arc::release(std::mem::replace(slot, objc::arc::retain(value)));
}

// ---------------------------------------------------------------------------
// MTLLinkedFunctions
// ---------------------------------------------------------------------------

pub(crate) struct LinkedFunctions {
    pub functions: Id,
    pub binary_functions: Id,
    pub groups: Id,
    pub private_functions: Id,
}

impl LinkedFunctions {
    fn empty() -> Self {
        Self {
            functions: std::ptr::null_mut(),
            binary_functions: std::ptr::null_mut(),
            groups: std::ptr::null_mut(),
            private_functions: std::ptr::null_mut(),
        }
    }
}

/// Collect function names from an `MTLLinkedFunctions` (`functions` +
/// `privateFunctions`) in declaration order.
pub(crate) fn linked_function_names(linked: Id) -> Vec<String> {
    if linked.is_null() || !object::is_kind(linked, c"MTLLinkedFunctions") {
        return Vec::new();
    }
    // SAFETY: checked `MTLLinkedFunctions`.
    let lf = unsafe { object::body_ref::<LinkedFunctions>(linked) };
    let mut names = Vec::new();
    for array in [lf.functions, lf.private_functions] {
        for func_id in crate::accel::nsarray_elements(array) {
            if !func_id.is_null() && object::is_kind(func_id, c"RosemaryMTLFunction") {
                // SAFETY: checked `RosemaryMTLFunction`.
                let func = unsafe { object::body_ref::<crate::Function>(func_id) };
                names.push(func.entry_name.clone());
            }
        }
    }
    names
}

unsafe extern "C" fn linked_functions_factory(_class: Id, _sel: Sel) -> Id {
    objc::arc::autorelease(object::make(
        c"MTLLinkedFunctions",
        LinkedFunctions::empty(),
    ))
}

unsafe extern "C" fn linked_functions_init(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: freshly allocated `MTLLinkedFunctions`.
    unsafe { object::init(receiver, LinkedFunctions::empty()) };
    receiver
}

unsafe extern "C" fn linked_functions_dealloc(receiver: Id, _sel: Sel) {
    let lf = unsafe { object::body::<LinkedFunctions>(receiver) };
    objc::arc::release(std::mem::replace(&mut lf.functions, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(
        &mut lf.binary_functions,
        std::ptr::null_mut(),
    ));
    objc::arc::release(std::mem::replace(&mut lf.groups, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(
        &mut lf.private_functions,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn linked_functions_copy(
    receiver: Id,
    _sel: Sel,
    _zone: *mut std::ffi::c_void,
) -> Id {
    let lf = unsafe { object::body_ref::<LinkedFunctions>(receiver) };
    object::make(
        c"MTLLinkedFunctions",
        LinkedFunctions {
            functions: objc::arc::retain(lf.functions),
            binary_functions: objc::arc::retain(lf.binary_functions),
            groups: objc::arc::retain(lf.groups),
            private_functions: objc::arc::retain(lf.private_functions),
        },
    )
}

unsafe extern "C" fn linked_functions_get(receiver: Id, sel: Sel) -> Id {
    let lf = unsafe { object::body_ref::<LinkedFunctions>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"functions" => lf.functions,
        b"binaryFunctions" => lf.binary_functions,
        b"groups" => lf.groups,
        _ => lf.private_functions,
    }
}

unsafe extern "C" fn linked_functions_set(receiver: Id, sel: Sel, value: Id) {
    let lf = unsafe { object::body::<LinkedFunctions>(receiver) };
    let slot = match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setFunctions:" => &mut lf.functions,
        b"setBinaryFunctions:" => &mut lf.binary_functions,
        b"setGroups:" => &mut lf.groups,
        _ => &mut lf.private_functions,
    };
    replace_retained(slot, value);
}

// ---------------------------------------------------------------------------
// MTLIntersectionFunctionTableDescriptor
// ---------------------------------------------------------------------------

pub(crate) struct IntersectionFunctionTableDescriptor {
    pub function_count: u64,
}

unsafe extern "C" fn ift_desc_factory(_class: Id, _sel: Sel) -> Id {
    objc::arc::autorelease(object::make(
        c"MTLIntersectionFunctionTableDescriptor",
        IntersectionFunctionTableDescriptor { function_count: 0 },
    ))
}

unsafe extern "C" fn ift_desc_init(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: freshly allocated descriptor.
    unsafe {
        object::init(
            receiver,
            IntersectionFunctionTableDescriptor { function_count: 0 },
        )
    };
    receiver
}

unsafe extern "C" fn ift_desc_copy(
    receiver: Id,
    _sel: Sel,
    _zone: *mut std::ffi::c_void,
) -> Id {
    let desc = unsafe { object::body_ref::<IntersectionFunctionTableDescriptor>(receiver) };
    object::make(
        c"MTLIntersectionFunctionTableDescriptor",
        IntersectionFunctionTableDescriptor {
            function_count: desc.function_count,
        },
    )
}

unsafe extern "C" fn ift_desc_function_count(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<IntersectionFunctionTableDescriptor>(receiver) }.function_count
}

unsafe extern "C" fn ift_desc_set_function_count(receiver: Id, _sel: Sel, value: u64) {
    unsafe { object::body::<IntersectionFunctionTableDescriptor>(receiver) }.function_count = value;
}

// ---------------------------------------------------------------------------
// RosemaryMTLFunctionHandle
// ---------------------------------------------------------------------------

pub(crate) struct FunctionHandle {
    pub device: Id,
    pub function_type: u64,
    pub name: String,
    pub function_id: u32,
}

unsafe extern "C" fn handle_function_type(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<FunctionHandle>(receiver) }.function_type
}

unsafe extern "C" fn handle_name(receiver: Id, _sel: Sel) -> Id {
    let handle = unsafe { object::body_ref::<FunctionHandle>(receiver) };
    objc::arc::autorelease(foundation::string::from_str(&handle.name))
}

unsafe extern "C" fn handle_device(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<FunctionHandle>(receiver) }.device
}

unsafe extern "C" fn handle_dealloc(receiver: Id, _sel: Sel) {
    let handle = unsafe { object::body::<FunctionHandle>(receiver) };
    // SAFETY: body established by `object::make`, dropped once.
    unsafe { std::ptr::drop_in_place(handle as *mut FunctionHandle) };
    objc::arc::finalize(receiver);
}

// ---------------------------------------------------------------------------
// RosemaryMTLIntersectionFunctionTable
// ---------------------------------------------------------------------------

struct IftState {
    data: RosemaryIft,
    retained_buffers: [Id; 4],
    label: Id,
}

pub(crate) struct IntersectionFunctionTable {
    pub gpu: &'static Gpu,
    pub device: Id,
    pub storage: GpuBuffer,
    pub gpu_address: u64,
    state: Mutex<IftState>,
}

impl IntersectionFunctionTable {
    fn sync_locked(&self, data: &RosemaryIft) {
        if self.storage.contents.is_null() {
            return;
        }
        // SAFETY: `self.storage` is a 128-byte permanently mapped host-coherent
        // buffer, and `RosemaryIft` is `#[repr(C)]` with size 128.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (data as *const RosemaryIft).cast::<u8>(),
                self.storage.contents,
                size_of::<RosemaryIft>(),
            );
        }
    }

    pub(crate) fn set_function(&self, handle: Id, index: usize) {
        if index >= 16 {
            return;
        }
        let fn_id = if !handle.is_null() && object::is_kind(handle, c"RosemaryMTLFunctionHandle") {
            // SAFETY: checked `RosemaryMTLFunctionHandle`.
            unsafe { object::body_ref::<FunctionHandle>(handle) }.function_id
        } else {
            0
        };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.data.fn_ids[index] = fn_id;
        self.sync_locked(&state.data);
    }

    pub(crate) fn set_buffer(&self, buffer: Id, offset: u64, index: usize) {
        if index >= 4 {
            return;
        }
        let addr = if !buffer.is_null() && object::is_kind(buffer, c"RosemaryMTLBuffer") {
            // SAFETY: checked `RosemaryMTLBuffer`.
            unsafe { object::body_ref::<Buffer>(buffer) }
                .gpu_address()
                .wrapping_add(offset)
        } else {
            0
        };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        replace_retained(&mut state.retained_buffers[index], buffer);
        state.data.buffers[index] = addr;
        self.sync_locked(&state.data);
    }

    #[cfg(test)]
    pub(crate) fn read_gpu_ift(&self) -> RosemaryIft {
        let mut out = RosemaryIft::default();
        if !self.storage.contents.is_null() {
            // SAFETY: `self.storage` is a 128-byte permanently mapped buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.storage.contents,
                    (&mut out as *mut RosemaryIft).cast::<u8>(),
                    size_of::<RosemaryIft>(),
                );
            }
        }
        out
    }
}

unsafe extern "C" fn ift_set_function(receiver: Id, _sel: Sel, handle: Id, index: u64) {
    unsafe { object::body_ref::<IntersectionFunctionTable>(receiver) }
        .set_function(handle, index as usize);
}

unsafe extern "C" fn ift_set_functions_range(
    receiver: Id,
    _sel: Sel,
    handles: *const Id,
    range: NsRange,
) {
    if handles.is_null() {
        return;
    }
    let table = unsafe { object::body_ref::<IntersectionFunctionTable>(receiver) };
    for i in 0..range.length {
        // SAFETY: guest passed `range.length` function handle pointers.
        let handle = unsafe { *handles.add(i as usize) };
        table.set_function(handle, range.location.saturating_add(i) as usize);
    }
}

unsafe extern "C" fn ift_set_buffer(
    receiver: Id,
    _sel: Sel,
    buffer: Id,
    offset: u64,
    index: u64,
) {
    unsafe { object::body_ref::<IntersectionFunctionTable>(receiver) }
        .set_buffer(buffer, offset, index as usize);
}

unsafe extern "C" fn ift_set_buffers_range(
    receiver: Id,
    _sel: Sel,
    buffers: *const Id,
    offsets: *const u64,
    range: NsRange,
) {
    if buffers.is_null() {
        return;
    }
    let table = unsafe { object::body_ref::<IntersectionFunctionTable>(receiver) };
    for i in 0..range.length {
        // SAFETY: guest passed `range.length` buffers and optional offsets.
        let buf = unsafe { *buffers.add(i as usize) };
        let off = if offsets.is_null() {
            0
        } else {
            unsafe { *offsets.add(i as usize) }
        };
        table.set_buffer(buf, off, range.location.saturating_add(i) as usize);
    }
}

unsafe extern "C" fn ift_gpu_resource_id(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<IntersectionFunctionTable>(receiver) }.gpu_address
}

unsafe extern "C" fn ift_allocated_size(_receiver: Id, _sel: Sel) -> u64 {
    size_of::<RosemaryIft>() as u64
}

unsafe extern "C" fn ift_device(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<IntersectionFunctionTable>(receiver) }.device
}

unsafe extern "C" fn ift_storage_mode(_receiver: Id, _sel: Sel) -> u64 {
    MTL_STORAGE_MODE_SHARED
}

unsafe extern "C" fn ift_resource_options(_receiver: Id, _sel: Sel) -> u64 {
    MTL_STORAGE_MODE_SHARED << MTL_RESOURCE_STORAGE_MODE_SHIFT
}

unsafe extern "C" fn ift_label_get(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<IntersectionFunctionTable>(receiver) }
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .label
}

unsafe extern "C" fn ift_set_label(receiver: Id, _sel: Sel, value: Id) {
    let mut state = unsafe { object::body_ref::<IntersectionFunctionTable>(receiver) }
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    replace_retained(&mut state.label, value);
}

unsafe extern "C" fn ift_dealloc(receiver: Id, _sel: Sel) {
    let table = unsafe { object::body::<IntersectionFunctionTable>(receiver) };
    let (buffers, label) = {
        let mut state = table.state.lock().unwrap_or_else(|e| e.into_inner());
        let buffers = std::mem::replace(&mut state.retained_buffers, [std::ptr::null_mut(); 4]);
        let label = std::mem::replace(&mut state.label, std::ptr::null_mut());
        (buffers, label)
    };
    for buf in buffers {
        objc::arc::release(buf);
    }
    objc::arc::release(label);
    let storage = std::mem::replace(&mut table.storage, GpuBuffer::none());
    let length = storage.length as i64;
    if !crate::resource::leaking() && storage.buffer != vk::Buffer::null() {
        table.gpu.destroy_buffer(storage);
    }
    crate::account(-length);
    // SAFETY: body established by `object::make`, dropped once.
    unsafe { std::ptr::drop_in_place(table as *mut IntersectionFunctionTable) };
    objc::arc::finalize(receiver);
}

// ---------------------------------------------------------------------------
// MTLComputePipelineState Ray Tracing Methods
// ---------------------------------------------------------------------------

/// `-[MTLComputePipelineState newIntersectionFunctionTableWithDescriptor:]`.
pub(super) unsafe extern "C" fn new_intersection_function_table(
    receiver: Id,
    _sel: Sel,
    descriptor: Id,
) -> Id {
    // SAFETY: a `RosemaryMTLComputePipelineState`.
    let pipeline = unsafe { object::body_ref::<ComputePipeline>(receiver) };
    if !descriptor.is_null()
        && object::is_kind(descriptor, c"MTLIntersectionFunctionTableDescriptor")
    {
        // SAFETY: checked class above.
        let count = unsafe { object::body_ref::<IntersectionFunctionTableDescriptor>(descriptor) }
            .function_count;
        if count > 16 {
            gpu::trace(format!(
                "newIntersectionFunctionTableWithDescriptor: functionCount={count} exceeds 16-entry RosemaryIft"
            ));
        }
    }
    let storage = match pipeline.gpu.create_buffer(size_of::<RosemaryIft>() as u64) {
        Ok(buf) => buf,
        Err(reason) => {
            gpu::trace(format!(
                "newIntersectionFunctionTableWithDescriptor: failed: {reason}"
            ));
            return std::ptr::null_mut();
        }
    };
    if !storage.contents.is_null() {
        // SAFETY: `storage` is at least `size_of::<RosemaryIft>()` host-visible bytes.
        unsafe {
            std::ptr::write_bytes(storage.contents, 0, size_of::<RosemaryIft>());
        }
    }
    let gpu_address = pipeline.gpu.buffer_device_address(storage.buffer);
    crate::account(storage.length as i64);
    object::make(
        c"RosemaryMTLIntersectionFunctionTable",
        IntersectionFunctionTable {
            gpu: pipeline.gpu,
            device: pipeline.device,
            storage,
            gpu_address,
            state: Mutex::new(IftState {
                data: RosemaryIft::default(),
                retained_buffers: [std::ptr::null_mut(); 4],
                label: std::ptr::null_mut(),
            }),
        },
    )
}

/// `-[MTLComputePipelineState functionHandleWithFunction:]`.
pub(super) unsafe extern "C" fn function_handle_with_function(
    receiver: Id,
    _sel: Sel,
    function: Id,
) -> Id {
    if function.is_null() || !object::is_kind(function, c"RosemaryMTLFunction") {
        return std::ptr::null_mut();
    }
    // SAFETY: checked classes above.
    let pipeline = unsafe { object::body_ref::<ComputePipeline>(receiver) };
    let func = unsafe { object::body_ref::<crate::Function>(function) };
    let function_id = pipeline.function_id(&func.entry_name);
    let function_type = if func.is_intersection {
        6
    } else {
        match func.stage {
            metal_translate::ir::Stage::Vertex => 1,
            metal_translate::ir::Stage::Fragment => 2,
            _ => 3,
        }
    };
    objc::arc::autorelease(object::make(
        c"RosemaryMTLFunctionHandle",
        FunctionHandle {
            device: pipeline.device,
            function_type,
            name: func.name.clone(),
            function_id,
        },
    ))
}

pub(super) fn install() {
    let linked = object::register::<LinkedFunctions>(c"MTLLinkedFunctions");
    methods!(linked.metaclass(), {
        "linkedFunctions" => linked_functions_factory, c"@16@0:8";
    });
    methods!(linked, {
        "init" => linked_functions_init, c"@16@0:8";
        "dealloc" => linked_functions_dealloc, c"v16@0:8";
        "copyWithZone:" => linked_functions_copy, c"@24@0:8^{_NSZone=}16";
        "functions" => linked_functions_get, c"@16@0:8";
        "setFunctions:" => linked_functions_set, c"v24@0:8@16";
        "binaryFunctions" => linked_functions_get, c"@16@0:8";
        "setBinaryFunctions:" => linked_functions_set, c"v24@0:8@16";
        "groups" => linked_functions_get, c"@16@0:8";
        "setGroups:" => linked_functions_set, c"v24@0:8@16";
        "privateFunctions" => linked_functions_get, c"@16@0:8";
        "setPrivateFunctions:" => linked_functions_set, c"v24@0:8@16";
    });

    let ift_desc = object::register::<IntersectionFunctionTableDescriptor>(
        c"MTLIntersectionFunctionTableDescriptor",
    );
    methods!(ift_desc.metaclass(), {
        "intersectionFunctionTableDescriptor" => ift_desc_factory, c"@16@0:8";
    });
    methods!(ift_desc, {
        "init" => ift_desc_init, c"@16@0:8";
        "copyWithZone:" => ift_desc_copy, c"@24@0:8^{_NSZone=}16";
        "functionCount" => ift_desc_function_count, c"Q16@0:8";
        "setFunctionCount:" => ift_desc_set_function_count, c"v24@0:8Q16";
    });

    let handle = object::register::<FunctionHandle>(c"RosemaryMTLFunctionHandle");
    methods!(handle, {
        "functionType" => handle_function_type, c"Q16@0:8";
        "name" => handle_name, c"@16@0:8";
        "device" => handle_device, c"@16@0:8";
        "dealloc" => handle_dealloc, c"v16@0:8";
    });

    let ift =
        object::register::<IntersectionFunctionTable>(c"RosemaryMTLIntersectionFunctionTable");
    methods!(ift, {
        "setFunction:atIndex:" => ift_set_function, c"v32@0:8@16Q24";
        "setFunctions:withRange:" => ift_set_functions_range, c"v40@0:8r^@16{_NSRange=QQ}24";
        "setBuffer:offset:atIndex:" => ift_set_buffer, c"v40@0:8@16Q24Q32";
        "setBuffers:offsets:withRange:" => ift_set_buffers_range,
            c"v48@0:8r^@16r^Q24{_NSRange=QQ}32";
        "gpuResourceID" => ift_gpu_resource_id, c"Q16@0:8";
        "allocatedSize" => ift_allocated_size, c"Q16@0:8";
        "device" => ift_device, c"@16@0:8";
        "storageMode" => ift_storage_mode, c"Q16@0:8";
        "resourceOptions" => ift_resource_options, c"Q16@0:8";
        "label" => ift_label_get, c"@16@0:8";
        "setLabel:" => ift_set_label, c"v24@0:8@16";
        "dealloc" => ift_dealloc, c"v16@0:8";
    });
    crate::resource::install_common_resource_methods(ift);
}
