//! `MTLComputePipelineDescriptor` and the descriptor-based creation path.

use objc::object::Id;
use objc::sel::Sel;

use crate::object::{self, methods};

pub(crate) struct ComputeDescriptor {
    function: Id,
    stage_input: Id,
    buffers: Id,
    linked_functions: Id,
    max_call_stack_depth: u64,
    max_total_threads_per_threadgroup: u64,
    thread_group_size_is_multiple_of_thread_execution_width: bool,
}

unsafe extern "C" fn init(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: a freshly allocated descriptor.
    unsafe {
        object::init(
            receiver,
            ComputeDescriptor {
                buffers: super::buffer_descriptor::new_array(),
                function: std::ptr::null_mut(),
                stage_input: std::ptr::null_mut(),
                linked_functions: std::ptr::null_mut(),
                max_call_stack_depth: 1,
                max_total_threads_per_threadgroup: 0,
                thread_group_size_is_multiple_of_thread_execution_width: false,
            },
        )
    };
    receiver
}

unsafe extern "C" fn dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: a descriptor `-init` established.
    let descriptor = unsafe { object::body::<ComputeDescriptor>(receiver) };
    objc::arc::release(std::mem::replace(
        &mut descriptor.buffers,
        std::ptr::null_mut(),
    ));
    objc::arc::release(std::mem::replace(
        &mut descriptor.function,
        std::ptr::null_mut(),
    ));
    objc::arc::release(std::mem::replace(
        &mut descriptor.stage_input,
        std::ptr::null_mut(),
    ));
    objc::arc::release(std::mem::replace(
        &mut descriptor.linked_functions,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn object_value(receiver: Id, sel: Sel) -> Id {
    // SAFETY: a descriptor of this crate's.
    let descriptor = unsafe { object::body_ref::<ComputeDescriptor>(receiver) };
    // SAFETY: a selector the runtime owns.
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"computeFunction" => descriptor.function,
        b"buffers" => descriptor.buffers,
        b"linkedFunctions" => descriptor.linked_functions,
        _ => descriptor.stage_input,
    }
}

unsafe extern "C" fn reset(receiver: Id, _sel: Sel) {
    // macOS 15 resets the buffer entries and hints without clearing function or stage input.
    let descriptor = unsafe { object::body::<ComputeDescriptor>(receiver) };
    descriptor.max_call_stack_depth = 1;
    descriptor.max_total_threads_per_threadgroup = 0;
    descriptor.thread_group_size_is_multiple_of_thread_execution_width = false;
    unsafe { super::buffer_descriptor::reset(descriptor.buffers) };
}

unsafe extern "C" fn copy_with_zone(
    receiver: Id,
    _sel: Sel,
    _zone: *mut std::ffi::c_void,
) -> Id {
    // SAFETY: a descriptor of this crate's.
    let src = unsafe { object::body_ref::<ComputeDescriptor>(receiver) };
    object::make(
        c"MTLComputePipelineDescriptor",
        ComputeDescriptor {
            buffers: super::buffer_descriptor::new_array(),
            function: objc::arc::retain(src.function),
            stage_input: objc::arc::retain(src.stage_input),
            linked_functions: objc::arc::retain(src.linked_functions),
            max_call_stack_depth: src.max_call_stack_depth,
            max_total_threads_per_threadgroup: src.max_total_threads_per_threadgroup,
            thread_group_size_is_multiple_of_thread_execution_width: src
                .thread_group_size_is_multiple_of_thread_execution_width,
        },
    )
}

unsafe extern "C" fn set_object_value(receiver: Id, sel: Sel, value: Id) {
    // SAFETY: a descriptor of this crate's.
    let descriptor = unsafe { object::body::<ComputeDescriptor>(receiver) };
    // SAFETY: a selector the runtime owns.
    let slot = match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setComputeFunction:" => &mut descriptor.function,
        b"setLinkedFunctions:" => &mut descriptor.linked_functions,
        _ => &mut descriptor.stage_input,
    };
    objc::arc::release(std::mem::replace(slot, objc::arc::retain(value)));
}

/// `-[MTLDevice newComputePipelineStateWithDescriptor:options:reflection:error:]`.
///
/// No reflection object is made. A stage input descriptor describes a
/// kernel's `[[stage_in]]`, which no translated kernel has, so it has nothing
/// to configure.
pub(crate) unsafe extern "C" fn new_with_descriptor(
    device: Id,
    sel: Sel,
    descriptor: Id,
    _options: u64,
    reflection: *mut Id,
    error: *mut Id,
) -> Id {
    if !reflection.is_null() {
        // SAFETY: the guest passed a writable pointer.
        unsafe { *reflection = std::ptr::null_mut() };
    }
    let function = descriptor_function(descriptor);
    // SAFETY: the same call with the descriptor's function.
    let state = unsafe { crate::device::new_compute_pipeline(device, sel, function, error) };
    if !state.is_null() && object::is_kind(descriptor, c"MTLComputePipelineDescriptor") {
        // SAFETY: both objects were just validated.
        let linked = unsafe { object::body_ref::<ComputeDescriptor>(descriptor) }.linked_functions;
        if !linked.is_null() {
            unsafe { object::body_ref::<super::ComputePipeline>(state) }
                .seed_linked_functions(linked);
        }
    }
    state
}

/// The function a compute pipeline descriptor names, or nil.
pub(crate) fn descriptor_function(descriptor: Id) -> Id {
    if object::is_kind(descriptor, c"MTLComputePipelineDescriptor") {
        // SAFETY: a descriptor of this crate's.
        unsafe { object::body::<ComputeDescriptor>(descriptor) }.function
    } else {
        std::ptr::null_mut()
    }
}

/// The `MTLLinkedFunctions` attached to a compute pipeline descriptor, or nil.
pub(crate) fn descriptor_linked_functions(descriptor: Id) -> Id {
    if object::is_kind(descriptor, c"MTLComputePipelineDescriptor") {
        // SAFETY: a descriptor of this crate's.
        unsafe { object::body_ref::<ComputeDescriptor>(descriptor) }.linked_functions
    } else {
        std::ptr::null_mut()
    }
}

/// `-newComputePipelineStateWithFunction:options:reflection:error:`.
pub(crate) unsafe extern "C" fn new_with_function_reflection(
    device: Id,
    sel: Sel,
    function: Id,
    _options: u64,
    reflection: *mut Id,
    error: *mut Id,
) -> Id {
    if !reflection.is_null() {
        // SAFETY: the guest passed a writable pointer.
        unsafe { *reflection = std::ptr::null_mut() };
    }
    // SAFETY: the same call without reflection.
    unsafe { crate::device::new_compute_pipeline(device, sel, function, error) }
}

unsafe extern "C" fn max_call_stack_depth(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<ComputeDescriptor>(receiver) }.max_call_stack_depth
}

unsafe extern "C" fn set_max_call_stack_depth(receiver: Id, _sel: Sel, value: u64) {
    unsafe { object::body::<ComputeDescriptor>(receiver) }.max_call_stack_depth = value;
}

unsafe extern "C" fn max_total_threads(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<ComputeDescriptor>(receiver) }.max_total_threads_per_threadgroup
}

unsafe extern "C" fn set_max_total_threads(receiver: Id, _sel: Sel, value: u64) {
    unsafe { object::body::<ComputeDescriptor>(receiver) }.max_total_threads_per_threadgroup =
        value;
}

unsafe extern "C" fn multiple_of_execution_width(receiver: Id, _sel: Sel) -> bool {
    unsafe { object::body_ref::<ComputeDescriptor>(receiver) }
        .thread_group_size_is_multiple_of_thread_execution_width
}

unsafe extern "C" fn set_multiple_of_execution_width(receiver: Id, _sel: Sel, value: u8) {
    unsafe { object::body::<ComputeDescriptor>(receiver) }
        .thread_group_size_is_multiple_of_thread_execution_width = value != 0;
}

pub(super) fn install() {
    let class = object::register::<ComputeDescriptor>(c"MTLComputePipelineDescriptor");
    methods!(class, {
        "init" => init, c"@16@0:8";
        "reset" => reset, c"v16@0:8";
        "dealloc" => dealloc, c"v16@0:8";
        "copyWithZone:" => copy_with_zone, c"@24@0:8^{_NSZone=}16";
        "computeFunction" => object_value, c"@16@0:8";
        "buffers" => object_value, c"@16@0:8";
        "setComputeFunction:" => set_object_value, c"v24@0:8@16";
        "stageInputDescriptor" => object_value, c"@16@0:8";
        "setStageInputDescriptor:" => set_object_value, c"v24@0:8@16";
        "maxTotalThreadsPerThreadgroup" => max_total_threads, c"Q16@0:8";
        "setMaxTotalThreadsPerThreadgroup:" => set_max_total_threads, c"v24@0:8Q16";
        "threadGroupSizeIsMultipleOfThreadExecutionWidth" => multiple_of_execution_width, c"B16@0:8";
        "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:" => set_multiple_of_execution_width, c"v20@0:8c16";
        "binaryArchives" => crate::nil, c"@16@0:8";
        "setBinaryArchives:" => crate::no_op, c"v24@0:8@16";
        "linkedFunctions" => object_value, c"@16@0:8";
        "setLinkedFunctions:" => set_object_value, c"v24@0:8@16";
        "supportAddingBinaryFunctions" => crate::device::no, c"B16@0:8";
        "setSupportAddingBinaryFunctions:" => crate::no_op, c"v20@0:8B16";
        "maxCallStackDepth" => max_call_stack_depth, c"Q16@0:8";
        "setMaxCallStackDepth:" => set_max_call_stack_depth, c"v24@0:8Q16";
        "label" => crate::nil, c"@16@0:8";
        "setLabel:" => crate::no_op, c"v24@0:8@16";
    });
}
