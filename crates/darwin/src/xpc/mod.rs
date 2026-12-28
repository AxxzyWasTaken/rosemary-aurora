//! libxpc, which Apple has never released, over this crate's Mach ports.
//!
//! The objects are in [`object`] and [`collection`], the wire format in
//! [`codec`] and connections in [`connection`].

pub mod codec;
pub mod collection;
pub mod connection;
pub mod object;

use std::ffi::{CStr, c_char};

use collection::*;
use connection::*;
use object::*;

/// A `const char *const` data symbol, which a guest reads through its slot.
#[repr(transparent)]
struct Key(*const c_char);

// SAFETY: a pointer to a `'static` C string literal, never written.
unsafe impl Sync for Key {}

impl Key {
    const fn of(text: &'static CStr) -> Key {
        Key(text.as_ptr())
    }

    fn address(&'static self) -> u64 {
        self as *const Key as u64
    }
}

static ERROR_KEY_DESCRIPTION: Key = Key::of(connection::KEY_DESCRIPTION);
/// `XPC_EVENT_KEY_NAME`, which launchd's event streams set.
static EVENT_KEY_NAME: Key = Key::of(c"XPCEventName");

exports::exports! {
    functions in crate::library::XPC {
        "xpc_retain" => xpc_retain,
        "xpc_release" => xpc_release,
        "xpc_get_type" => xpc_get_type,
        "xpc_type_get_name" => xpc_type_get_name,
        "xpc_copy" => xpc_copy,
        "xpc_equal" => xpc_equal,
        "xpc_hash" => xpc_hash,
        "xpc_copy_description" => xpc_copy_description,

        "xpc_null_create" => xpc_null_create,
        "xpc_bool_create" => xpc_bool_create,
        "xpc_bool_get_value" => xpc_bool_get_value,
        "xpc_int64_create" => xpc_int64_create,
        "xpc_int64_get_value" => xpc_int64_get_value,
        "xpc_uint64_create" => xpc_uint64_create,
        "xpc_uint64_get_value" => xpc_uint64_get_value,
        "xpc_double_create" => xpc_double_create,
        "xpc_double_get_value" => xpc_double_get_value,
        "xpc_date_create" => xpc_date_create,
        "xpc_date_create_from_current" => xpc_date_create_from_current,
        "xpc_date_get_value" => xpc_date_get_value,
        "xpc_data_create" => xpc_data_create,
        "xpc_data_get_bytes_ptr" => xpc_data_get_bytes_ptr,
        "xpc_data_get_length" => xpc_data_get_length,
        "xpc_data_get_bytes" => xpc_data_get_bytes,
        "xpc_string_create" => xpc_string_create,
        "xpc_string_get_string_ptr" => xpc_string_get_string_ptr,
        "xpc_string_get_length" => xpc_string_get_length,
        "xpc_uuid_create" => xpc_uuid_create,
        "xpc_uuid_get_bytes" => xpc_uuid_get_bytes,
        "xpc_fd_create" => xpc_fd_create,
        "xpc_fd_dup" => xpc_fd_dup,
        "xpc_shmem_create" => xpc_shmem_create,
        "xpc_shmem_map" => xpc_shmem_map,
        "xpc_data_create_with_dispatch_data" => xpc_data_create_with_dispatch_data,

        "xpc_dictionary_create" => xpc_dictionary_create,
        "xpc_dictionary_create_empty" => xpc_dictionary_create_empty,
        "xpc_dictionary_create_reply" => xpc_dictionary_create_reply,
        "xpc_dictionary_get_remote_connection" => xpc_dictionary_get_remote_connection,
        "xpc_dictionary_set_value" => xpc_dictionary_set_value,
        "xpc_dictionary_get_value" => xpc_dictionary_get_value,
        "xpc_dictionary_get_count" => xpc_dictionary_get_count,
        "xpc_dictionary_apply" => xpc_dictionary_apply,
        "xpc_dictionary_set_bool" => xpc_dictionary_set_bool,
        "xpc_dictionary_get_bool" => xpc_dictionary_get_bool,
        "xpc_dictionary_set_int64" => xpc_dictionary_set_int64,
        "xpc_dictionary_get_int64" => xpc_dictionary_get_int64,
        "xpc_dictionary_set_uint64" => xpc_dictionary_set_uint64,
        "xpc_dictionary_get_uint64" => xpc_dictionary_get_uint64,
        "xpc_dictionary_set_double" => xpc_dictionary_set_double,
        "xpc_dictionary_get_double" => xpc_dictionary_get_double,
        "xpc_dictionary_set_date" => xpc_dictionary_set_date,
        "xpc_dictionary_get_date" => xpc_dictionary_get_date,
        "xpc_dictionary_set_string" => xpc_dictionary_set_string,
        "xpc_dictionary_get_string" => xpc_dictionary_get_string,
        "xpc_dictionary_set_data" => xpc_dictionary_set_data,
        "xpc_dictionary_get_data" => xpc_dictionary_get_data,
        "xpc_dictionary_set_uuid" => xpc_dictionary_set_uuid,
        "xpc_dictionary_get_uuid" => xpc_dictionary_get_uuid,
        "xpc_dictionary_get_dictionary" => xpc_dictionary_get_dictionary,
        "xpc_dictionary_get_array" => xpc_dictionary_get_array,
        "xpc_dictionary_set_fd" => xpc_dictionary_set_fd,
        "xpc_dictionary_dup_fd" => xpc_dictionary_dup_fd,
        "xpc_dictionary_get_audit_token" => xpc_dictionary_get_audit_token,
        "xpc_dictionary_create_connection" => xpc_dictionary_create_connection,
        "xpc_dictionary_set_connection" => xpc_dictionary_set_connection,
        "xpc_dictionary_set_mach_send" => xpc_dictionary_set_mach_send,
        "xpc_dictionary_copy_mach_send" => xpc_dictionary_copy_mach_send,

        "xpc_array_create" => xpc_array_create,
        "xpc_array_create_empty" => xpc_array_create_empty,
        "xpc_array_append_value" => xpc_array_append_value,
        "xpc_array_set_value" => xpc_array_set_value,
        "xpc_array_get_value" => xpc_array_get_value,
        "xpc_array_get_count" => xpc_array_get_count,
        "xpc_array_apply" => xpc_array_apply,
        "xpc_array_set_bool" => xpc_array_set_bool,
        "xpc_array_get_bool" => xpc_array_get_bool,
        "xpc_array_set_int64" => xpc_array_set_int64,
        "xpc_array_get_int64" => xpc_array_get_int64,
        "xpc_array_set_uint64" => xpc_array_set_uint64,
        "xpc_array_get_uint64" => xpc_array_get_uint64,
        "xpc_array_set_double" => xpc_array_set_double,
        "xpc_array_get_double" => xpc_array_get_double,
        "xpc_array_set_date" => xpc_array_set_date,
        "xpc_array_get_date" => xpc_array_get_date,
        "xpc_array_set_string" => xpc_array_set_string,
        "xpc_array_get_string" => xpc_array_get_string,
        "xpc_array_set_data" => xpc_array_set_data,
        "xpc_array_get_data" => xpc_array_get_data,
        "xpc_array_get_dictionary" => xpc_array_get_dictionary,
        "xpc_array_get_array" => xpc_array_get_array,
        "xpc_array_set_uuid" => xpc_array_set_uuid,
        "xpc_array_get_uuid" => xpc_array_get_uuid,

        "xpc_connection_create" => xpc_connection_create,
        "xpc_connection_create_mach_service" => xpc_connection_create_mach_service,
        "xpc_connection_create_from_endpoint" => xpc_connection_create_from_endpoint,
        "xpc_endpoint_create" => xpc_endpoint_create,
        "xpc_connection_set_event_handler" => xpc_connection_set_event_handler,
        "xpc_connection_set_target_queue" => xpc_connection_set_target_queue,
        "xpc_connection_resume" => xpc_connection_resume,
        "xpc_connection_activate" => xpc_connection_activate,
        "xpc_connection_suspend" => xpc_connection_suspend,
        "xpc_connection_cancel" => xpc_connection_cancel,
        "xpc_connection_send_message" => xpc_connection_send_message,
        "xpc_connection_send_message_with_reply" => xpc_connection_send_message_with_reply,
        "xpc_connection_send_message_with_reply_sync" => xpc_connection_send_message_with_reply_sync,
        "xpc_connection_send_barrier" => xpc_connection_send_barrier,
        "xpc_connection_get_name" => xpc_connection_get_name,
        "xpc_connection_get_pid" => xpc_connection_get_pid,
        "xpc_connection_get_euid" => xpc_connection_get_euid,
        "xpc_connection_get_egid" => xpc_connection_get_egid,
        "xpc_connection_get_asid" => xpc_connection_get_asid,
        "xpc_connection_set_context" => xpc_connection_set_context,
        "xpc_connection_get_context" => xpc_connection_get_context,
        "xpc_connection_set_finalizer_f" => xpc_connection_set_finalizer_f,
        "xpc_connection_copy_entitlement_value" => xpc_connection_copy_entitlement_value,
        "xpc_connection_get_audit_token" => xpc_connection_get_audit_token,
        "xpc_connection_set_legacy" => xpc_connection_set_legacy,
        "xpc_connection_set_privileged" => xpc_connection_set_privileged,
        "xpc_connection_get_bs_type" => xpc_connection_get_bs_type,

        "xpc_transaction_begin" => xpc_transaction_begin,
        "xpc_transaction_end" => xpc_transaction_end,
        "os_transaction_create" => os_transaction_create,
        "os_transaction_copy_description" => os_transaction_copy_description,
        "xpc_copy_entitlements_for_self" => xpc_copy_entitlements_for_self,
        "xpc_copy_entitlements_for_pid" => xpc_copy_entitlements_for_pid,
        "xpc_copy_entitlement_for_self" => xpc_copy_entitlement_for_self,
        "_xpc_runtime_is_app_sandboxed" => _xpc_runtime_is_app_sandboxed,
        "xpc_copy_bootstrap" => xpc_copy_bootstrap,
        "xpc_copy_event" => xpc_copy_event,
        "xpc_set_event" => xpc_set_event,
        "xpc_set_event_stream_handler" => xpc_set_event_stream_handler,
        "xpc_create_from_plist" => xpc_create_from_plist,
        "xpc_pipe_create" => xpc_pipe_create,
        "xpc_pipe_create_from_port" => xpc_pipe_create_from_port,
        "xpc_pipe_routine" => xpc_pipe_routine,
        "xpc_pipe_routine_with_flags" => xpc_pipe_routine_with_flags,
        "xpc_pipe_invalidate" => xpc_pipe_invalidate,
    }
    // `XPC_TYPE_*`, `XPC_BOOL_*` and `XPC_ERROR_*` are the addresses of these
    // symbols, compared by the guest without a call.
    data {
        "__xpc_type_connection" => Type::Connection.token(),
        "__xpc_type_endpoint" => Type::Endpoint.token(),
        "__xpc_type_null" => Type::Null.token(),
        "__xpc_type_bool" => Type::Bool.token(),
        "__xpc_type_int64" => Type::Int64.token(),
        "__xpc_type_uint64" => Type::Uint64.token(),
        "__xpc_type_double" => Type::Double.token(),
        "__xpc_type_date" => Type::Date.token(),
        "__xpc_type_data" => Type::Data.token(),
        "__xpc_type_string" => Type::String.token(),
        "__xpc_type_uuid" => Type::Uuid.token(),
        "__xpc_type_fd" => Type::Fd.token(),
        "__xpc_type_shmem" => Type::Shmem.token(),
        "__xpc_type_array" => Type::Array.token(),
        "__xpc_type_dictionary" => Type::Dictionary.token(),
        "__xpc_type_error" => Type::Error.token(),
        "__xpc_bool_true" => bool_object(true),
        "__xpc_bool_false" => bool_object(false),
        "__xpc_error_connection_interrupted" => error_interrupted(),
        "__xpc_error_connection_invalid" => error_invalid(),
        "__xpc_error_termination_imminent" => error_termination_imminent(),
        "__xpc_error_key_description" => ERROR_KEY_DESCRIPTION.address(),
        "__xpc_event_key_name" => EVENT_KEY_NAME.address(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xpc_fd_shmem_transactions_and_audit_tokens_work() {
        // SAFETY: self-contained local handles and valid C strings.
        unsafe {
            // File descriptor duplication & dictionary storage
            let mut fds = [-1i32; 2];
            assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
            let dict = xpc_dictionary_create_empty();
            xpc_dictionary_set_fd(dict, c"read_end".as_ptr(), fds[0]);
            let duped = xpc_dictionary_dup_fd(dict, c"read_end".as_ptr());
            assert!(duped >= 0 && duped != fds[0]);
            assert_eq!(xpc_dictionary_dup_fd(dict, c"missing".as_ptr()), -1);
            libc::close(duped);
            libc::close(fds[0]);
            libc::close(fds[1]);

            // Audit token populated with current process PID
            let mut token = [0u32; 8];
            xpc_dictionary_get_audit_token(dict, token.as_mut_ptr());
            assert_eq!(token[5], libc::getpid() as u32);
            xpc_release(dict);

            // Shared memory create + map
            let payload = [0x11u8, 0x22, 0x33, 0x44];
            let shmem = xpc_shmem_create(payload.as_ptr().cast(), payload.len());
            assert_eq!(xpc_get_type(shmem), Type::Shmem.token());
            let mut mapped = std::ptr::null_mut();
            let size = xpc_shmem_map(shmem, &mut mapped);
            assert_eq!(size, payload.len());
            assert!(!mapped.is_null());
            assert_eq!(std::slice::from_raw_parts(mapped.cast::<u8>(), size), payload);
            libc::munmap(mapped, size);
            xpc_release(shmem);

            // Transactions & entitlements & sandbox & pipe fallback
            xpc_transaction_begin();
            xpc_transaction_end();
            let tx = os_transaction_create(c"com.example.work".as_ptr());
            assert_ne!(tx, 0);
            let desc = os_transaction_copy_description(tx);
            assert!(!desc.is_null());
            assert_eq!(CStr::from_ptr(desc), c"com.example.work");
            crate::heap::free(desc.cast());
            xpc_release(tx);

            let ent = xpc_copy_entitlements_for_self();
            assert_eq!(xpc_get_type(ent), Type::Dictionary.token());
            assert_eq!(xpc_dictionary_get_count(ent), 0);
            xpc_release(ent);
            assert!(!_xpc_runtime_is_app_sandboxed());

            let mut reply = 99u64;
            assert_eq!(xpc_pipe_routine(0, 0, &mut reply), libc::EPIPE);
            assert_eq!(reply, 0);

            // Array UUID
            let arr = xpc_array_create_empty();
            let uuid = [7u8; 16];
            xpc_array_set_uuid(arr, usize::MAX, uuid.as_ptr());
            let got = xpc_array_get_uuid(arr, 0);
            assert!(!got.is_null());
            assert_eq!(std::slice::from_raw_parts(got, 16), uuid);
            xpc_release(arr);
        }
    }
}
