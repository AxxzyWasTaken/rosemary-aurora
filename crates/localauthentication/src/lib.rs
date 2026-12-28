use std::ffi::{CStr, c_void};

use objc::object::Id;
use objc::sel::Sel;

const BLOCK_INVOKE_OFFSET: usize = 16;

/// `LAErrorBiometryNotAvailable = -6`.
const LA_ERROR_BIOMETRY_NOT_AVAILABLE: i64 = -6;

/// `LABiometryTypeNone = 0`.
const LA_BIOMETRY_TYPE_NONE: isize = 0;

const CLASSES: &[&CStr] = &[c"LAContext"];

const STRINGS: &[(&str, &str)] = &[("_LAErrorDomain", "com.apple.LocalAuthentication")];

unsafe extern "C" fn can_evaluate_policy(
    _receiver: Id,
    _sel: Sel,
    _policy: isize,
    error_out: *mut Id,
) -> u8 {
    if !error_out.is_null() {
        let err = foundation::error::make(
            "com.apple.LocalAuthentication",
            LA_ERROR_BIOMETRY_NOT_AVAILABLE,
            "Biometry is not available on this device.",
        );
        // SAFETY: caller supplied a writable NSError** out pointer.
        unsafe { *error_out = err };
    }
    0
}

struct PendingReply {
    handler: Id,
}

unsafe extern "C" fn invoke_reply(ctx: *mut c_void) {
    let pending = unsafe { Box::from_raw(ctx.cast::<PendingReply>()) };
    let invoke = unsafe {
        *(pending.handler as *const u8)
            .add(BLOCK_INVOKE_OFFSET)
            .cast::<Option<unsafe extern "C" fn(Id, i8, Id)>>()
    };
    if let Some(invoke) = invoke {
        let err = foundation::error::create(
            "com.apple.LocalAuthentication",
            LA_ERROR_BIOMETRY_NOT_AVAILABLE,
            "Biometry is not available on this device.",
            &[],
        );
        unsafe { invoke(pending.handler, 0, err) };
        if !err.is_null() {
            objc::arc::release(err);
        }
    }
    objc::block::release(pending.handler);
}

unsafe extern "C" fn evaluate_policy(
    _receiver: Id,
    _sel: Sel,
    _policy: isize,
    _reason: Id,
    reply: Id,
) {
    if reply.is_null() {
        return;
    }
    let pending = Box::new(PendingReply {
        handler: objc::block::copy(reply),
    });
    unsafe {
        darwin::dispatch::queue::async_f(
            darwin::dispatch::queue::get_global_queue(0, 0),
            Box::into_raw(pending) as u64,
            invoke_reply as *const () as u64,
        );
    }
}

unsafe extern "C" fn biometry_type(_receiver: Id, _sel: Sel) -> isize {
    LA_BIOMETRY_TYPE_NONE
}

unsafe extern "C" fn noop_void(_receiver: Id, _sel: Sel) {}
unsafe extern "C" fn noop_void_1(_receiver: Id, _sel: Sel, _arg: Id) {}
unsafe extern "C" fn return_nil(_receiver: Id, _sel: Sel) -> Id {
    std::ptr::null_mut()
}

/// Install LocalAuthentication classes and methods. Idempotent.
pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        let ctx = corefoundation::base::abstract_class(c"LAContext", None);
        ctx.replace_method(
            objc::sel::get("canEvaluatePolicy:error:"),
            can_evaluate_policy as *const c_void,
            c"B32@0:8q16^@24",
        );
        ctx.replace_method(
            objc::sel::get("evaluatePolicy:localizedReason:reply:"),
            evaluate_policy as *const c_void,
            c"v40@0:8q16@24@?32",
        );
        ctx.replace_method(
            objc::sel::get("biometryType"),
            biometry_type as *const c_void,
            c"q16@0:8",
        );
        ctx.replace_method(
            objc::sel::get("invalidate"),
            noop_void as *const c_void,
            c"v16@0:8",
        );
        for sel in [
            "setLocalizedFallbackTitle:",
            "setLocalizedCancelTitle:",
            "setLocalizedReason:",
        ] {
            ctx.replace_method(
                objc::sel::get(sel),
                noop_void_1 as *const c_void,
                c"v24@0:8@16",
            );
        }
        for sel in [
            "localizedFallbackTitle",
            "localizedCancelTitle",
            "localizedReason",
            "evaluatedPolicyDomainState",
        ] {
            ctx.replace_method(
                objc::sel::get(sel),
                return_nil as *const c_void,
                c"@16@0:8",
            );
        }
    });
}

/// Objective-C class objects and constants exported by LocalAuthentication.framework.
pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    let mut out = corefoundation::base::string_globals(STRINGS);
    for &c_name in CLASSES {
        let name = c_name.to_str().expect("valid UTF-8 class name");
        let cls = objc::class::lookup(c_name).expect("registered LocalAuthentication class");
        out.push((
            format!("_OBJC_CLASS_$_{name}"),
            objc::class::ptr(cls) as usize as u64,
        ));
        out.push((
            format!("_OBJC_METACLASS_$_{name}"),
            objc::class::ptr(cls.metaclass()) as usize as u64,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn can_evaluate_policy_returns_no_and_sets_error() {
        bootstrap();
        let pool = objc::arc::pool_push();
        let cls = objc::class::lookup(c"LAContext").unwrap();
        let ctx = objc::object::create_instance(cls, 0);
        let mut err: Id = std::ptr::null_mut();
        let ok: u8 = unsafe {
            objc::msg_send!(
                ctx,
                objc::sel::get("canEvaluatePolicy:error:"),
                1isize => isize,
                &raw mut err => *mut Id;
                u8
            )
        };
        assert_eq!(ok, 0);
        assert!(!err.is_null());
        let code: i64 = unsafe { objc::msg_send!(err, objc::sel::get("code"); i64) };
        assert_eq!(code, LA_ERROR_BIOMETRY_NOT_AVAILABLE);
        let biometry: isize = unsafe { objc::msg_send!(ctx, objc::sel::get("biometryType"); isize) };
        assert_eq!(biometry, LA_BIOMETRY_TYPE_NONE);
        objc::arc::release(ctx);
        objc::arc::pool_pop(pool);
    }
}
