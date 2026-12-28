use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};

use objc::class::Class;
use objc::object::Id;
use objc::sel::Sel;

const BLOCK_INVOKE_OFFSET: usize = 16;

/// `UNAuthorizationStatusDenied = 1`.
const UN_AUTHORIZATION_STATUS_DENIED: isize = 1;

const CLASSES: &[&CStr] = &[
    c"UNUserNotificationCenter",
    c"UNNotificationContent",
    c"UNMutableNotificationContent",
    c"UNNotificationRequest",
    c"UNNotificationSettings",
    c"UNNotificationSound",
    c"UNNotificationAction",
    c"UNTextInputNotificationAction",
    c"UNNotificationCategory",
    c"UNNotificationResponse",
    c"UNTextInputNotificationResponse",
    c"UNNotificationTrigger",
    c"UNTimeIntervalNotificationTrigger",
    c"UNCalendarNotificationTrigger",
    c"UNPushNotificationTrigger",
    c"UNNotification",
    c"UNNotificationAttachment",
];

const STRINGS: &[(&str, &str)] = &[
    (
        "_UNNotificationDefaultActionIdentifier",
        "com.apple.UNNotificationDefaultActionIdentifier",
    ),
    (
        "_UNNotificationDismissActionIdentifier",
        "com.apple.UNNotificationDismissActionIdentifier",
    ),
    ("_UNErrorDomain", "UNErrorDomain"),
];

static CENTER_DELEGATE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn current_notification_center(class: Id, _sel: Sel) -> Id {
    static CENTER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CENTER.get_or_init(|| {
        let cls = unsafe { objc::class::from_ptr(class as *const Class) }
            .expect("UNUserNotificationCenter class");
        let obj = objc::object::create_instance(cls, 0);
        objc::arc::retain(obj);
        obj as usize
    }) as Id
}

unsafe extern "C" fn center_delegate(_receiver: Id, _sel: Sel) -> Id {
    CENTER_DELEGATE.load(Ordering::Acquire) as Id
}

unsafe extern "C" fn center_set_delegate(_receiver: Id, _sel: Sel, delegate: Id) {
    CENTER_DELEGATE.store(delegate as usize, Ordering::Release);
}

struct PendingBoolError {
    handler: Id,
    granted: bool,
}

unsafe extern "C" fn invoke_bool_error(ctx: *mut c_void) {
    let pending = unsafe { Box::from_raw(ctx.cast::<PendingBoolError>()) };
    let invoke = unsafe {
        *(pending.handler as *const u8)
            .add(BLOCK_INVOKE_OFFSET)
            .cast::<Option<unsafe extern "C" fn(Id, i8, Id)>>()
    };
    if let Some(invoke) = invoke {
        unsafe { invoke(pending.handler, i8::from(pending.granted), std::ptr::null_mut()) };
    }
    objc::block::release(pending.handler);
}

struct PendingObj {
    handler: Id,
    arg: usize,
}

unsafe extern "C" fn invoke_obj(ctx: *mut c_void) {
    let pending = unsafe { Box::from_raw(ctx.cast::<PendingObj>()) };
    let invoke = unsafe {
        *(pending.handler as *const u8)
            .add(BLOCK_INVOKE_OFFSET)
            .cast::<Option<unsafe extern "C" fn(Id, Id)>>()
    };
    if let Some(invoke) = invoke {
        unsafe { invoke(pending.handler, pending.arg as Id) };
    }
    if pending.arg != 0 {
        objc::arc::release(pending.arg as Id);
    }
    objc::block::release(pending.handler);
}

unsafe extern "C" fn request_authorization(
    _receiver: Id,
    _sel: Sel,
    _options: usize,
    handler: Id,
) {
    if handler.is_null() {
        return;
    }
    let pending = Box::new(PendingBoolError {
        handler: objc::block::copy(handler),
        granted: false,
    });
    unsafe {
        darwin::dispatch::queue::async_f(
            darwin::dispatch::queue::get_global_queue(0, 0),
            Box::into_raw(pending) as u64,
            invoke_bool_error as *const () as u64,
        );
    }
}

unsafe extern "C" fn get_notification_settings(_receiver: Id, _sel: Sel, handler: Id) {
    if handler.is_null() {
        return;
    }
    let settings = objc::class::lookup(c"UNNotificationSettings")
        .map(|cls| objc::object::create_instance(cls, 0))
        .unwrap_or(std::ptr::null_mut());
    let pending = Box::new(PendingObj {
        handler: objc::block::copy(handler),
        arg: settings as usize,
    });
    unsafe {
        darwin::dispatch::queue::async_f(
            darwin::dispatch::queue::get_global_queue(0, 0),
            Box::into_raw(pending) as u64,
            invoke_obj as *const () as u64,
        );
    }
}

unsafe extern "C" fn add_notification_request(
    _receiver: Id,
    _sel: Sel,
    _request: Id,
    handler: Id,
) {
    if handler.is_null() {
        return;
    }
    let pending = Box::new(PendingObj {
        handler: objc::block::copy(handler),
        arg: 0,
    });
    unsafe {
        darwin::dispatch::queue::async_f(
            darwin::dispatch::queue::get_global_queue(0, 0),
            Box::into_raw(pending) as u64,
            invoke_obj as *const () as u64,
        );
    }
}

unsafe extern "C" fn get_empty_list_async(_receiver: Id, _sel: Sel, handler: Id) {
    if handler.is_null() {
        return;
    }
    let arr = corefoundation::collections::new_array(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    let pending = Box::new(PendingObj {
        handler: objc::block::copy(handler),
        arg: arr as usize,
    });
    unsafe {
        darwin::dispatch::queue::async_f(
            darwin::dispatch::queue::get_global_queue(0, 0),
            Box::into_raw(pending) as u64,
            invoke_obj as *const () as u64,
        );
    }
}

unsafe extern "C" fn noop_void(_receiver: Id, _sel: Sel) {}
unsafe extern "C" fn noop_void_1(_receiver: Id, _sel: Sel, _arg: Id) {}

unsafe extern "C" fn authorization_status(_receiver: Id, _sel: Sel) -> isize {
    UN_AUTHORIZATION_STATUS_DENIED
}

unsafe extern "C" fn request_factory(
    class: Id,
    _sel: Sel,
    _identifier: Id,
    _content: Id,
    _trigger: Id,
) -> Id {
    let Some(cls) = (unsafe { objc::class::from_ptr(class as *const Class) }) else {
        return std::ptr::null_mut();
    };
    objc::arc::autorelease(objc::object::create_instance(cls, 0))
}

unsafe extern "C" fn default_sound(class: Id, _sel: Sel) -> Id {
    let Some(cls) = (unsafe { objc::class::from_ptr(class as *const Class) }) else {
        return std::ptr::null_mut();
    };
    objc::arc::autorelease(objc::object::create_instance(cls, 0))
}

unsafe extern "C" fn trigger_with_interval(
    class: Id,
    _sel: Sel,
    _interval: f64,
    _repeats: u8,
) -> Id {
    let Some(cls) = (unsafe { objc::class::from_ptr(class as *const Class) }) else {
        return std::ptr::null_mut();
    };
    objc::arc::autorelease(objc::object::create_instance(cls, 0))
}

/// Install UserNotifications classes and methods. Idempotent.
pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        for &name in CLASSES {
            corefoundation::base::abstract_class(name, None);
        }

        if let Some(center) = objc::class::lookup(c"UNUserNotificationCenter") {
            center.metaclass().replace_method(
                objc::sel::get("currentNotificationCenter"),
                current_notification_center as *const c_void,
                c"@16@0:8",
            );
            center.replace_method(
                objc::sel::get("delegate"),
                center_delegate as *const c_void,
                c"@16@0:8",
            );
            center.replace_method(
                objc::sel::get("setDelegate:"),
                center_set_delegate as *const c_void,
                c"v24@0:8@16",
            );
            center.replace_method(
                objc::sel::get("requestAuthorizationWithOptions:completionHandler:"),
                request_authorization as *const c_void,
                c"v32@0:8Q16@?24",
            );
            center.replace_method(
                objc::sel::get("getNotificationSettingsWithCompletionHandler:"),
                get_notification_settings as *const c_void,
                c"v24@0:8@?16",
            );
            center.replace_method(
                objc::sel::get("addNotificationRequest:withCompletionHandler:"),
                add_notification_request as *const c_void,
                c"v32@0:8@16@?24",
            );
            center.replace_method(
                objc::sel::get("getDeliveredNotificationsWithCompletionHandler:"),
                get_empty_list_async as *const c_void,
                c"v24@0:8@?16",
            );
            center.replace_method(
                objc::sel::get("getPendingNotificationRequestsWithCompletionHandler:"),
                get_empty_list_async as *const c_void,
                c"v24@0:8@?16",
            );
            for sel in [
                "removeAllDeliveredNotifications",
                "removeAllPendingNotificationRequests",
            ] {
                center.replace_method(
                    objc::sel::get(sel),
                    noop_void as *const c_void,
                    c"v16@0:8",
                );
            }
            for sel in [
                "removeDeliveredNotificationsWithIdentifiers:",
                "removePendingNotificationRequestsWithIdentifiers:",
                "setNotificationCategories:",
            ] {
                center.replace_method(
                    objc::sel::get(sel),
                    noop_void_1 as *const c_void,
                    c"v24@0:8@16",
                );
            }
        }

        if let Some(settings) = objc::class::lookup(c"UNNotificationSettings") {
            settings.replace_method(
                objc::sel::get("authorizationStatus"),
                authorization_status as *const c_void,
                c"q16@0:8",
            );
        }

        if let Some(req) = objc::class::lookup(c"UNNotificationRequest") {
            req.metaclass().replace_method(
                objc::sel::get("requestWithIdentifier:content:trigger:"),
                request_factory as *const c_void,
                c"@40@0:8@16@24@32",
            );
        }

        if let Some(sound) = objc::class::lookup(c"UNNotificationSound") {
            sound.metaclass().replace_method(
                objc::sel::get("defaultSound"),
                default_sound as *const c_void,
                c"@16@0:8",
            );
        }

        if let Some(trigger) = objc::class::lookup(c"UNTimeIntervalNotificationTrigger") {
            trigger.metaclass().replace_method(
                objc::sel::get("triggerWithTimeInterval:repeats:"),
                trigger_with_interval as *const c_void,
                c"@28@0:8d16B24",
            );
        }
    });
}

/// Objective-C class objects and constants exported by UserNotifications.framework.
pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    let mut out = corefoundation::base::string_globals(STRINGS);
    for &c_name in CLASSES {
        let name = c_name.to_str().expect("valid UTF-8 class name");
        let cls = objc::class::lookup(c_name).expect("registered UserNotifications class");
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
    use std::sync::atomic::AtomicI8;

    #[test]
    fn center_singleton_and_authorization_callback() {
        bootstrap();
        let cls = objc::class::lookup(c"UNUserNotificationCenter").unwrap();
        let c1: Id = unsafe {
            objc::msg_send!(
                objc::class::ptr(cls) as Id,
                objc::sel::get("currentNotificationCenter");
                Id
            )
        };
        let c2: Id = unsafe {
            objc::msg_send!(
                objc::class::ptr(cls) as Id,
                objc::sel::get("currentNotificationCenter");
                Id
            )
        };
        assert!(!c1.is_null());
        assert_eq!(c1, c2);

        static SAW: AtomicI8 = AtomicI8::new(-1);
        #[repr(C)]
        struct Block {
            isa: *const c_void,
            flags: i32,
            reserved: i32,
            invoke: unsafe extern "C" fn(Id, i8, Id),
            descriptor: *const c_void,
        }
        unsafe extern "C" fn cb(_b: Id, granted: i8, _err: Id) {
            SAW.store(granted, Ordering::SeqCst);
        }
        let mut blk = Block {
            isa: std::ptr::null(),
            flags: 1 << 28,
            reserved: 0,
            invoke: cb,
            descriptor: std::ptr::null(),
        };
        unsafe {
            objc::msg_send!(
                c1,
                objc::sel::get("requestAuthorizationWithOptions:completionHandler:"),
                0usize => usize,
                (&raw mut blk).cast::<c_void>() as Id => Id;
                ()
            );
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while SAW.load(Ordering::SeqCst) < 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(SAW.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn exports_default_action_identifier() {
        let syms = data_symbols();
        assert!(
            syms.iter()
                .any(|(n, a)| n == "_UNNotificationDefaultActionIdentifier" && *a != 0)
        );
    }
}
