use std::ffi::c_void;

use objc::object::Id;
use objc::sel::Sel;

use crate::define::{class_methods, methods};

#[repr(C)]
struct Exception {
    isa: *const c_void,
    name: Id,
    reason: Id,
    user_info: Id,
}

pub const INSTANCE_SIZE: usize = size_of::<Exception>();

/// # Safety
///
/// `receiver` must be an `NSException` this module made.
unsafe fn exception_of<'a>(receiver: Id) -> Option<&'a Exception> {
    let is_exception = unsafe { objc::object::class_of(receiver) }.is_some_and(|c| {
        objc::class::lookup(c"NSException").is_some_and(|k| c.chain().any(|x| std::ptr::eq(x, k)))
    });
    // SAFETY: the check above says the storage is this module's.
    is_exception.then(|| unsafe { &*(receiver as *const Exception) })
}

unsafe extern "C" fn name(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: the caller sends to a live object.
    unsafe { exception_of(receiver) }.map_or(std::ptr::null_mut(), |e| e.name)
}

unsafe extern "C" fn reason(receiver: Id, _sel: Sel) -> Id {
    unsafe { exception_of(receiver) }.map_or(std::ptr::null_mut(), |e| e.reason)
}

unsafe extern "C" fn user_info(receiver: Id, _sel: Sel) -> Id {
    unsafe { exception_of(receiver) }.map_or(std::ptr::null_mut(), |e| e.user_info)
}

/// `+exceptionWithName:reason:userInfo:`, and the `-initWith...` it wraps.
unsafe extern "C" fn init(receiver: Id, _sel: Sel, name: Id, reason: Id, user_info: Id) -> Id {
    for object in [name, reason, user_info] {
        objc::arc::retain(object);
    }
    // SAFETY: `Exception` is the layout the class was registered with, and the
    // receiver is an instance of it.
    unsafe {
        let e = receiver as *mut Exception;
        (*e).name = name;
        (*e).reason = reason;
        (*e).user_info = user_info;
    }
    receiver
}

unsafe extern "C" fn exception_with(
    class: Id,
    _sel: Sel,
    name: Id,
    reason: Id,
    user_info: Id,
) -> Id {
    // SAFETY: `class` is `NSException`, which this module registered.
    let exception = unsafe {
        corefoundation::base::allocate::<Exception>(
            objc::class::from_ptr(class as *const objc::class::Class).expect("a class"),
        )
    } as Id;
    // SAFETY: a fresh instance, and the prototype above.
    unsafe {
        init(
            exception,
            objc::sel::get("initWithName:reason:userInfo:"),
            name,
            reason,
            user_info,
        )
    };
    objc::arc::autorelease(exception)
}

static ASSERTION_HANDLER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

unsafe extern "C" fn current_handler(class: Id, _sel: Sel) -> Id {
    *ASSERTION_HANDLER.get_or_init(|| {
        // SAFETY: `class` is `NSAssertionHandler`, registered in `install()`.
        let object = unsafe {
            objc::object::create_instance(
                objc::class::from_ptr(class as *const objc::class::Class).expect("a class"),
                0,
            )
        };
        objc::arc::retain(object);
        object as usize
    }) as Id
}

unsafe extern "C" fn handle_failure_in_method(
    _receiver: Id,
    _sel: Sel,
    selector: Sel,
    _object: Id,
    file: Id,
    line: isize,
    description: Id,
) {
    let sel_name = if selector.is_null() {
        "<unknown>".to_string()
    } else {
        // SAFETY: `selector` is a live ObjC selector.
        unsafe { std::ffi::CStr::from_ptr(objc::sel::name(selector)) }
            .to_string_lossy()
            .into_owned()
    };
    let file_name = String::from_utf8_lossy(&unsafe { crate::string::bytes(file) }).into_owned();
    let desc = String::from_utf8_lossy(&unsafe { crate::string::bytes(description) }).into_owned();
    eprintln!("NSAssertionHandler: failure in method {sel_name} at {file_name}:{line}: {desc}");
}

unsafe extern "C" fn handle_failure_in_function(
    _receiver: Id,
    _sel: Sel,
    function_name: Id,
    file: Id,
    line: isize,
    description: Id,
) {
    let func =
        String::from_utf8_lossy(&unsafe { crate::string::bytes(function_name) }).into_owned();
    let file_name = String::from_utf8_lossy(&unsafe { crate::string::bytes(file) }).into_owned();
    let desc = String::from_utf8_lossy(&unsafe { crate::string::bytes(description) }).into_owned();
    eprintln!("NSAssertionHandler: failure in function {func} at {file_name}:{line}: {desc}");
}

pub(crate) fn install() {
    let class = corefoundation::base::register(c"NSException", None, INSTANCE_SIZE, false);
    class_methods!(class, {
        "exceptionWithName:reason:userInfo:" => exception_with, c"@40@0:8@16@24@32";
    });
    methods!(class, {
        "initWithName:reason:userInfo:" => init, c"@40@0:8@16@24@32";
        "name" => name, c"@16@0:8";
        "reason" => reason, c"@16@0:8";
        "userInfo" => user_info, c"@16@0:8";
    });

    let handler =
        corefoundation::base::register(c"NSAssertionHandler", None, size_of::<usize>(), false);
    class_methods!(handler, {
        "currentHandler" => current_handler, c"@16@0:8";
    });
    methods!(handler, {
        "handleFailureInMethod:object:file:lineNumber:description:"
            => handle_failure_in_method, c"v56@0:8:16@24@32q40@48";
        "handleFailureInFunction:file:lineNumber:description:"
            => handle_failure_in_function, c"v48@0:8@16@24q32@40";
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exception_reports_the_three_it_was_made_with() {
        crate::bootstrap();
        let class = objc::class::lookup(c"NSException").expect("NSException");
        let text = crate::string::from_str("NSRangeException");
        let why = crate::string::from_str("out of bounds");
        // SAFETY: the prototypes the selectors declare.
        unsafe {
            let e = exception_with(
                objc::class::ptr(class) as Id,
                objc::sel::get("exceptionWithName:reason:userInfo:"),
                text,
                why,
                std::ptr::null_mut(),
            );
            assert_eq!(name(e, objc::sel::get("name")), text);
            assert_eq!(reason(e, objc::sel::get("reason")), why);
            assert!(user_info(e, objc::sel::get("userInfo")).is_null());
        }
    }

    #[test]
    fn assertion_handler_is_a_singleton_and_handles_failures() {
        crate::bootstrap();
        let class = objc::class::lookup(c"NSAssertionHandler").expect("NSAssertionHandler");
        let file = crate::string::from_str("test.m");
        let desc = crate::string::from_str("invariant check");
        let func = crate::string::from_str("my_func");
        unsafe {
            let h1 = current_handler(objc::class::ptr(class) as Id, objc::sel::get("currentHandler"));
            let h2 = current_handler(objc::class::ptr(class) as Id, objc::sel::get("currentHandler"));
            assert!(!h1.is_null());
            assert_eq!(h1, h2);
            handle_failure_in_method(
                h1,
                objc::sel::get("handleFailureInMethod:object:file:lineNumber:description:"),
                objc::sel::get("foo"),
                std::ptr::null_mut(),
                file,
                42,
                desc,
            );
            handle_failure_in_function(
                h1,
                objc::sel::get("handleFailureInFunction:file:lineNumber:description:"),
                func,
                file,
                43,
                desc,
            );
        }
    }
}
