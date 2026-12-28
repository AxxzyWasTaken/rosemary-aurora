use std::ffi::{CStr, CString, c_char, c_void};

use objc::object::Id;
use objc::sel::Sel;

use crate::define::{class_methods, methods};

#[repr(C)]
struct Signature {
    isa: *const c_void,
    /// Owned; freed by `-dealloc`.
    parsed: *mut Parsed,
}

struct Parsed {
    /// The return type first, then one per argument including `self` and `_cmd`.
    types: Vec<CString>,
    frame_length: usize,
}

fn signature_class() -> &'static objc::class::Class {
    corefoundation::base::register(
        c"NSMethodSignature",
        None,
        std::mem::size_of::<Signature>(),
        false,
    )
}

/// Split an encoding such as `v24@0:8@16` into its types, dropping offsets.
///
/// `None` for an encoding that does not parse, which `+signatureWithObjCTypes:`
/// answers with nil rather than a signature with the wrong arity.
fn parse(encoding: &[u8]) -> Option<Parsed> {
    let mut types = Vec::new();
    let mut frame_length = None;
    let mut rest = encoding;
    while !rest.is_empty() {
        let length = type_length(rest)?;
        types.push(CString::new(&rest[..length]).ok()?);
        rest = &rest[length..];
        let digits = rest
            .iter()
            .take_while(|b| b.is_ascii_digit() || **b == b'-' || **b == b'+')
            .count();
        if types.len() == 1 {
            frame_length = std::str::from_utf8(&rest[..digits]).ok()?.parse().ok();
        }
        rest = &rest[digits..];
    }
    if types.is_empty() {
        return None;
    }
    let frame_length = frame_length.unwrap_or_else(|| {
        types[1..]
            .iter()
            .map(|t| size_of_type(t.as_bytes()).unwrap_or(8).next_multiple_of(8))
            .sum()
    });
    Some(Parsed {
        types,
        frame_length,
    })
}

/// The length of the single type at the front of `bytes`, qualifiers included.
fn type_length(bytes: &[u8]) -> Option<usize> {
    let qualifiers = bytes.iter().take_while(|b| b"rnNoORVA".contains(b)).count();
    let rest = &bytes[qualifiers..];
    let length = match *rest.first()? {
        b'^' => 1 + type_length(&rest[1..])?,
        b'{' => bracketed(rest, b'{', b'}')?,
        b'(' => bracketed(rest, b'(', b')')?,
        b'[' => bracketed(rest, b'[', b']')?,
        b'b' => 1 + rest[1..].iter().take_while(|b| b.is_ascii_digit()).count(),
        b'@' => match rest.get(1) {
            Some(b'?') => 2,
            Some(b'"') => 2 + rest[2..].iter().position(|b| *b == b'"')? + 1,
            _ => 1,
        },
        c if b"cislqCISLQfdDBv*#:?".contains(&c) => 1,
        _ => return None,
    };
    Some(qualifiers + length)
}

fn bracketed(bytes: &[u8], open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    for (i, b) in bytes.iter().enumerate() {
        if *b == open {
            depth += 1;
        } else if *b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

/// The size of one x86-64/arm64 type, or `None` where it cannot be known.
fn size_of_type(bytes: &[u8]) -> Option<usize> {
    let bytes = &bytes[bytes.iter().take_while(|b| b"rnNoORVA".contains(b)).count()..];
    Some(match *bytes.first()? {
        b'c' | b'C' | b'B' => 1,
        b's' | b'S' => 2,
        b'i' | b'I' | b'f' => 4,
        b'l' | b'L' | b'q' | b'Q' | b'd' | b'^' | b'*' | b'#' | b':' | b'@' | b'?' => 8,
        b'D' => 16,
        b'v' => 0,
        b'{' => {
            let inner = &bytes[1..bytes.len() - 1];
            let fields = &inner[inner.iter().position(|b| *b == b'=')? + 1..];
            let (mut size, mut align, mut rest) = (0usize, 1usize, fields);
            while !rest.is_empty() {
                let length = type_length(rest)?;
                let field = size_of_type(&rest[..length])?;
                let a = alignment_of_type(&rest[..length])?;
                size = size.next_multiple_of(a) + field;
                align = align.max(a);
                rest = &rest[length..];
            }
            size.next_multiple_of(align)
        }
        _ => return None,
    })
}

fn alignment_of_type(bytes: &[u8]) -> Option<usize> {
    let bytes = &bytes[bytes.iter().take_while(|b| b"rnNoORVA".contains(b)).count()..];
    match *bytes.first()? {
        b'{' => {
            let inner = &bytes[1..bytes.len() - 1];
            let mut rest = &inner[inner.iter().position(|b| *b == b'=')? + 1..];
            let mut align = 1;
            while !rest.is_empty() {
                let length = type_length(rest)?;
                align = align.max(alignment_of_type(&rest[..length])?);
                rest = &rest[length..];
            }
            Some(align)
        }
        _ => size_of_type(bytes).map(|s| s.clamp(1, 8)),
    }
}

fn new_signature(encoding: &[u8]) -> Id {
    let Some(parsed) = parse(encoding) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the body begins with `isa` and matches the registered size.
    let signature = unsafe { corefoundation::base::allocate::<Signature>(signature_class()) };
    // SAFETY: a fresh instance whose payload is ours to initialize.
    unsafe { (*signature).parsed = Box::into_raw(Box::new(parsed)) };
    objc::arc::autorelease(signature as Id)
}

fn parsed(receiver: Id) -> &'static Parsed {
    // SAFETY: installed only on `NSMethodSignature`, whose `parsed` is set at
    // creation and lives until `-dealloc`.
    unsafe { &*(*(receiver as *const Signature)).parsed }
}

unsafe extern "C" fn signature_with_types(_class: Id, _sel: Sel, types: *const c_char) -> Id {
    if types.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the caller passed a NUL-terminated encoding.
    new_signature(unsafe { CStr::from_ptr(types) }.to_bytes())
}

unsafe extern "C" fn number_of_arguments(receiver: Id, _sel: Sel) -> usize {
    parsed(receiver).types.len() - 1
}

unsafe extern "C" fn argument_type(receiver: Id, _sel: Sel, index: usize) -> *const c_char {
    match parsed(receiver).types.get(index + 1) {
        Some(t) => t.as_ptr(),
        None => {
            objc::fail!("-[NSMethodSignature getArgumentTypeAtIndex:]: index {index} out of bounds")
        }
    }
}

unsafe extern "C" fn return_type(receiver: Id, _sel: Sel) -> *const c_char {
    parsed(receiver).types[0].as_ptr()
}

unsafe extern "C" fn return_length(receiver: Id, _sel: Sel) -> usize {
    size_of_type(parsed(receiver).types[0].as_bytes()).unwrap_or(0)
}

unsafe extern "C" fn frame_length(receiver: Id, _sel: Sel) -> usize {
    parsed(receiver).frame_length
}

unsafe extern "C" fn is_oneway(receiver: Id, _sel: Sel) -> bool {
    parsed(receiver).types[0].as_bytes().starts_with(b"V")
}

unsafe extern "C" fn dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: the box `new_signature` leaked, freed once here.
    unsafe { drop(Box::from_raw((*(receiver as *mut Signature)).parsed)) };
    objc::arc::finalize(receiver);
}

/// `-methodSignatureForSelector:`: nil for a message the receiver does not
/// answer, which is how a caller tells the two apart.
unsafe extern "C" fn method_signature_for_selector(receiver: Id, _sel: Sel, selector: Sel) -> Id {
    // SAFETY: the receiver is a live object; a class receiver resolves through
    // its metaclass, which is where its class methods are.
    let method = unsafe { objc::object::class_of(receiver) }.and_then(|c| c.method(selector));
    signature_of(method)
}

unsafe extern "C" fn instance_method_signature_for_selector(
    receiver: Id,
    _sel: Sel,
    selector: Sel,
) -> Id {
    // SAFETY: the receiver is a class.
    let class = unsafe { objc::class::from_ptr(receiver as *const objc::class::Class) };
    signature_of(class.and_then(|c| c.method(selector)))
}

fn signature_of(method: Option<&'static objc::class::Method>) -> Id {
    let Some(method) = method else {
        return std::ptr::null_mut();
    };
    let types = method.types();
    if types.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: a method's types are a NUL-terminated string the runtime keeps.
    new_signature(unsafe { CStr::from_ptr(types) }.to_bytes())
}

#[repr(C)]
struct Invocation {
    isa: *const c_void,
    /// Owned; freed by `-dealloc`.
    state: *mut InvocationState,
}

struct InvocationState {
    signature: Id,
    /// One byte buffer per argument slot (`self`, `_cmd`, arg2, ...).
    args: Vec<Vec<u8>>,
    /// Return value buffer sized to `methodReturnLength`.
    ret: Vec<u8>,
    retained: bool,
}

fn invocation_class() -> &'static objc::class::Class {
    corefoundation::base::register(
        c"NSInvocation",
        None,
        std::mem::size_of::<Invocation>(),
        false,
    )
}

fn invocation_state(receiver: Id) -> &'static mut InvocationState {
    // SAFETY: installed only on `NSInvocation`, whose `state` is initialized
    // at creation and freed once in `-dealloc`.
    unsafe { &mut *(*(receiver as *mut Invocation)).state }
}

fn read_word(buf: &[u8]) -> usize {
    let mut word = [0u8; 8];
    let n = buf.len().min(8);
    word[..n].copy_from_slice(&buf[..n]);
    usize::from_ne_bytes(word)
}

fn is_object_encoding(bytes: &[u8]) -> bool {
    let trimmed = &bytes[bytes.iter().take_while(|b| b"rnNoORVA".contains(b)).count()..];
    matches!(trimmed.first(), Some(b'@'))
}

unsafe extern "C" fn invocation_with_signature(_class: Id, _sel: Sel, signature: Id) -> Id {
    if signature.is_null() {
        return std::ptr::null_mut();
    }
    let sig = parsed(signature);
    let args = sig.types[1..]
        .iter()
        .map(|ty| vec![0u8; size_of_type(ty.as_bytes()).unwrap_or(8).max(1)])
        .collect();
    let ret_len = size_of_type(sig.types[0].as_bytes()).unwrap_or(0);
    objc::arc::retain(signature);
    let state = InvocationState {
        signature,
        args,
        ret: vec![0u8; ret_len],
        retained: false,
    };
    // SAFETY: `Invocation` begins with `isa` and matches the registered size.
    let inv = unsafe { corefoundation::base::allocate::<Invocation>(invocation_class()) };
    unsafe { (*inv).state = Box::into_raw(Box::new(state)) };
    objc::arc::autorelease(inv as Id)
}

unsafe extern "C" fn inv_method_signature(receiver: Id, _sel: Sel) -> Id {
    invocation_state(receiver).signature
}

unsafe extern "C" fn inv_target(receiver: Id, _sel: Sel) -> Id {
    let st = invocation_state(receiver);
    st.args
        .first()
        .map_or(std::ptr::null_mut(), |b| read_word(b) as Id)
}

unsafe extern "C" fn inv_set_target(receiver: Id, _sel: Sel, target: Id) {
    let st = invocation_state(receiver);
    if let Some(slot) = st.args.first_mut() {
        if st.retained {
            let old = read_word(slot) as Id;
            if old != target {
                objc::arc::retain(target);
                objc::arc::release(old);
            }
        }
        let bytes = (target as usize).to_ne_bytes();
        let n = slot.len().min(bytes.len());
        slot[..n].copy_from_slice(&bytes[..n]);
    }
}

unsafe extern "C" fn inv_selector(receiver: Id, _sel: Sel) -> Sel {
    let st = invocation_state(receiver);
    // SAFETY: `Sel` is a pointer-sized handle stored verbatim in argument slot 1.
    std::ptr::with_exposed_provenance(st.args.get(1).map_or(0, |b| read_word(b)))
}

unsafe extern "C" fn inv_set_selector(receiver: Id, _sel: Sel, selector: Sel) {
    let st = invocation_state(receiver);
    if let Some(slot) = st.args.get_mut(1) {
        let word: usize = unsafe { std::mem::transmute(selector) };
        let bytes = word.to_ne_bytes();
        let n = slot.len().min(bytes.len());
        slot[..n].copy_from_slice(&bytes[..n]);
    }
}

unsafe extern "C" fn inv_arguments_retained(receiver: Id, _sel: Sel) -> bool {
    invocation_state(receiver).retained
}

unsafe extern "C" fn inv_retain_arguments(receiver: Id, _sel: Sel) {
    let st = invocation_state(receiver);
    if st.retained {
        return;
    }
    st.retained = true;
    let sig = parsed(st.signature);
    for (idx, slot) in st.args.iter().enumerate() {
        if sig
            .types
            .get(idx + 1)
            .is_some_and(|ty| is_object_encoding(ty.as_bytes()))
        {
            objc::arc::retain(read_word(slot) as Id);
        }
    }
    if is_object_encoding(sig.types[0].as_bytes()) && st.ret.len() >= 8 {
        objc::arc::retain(read_word(&st.ret) as Id);
    }
}

unsafe extern "C" fn inv_get_argument(
    receiver: Id,
    _sel: Sel,
    buffer: *mut u8,
    index: usize,
) {
    if buffer.is_null() {
        return;
    }
    let st = invocation_state(receiver);
    let Some(slot) = st.args.get(index) else {
        objc::fail!("-[NSInvocation getArgument:atIndex:]: index {index} out of bounds");
    };
    unsafe { std::ptr::copy_nonoverlapping(slot.as_ptr(), buffer, slot.len()) };
}

unsafe extern "C" fn inv_set_argument(
    receiver: Id,
    _sel: Sel,
    buffer: *const u8,
    index: usize,
) {
    if buffer.is_null() {
        return;
    }
    let st = invocation_state(receiver);
    let sig = parsed(st.signature);
    let is_obj = sig
        .types
        .get(index + 1)
        .is_some_and(|ty| is_object_encoding(ty.as_bytes()));
    let Some(slot) = st.args.get_mut(index) else {
        objc::fail!("-[NSInvocation setArgument:atIndex:]: index {index} out of bounds");
    };
    let old = if st.retained && is_obj {
        read_word(slot) as Id
    } else {
        std::ptr::null_mut()
    };
    unsafe { std::ptr::copy_nonoverlapping(buffer, slot.as_mut_ptr(), slot.len()) };
    if st.retained && is_obj {
        let new = read_word(slot) as Id;
        if new != old {
            objc::arc::retain(new);
            objc::arc::release(old);
        }
    }
}

unsafe extern "C" fn inv_get_return_value(receiver: Id, _sel: Sel, buffer: *mut u8) {
    let st = invocation_state(receiver);
    if buffer.is_null() || st.ret.is_empty() {
        return;
    }
    unsafe { std::ptr::copy_nonoverlapping(st.ret.as_ptr(), buffer, st.ret.len()) };
}

unsafe extern "C" fn inv_set_return_value(receiver: Id, _sel: Sel, buffer: *const u8) {
    let st = invocation_state(receiver);
    if buffer.is_null() || st.ret.is_empty() {
        return;
    }
    let is_obj = is_object_encoding(parsed(st.signature).types[0].as_bytes());
    let old = if st.retained && is_obj {
        read_word(&st.ret) as Id
    } else {
        std::ptr::null_mut()
    };
    unsafe { std::ptr::copy_nonoverlapping(buffer, st.ret.as_mut_ptr(), st.ret.len()) };
    if st.retained && is_obj {
        let new = read_word(&st.ret) as Id;
        if new != old {
            objc::arc::retain(new);
            objc::arc::release(old);
        }
    }
}

unsafe extern "C" fn inv_invoke(receiver: Id, _sel: Sel) {
    let st = invocation_state(receiver);
    let target = st
        .args
        .first()
        .map_or(std::ptr::null_mut(), |b| read_word(b) as Id);
    if target.is_null() {
        st.ret.fill(0);
        return;
    }
    let selector: Sel =
        std::ptr::with_exposed_provenance(st.args.get(1).map_or(0, |b| read_word(b)));
    let sig = parsed(st.signature);
    let ret_ty = sig.types[0].as_bytes();
    let ret_trim = &ret_ty[ret_ty.iter().take_while(|b| b"rnNoORVA".contains(b)).count()..];
    let ret_kind = ret_trim.first().copied().unwrap_or(b'v');
    let extra = st.args.len().saturating_sub(2);
    let w = |i: usize| st.args.get(i).map_or(0usize, |b| read_word(b));
    let entry = objc::msg::entry();

    // Dispatch up to 4 explicit integer/pointer/object arguments for common
    // scalar/pointer/void/double return types.
    let result_word: usize = match (ret_kind, extra) {
        (b'd', 0) => {
            let f: unsafe extern "C" fn(Id, Sel) -> f64 = unsafe { std::mem::transmute(entry) };
            unsafe { f(target, selector) }.to_bits() as usize
        }
        (b'd', 1) => {
            let f: unsafe extern "C" fn(Id, Sel, usize) -> f64 =
                unsafe { std::mem::transmute(entry) };
            unsafe { f(target, selector, w(2)) }.to_bits() as usize
        }
        (b'f', 0) => {
            let f: unsafe extern "C" fn(Id, Sel) -> f32 = unsafe { std::mem::transmute(entry) };
            unsafe { f(target, selector) }.to_bits() as usize
        }
        (_, 0) => {
            let f: unsafe extern "C" fn(Id, Sel) -> usize =
                unsafe { std::mem::transmute(entry) };
            unsafe { f(target, selector) }
        }
        (_, 1) => {
            let f: unsafe extern "C" fn(Id, Sel, usize) -> usize =
                unsafe { std::mem::transmute(entry) };
            unsafe { f(target, selector, w(2)) }
        }
        (_, 2) => {
            let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> usize =
                unsafe { std::mem::transmute(entry) };
            unsafe { f(target, selector, w(2), w(3)) }
        }
        (_, 3) => {
            let f: unsafe extern "C" fn(Id, Sel, usize, usize, usize) -> usize =
                unsafe { std::mem::transmute(entry) };
            unsafe { f(target, selector, w(2), w(3), w(4)) }
        }
        _ => {
            let f: unsafe extern "C" fn(Id, Sel, usize, usize, usize, usize) -> usize =
                unsafe { std::mem::transmute(entry) };
            unsafe { f(target, selector, w(2), w(3), w(4), w(5)) }
        }
    };

    if !st.ret.is_empty() {
        let is_obj = is_object_encoding(ret_ty);
        let old = if st.retained && is_obj {
            read_word(&st.ret) as Id
        } else {
            std::ptr::null_mut()
        };
        let bytes = result_word.to_ne_bytes();
        let n = st.ret.len().min(bytes.len());
        st.ret[..n].copy_from_slice(&bytes[..n]);
        if st.retained && is_obj {
            let new = read_word(&st.ret) as Id;
            if new != old {
                objc::arc::retain(new);
                objc::arc::release(old);
            }
        }
    }
}

unsafe extern "C" fn inv_invoke_with_target(receiver: Id, sel: Sel, target: Id) {
    unsafe {
        inv_set_target(receiver, sel, target);
        inv_invoke(receiver, sel);
    }
}

unsafe extern "C" fn inv_dealloc(receiver: Id, _sel: Sel) {
    let raw = unsafe { (*(receiver as *mut Invocation)).state };
    if !raw.is_null() {
        let st = unsafe { Box::from_raw(raw) };
        if st.retained {
            let sig = parsed(st.signature);
            for (idx, slot) in st.args.iter().enumerate() {
                if sig
                    .types
                    .get(idx + 1)
                    .is_some_and(|ty| is_object_encoding(ty.as_bytes()))
                {
                    objc::arc::release(read_word(slot) as Id);
                }
            }
            if is_object_encoding(sig.types[0].as_bytes()) && st.ret.len() >= 8 {
                objc::arc::release(read_word(&st.ret) as Id);
            }
        }
        objc::arc::release(st.signature);
    }
    objc::arc::finalize(receiver);
}

pub(crate) fn install() {
    let class = signature_class();
    class_methods!(class, {
        "signatureWithObjCTypes:" => signature_with_types, c"@24@0:8r*16";
    });
    methods!(class, {
        "numberOfArguments" => number_of_arguments, c"Q16@0:8";
        "getArgumentTypeAtIndex:" => argument_type, c"r*24@0:8Q16";
        "methodReturnType" => return_type, c"r*16@0:8";
        "methodReturnLength" => return_length, c"Q16@0:8";
        "frameLength" => frame_length, c"Q16@0:8";
        "isOneway" => is_oneway, c"B16@0:8";
        "dealloc" => dealloc, c"v16@0:8";
    });
    let invocation = invocation_class();
    class_methods!(invocation, {
        "invocationWithMethodSignature:" => invocation_with_signature, c"@24@0:8@16";
    });
    methods!(invocation, {
        "methodSignature" => inv_method_signature, c"@16@0:8";
        "target" => inv_target, c"@16@0:8";
        "setTarget:" => inv_set_target, c"v24@0:8@16";
        "selector" => inv_selector, c":16@0:8";
        "setSelector:" => inv_set_selector, c"v24@0:8:16";
        "argumentsRetained" => inv_arguments_retained, c"B16@0:8";
        "retainArguments" => inv_retain_arguments, c"v16@0:8";
        "getArgument:atIndex:" => inv_get_argument, c"v32@0:8^v16q24";
        "setArgument:atIndex:" => inv_set_argument, c"v32@0:8^v16q24";
        "getReturnValue:" => inv_get_return_value, c"v24@0:8^v16";
        "setReturnValue:" => inv_set_return_value, c"v24@0:8^v16";
        "invoke" => inv_invoke, c"v16@0:8";
        "invokeWithTarget:" => inv_invoke_with_target, c"v24@0:8@16";
        "dealloc" => inv_dealloc, c"v16@0:8";
    });
    let nsobject = objc::class::lookup(c"NSObject").expect("the runtime's own NSObject");
    methods!(nsobject, {
        "methodSignatureForSelector:" => method_signature_for_selector, c"@24@0:8:16";
    });
    class_methods!(nsobject, {
        "methodSignatureForSelector:" => method_signature_for_selector, c"@24@0:8:16";
        "instanceMethodSignatureForSelector:" => instance_method_signature_for_selector,
            c"@24@0:8:16";
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_an_encoding_into_types() {
        let parsed =
            parse(b"{CGRect={CGPoint=dd}{CGSize=dd}}48@0:8{CGRect={CGPoint=dd}{CGSize=dd}}16")
                .expect("parses");
        assert_eq!(parsed.types.len(), 4);
        assert_eq!(parsed.types[2].as_bytes(), b":");
        assert_eq!(parsed.frame_length, 48);
        assert_eq!(size_of_type(parsed.types[0].as_bytes()), Some(32));
        assert_eq!(size_of_type(b"{x=cid}"), Some(16));
    }

    #[test]
    fn answers_nil_for_a_missing_selector() {
        crate::bootstrap();
        let pool = objc::arc::pool_push();
        let class = objc::class::lookup(c"NSObject").expect("NSObject");
        let object = objc::object::create_instance(class, 0);
        let sel = objc::sel::get("methodSignatureForSelector:");
        // SAFETY: a live object and registered selectors.
        unsafe {
            assert!(
                method_signature_for_selector(object, sel, objc::sel::get("noSuchThing")).is_null()
            );
            let signature = method_signature_for_selector(object, sel, objc::sel::get("isEqual:"));
            assert!(!signature.is_null());
            assert_eq!(number_of_arguments(signature, sel), 3);
            assert_eq!(CStr::from_ptr(return_type(signature, sel)).to_bytes(), b"B");
            assert_eq!(return_length(signature, sel), 1);
        }
        objc::arc::pool_pop(pool);
        objc::arc::release(object);
    }

    #[test]
    fn invocation_dispatches_messages_and_round_trips_arguments() {
        crate::bootstrap();
        let pool = objc::arc::pool_push();
        let text = crate::string::from_str("hello-iina");
        let sel_len = objc::sel::get("length");
        let sel_has_prefix = objc::sel::get("hasPrefix:");
        let prefix = crate::string::from_str("hello");

        // SAFETY: live strings and registered selectors.
        unsafe {
            let sig = method_signature_for_selector(
                text,
                objc::sel::get("methodSignatureForSelector:"),
                sel_len,
            );
            assert!(!sig.is_null());
            let inv = invocation_with_signature(
                std::ptr::null_mut(),
                objc::sel::get("invocationWithMethodSignature:"),
                sig,
            );
            assert!(!inv.is_null());
            inv_set_selector(inv, objc::sel::get("setSelector:"), sel_len);
            inv_invoke_with_target(inv, objc::sel::get("invokeWithTarget:"), text);
            let mut len: usize = 0;
            inv_get_return_value(
                inv,
                objc::sel::get("getReturnValue:"),
                &raw mut len as *mut u8,
            );
            assert_eq!(len, 10);

            let sig2 = method_signature_for_selector(
                text,
                objc::sel::get("methodSignatureForSelector:"),
                sel_has_prefix,
            );
            let inv2 = invocation_with_signature(
                std::ptr::null_mut(),
                objc::sel::get("invocationWithMethodSignature:"),
                sig2,
            );
            inv_set_target(inv2, objc::sel::get("setTarget:"), text);
            inv_set_selector(inv2, objc::sel::get("setSelector:"), sel_has_prefix);
            let arg = prefix;
            inv_set_argument(
                inv2,
                objc::sel::get("setArgument:atIndex:"),
                &raw const arg as *const u8,
                2,
            );
            inv_retain_arguments(inv2, objc::sel::get("retainArguments"));
            assert!(inv_arguments_retained(inv2, objc::sel::get("argumentsRetained")));
            inv_invoke(inv2, objc::sel::get("invoke"));
            let mut matched = false;
            inv_get_return_value(
                inv2,
                objc::sel::get("getReturnValue:"),
                &raw mut matched as *mut u8,
            );
            assert!(matched);
        }

        objc::arc::pool_pop(pool);
        objc::arc::release(prefix);
        objc::arc::release(text);
    }
}
