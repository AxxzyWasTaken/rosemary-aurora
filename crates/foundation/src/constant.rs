use std::ffi::{c_char, c_void};

use corefoundation::api;
use corefoundation::base::CFTypeRef;
use corefoundation::callbacks::Policy;
use corefoundation::collections;
use objc::class::Class;
use objc::object::Id;
use objc::sel::Sel;

use crate::define::methods;

#[repr(C)]
struct ConstantDouble {
    isa: *const Class,
    value: f64,
}

#[repr(C)]
struct ConstantFloat {
    isa: *const Class,
    value: f32,
}

#[repr(C)]
struct ConstantInteger {
    isa: *const Class,
    encoding: *const c_char,
    value: i64,
}

/// Clang's compile-time constant dictionary literal (`@{...}` under
/// `-fconstant-cfstrings` / `-fobjc-constant-literals`): five pointer-sized
/// words in `__DATA_CONST`.
#[repr(C)]
struct ConstantDictionary {
    isa: *const Class,
    options: usize,
    count: usize,
    keys: *const Id,
    objects: *const Id,
}

/// Clang's compile-time constant array literal (`@[...]`): three pointer-sized
/// words in `__DATA_CONST`.
#[repr(C)]
struct ConstantArray {
    isa: *const Class,
    count: usize,
    objects: *const Id,
}

/// The value one of these holds, as a double and as an integer.
///
/// # Safety
///
/// `receiver` must be an instance of the class the methods below are installed on.
unsafe fn double_of(receiver: Id) -> f64 {
    unsafe { (*(receiver as *const ConstantDouble)).value }
}

unsafe fn float_of(receiver: Id) -> f32 {
    unsafe { (*(receiver as *const ConstantFloat)).value }
}

unsafe fn integer_of(receiver: Id) -> i64 {
    unsafe { (*(receiver as *const ConstantInteger)).value }
}

/// Image-resident objects have no heap allocation and no reference count.
unsafe extern "C" fn immortal_retain(receiver: Id, _sel: Sel) -> Id {
    receiver
}
unsafe extern "C" fn immortal_release(_receiver: Id, _sel: Sel) {}
unsafe extern "C" fn immortal_retain_count(_receiver: Id, _sel: Sel) -> usize {
    usize::MAX
}

/// Build the six accessors a number answers, for one storage shape.
///
/// A macro because the six are the same six each time and the only thing that
/// changes is how the value is read - which is exactly the case a list of
/// hand-written near-copies hides.
macro_rules! accessors {
    ($module:ident, $read:expr, $encoding:expr) => {
        mod $module {
            use super::*;

            unsafe extern "C" fn double_value(receiver: Id, _sel: Sel) -> f64 {
                $read(receiver) as f64
            }
            unsafe extern "C" fn float_value(receiver: Id, _sel: Sel) -> f32 {
                $read(receiver) as f32
            }
            unsafe extern "C" fn long_long_value(receiver: Id, _sel: Sel) -> i64 {
                $read(receiver) as i64
            }
            unsafe extern "C" fn int_value(receiver: Id, _sel: Sel) -> i32 {
                $read(receiver) as i32
            }
            unsafe extern "C" fn bool_value(receiver: Id, _sel: Sel) -> bool {
                $read(receiver) as i64 != 0
            }
            unsafe extern "C" fn obj_c_type(receiver: Id, _sel: Sel) -> *const c_char {
                $encoding(receiver)
            }

            pub(super) fn install(name: &'static std::ffi::CStr, size: usize) {
                let number =
                    objc::class::lookup(c"NSNumber").expect("CoreFoundation registered NSNumber");
                let class = corefoundation::base::register(name, Some(number), size, false);
                methods!(class, {
                    "doubleValue" => double_value, c"d16@0:8";
                    "floatValue" => float_value, c"f16@0:8";
                    "longLongValue" => long_long_value, c"q16@0:8";
                    "integerValue" => long_long_value, c"q16@0:8";
                    "longValue" => long_long_value, c"q16@0:8";
                    "unsignedIntegerValue" => long_long_value, c"Q16@0:8";
                    "intValue" => int_value, c"i16@0:8";
                    "boolValue" => bool_value, c"B16@0:8";
                    "objCType" => obj_c_type, c"*16@0:8";
                    "retain" => immortal_retain, c"@16@0:8";
                    "autorelease" => immortal_retain, c"@16@0:8";
                    "release" => immortal_release, c"v16@0:8";
                    "dealloc" => immortal_release, c"v16@0:8";
                    "retainCount" => immortal_retain_count, c"Q16@0:8"
                });
            }
        }
    };
}

fn fixed(encoding: &'static std::ffi::CStr) -> impl Fn(Id) -> *const c_char {
    move |_| encoding.as_ptr()
}

accessors!(doubles, |r| unsafe { double_of(r) }, fixed(c"d"));
accessors!(floats, |r| unsafe { float_of(r) }, fixed(c"f"));
accessors!(integers, |r| unsafe { integer_of(r) }, |r: Id| {
    // The integer form carries its own, because `@(5)` and `@(5L)` are
    // different widths and a caller switching on `-objCType` has to see which.
    // SAFETY: an `NSConstantIntegerNumber`.
    unsafe { (*(r as *const ConstantInteger)).encoding }
});

mod dictionary {
    use super::*;

    #[repr(C)]
    struct FastEnumerationState {
        state: usize,
        items_ptr: *mut Id,
        mutations_ptr: *mut usize,
        extra: [usize; 5],
    }

    static IMMUTABLE_MUTATION: usize = 0;

    /// # Safety
    ///
    /// `receiver` is a live `NSConstantDictionary`.
    unsafe fn slices<'a>(receiver: Id) -> (&'a [Id], &'a [Id]) {
        let dict = unsafe { &*(receiver as *const ConstantDictionary) };
        if dict.count == 0 || dict.keys.is_null() || dict.objects.is_null() {
            return (&[], &[]);
        }
        unsafe {
            (
                std::slice::from_raw_parts(dict.keys, dict.count),
                std::slice::from_raw_parts(dict.objects, dict.count),
            )
        }
    }

    unsafe fn keys_equal(a: Id, b: Id) -> bool {
        if a == b {
            return true;
        }
        if a.is_null() || b.is_null() {
            return false;
        }
        // SAFETY: `-isEqual:` is `BOOL (id, SEL, id)` on every `NSObject`.
        let eq: unsafe extern "C" fn(Id, Sel, Id) -> bool =
            unsafe { std::mem::transmute(objc::msg::entry()) };
        unsafe { eq(a, objc::sel::get("isEqual:"), b) }
    }

    unsafe extern "C" fn count(receiver: Id, _sel: Sel) -> usize {
        unsafe { slices(receiver).0.len() }
    }

    unsafe extern "C" fn object_for_key(receiver: Id, _sel: Sel, key: Id) -> Id {
        if key.is_null() {
            return std::ptr::null_mut();
        }
        let (keys, objects) = unsafe { slices(receiver) };
        for (&k, &v) in keys.iter().zip(objects) {
            if unsafe { keys_equal(k, key) } {
                return v;
            }
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn all_keys(receiver: Id, _sel: Sel) -> Id {
        let (keys, _) = unsafe { slices(receiver) };
        let values: Vec<CFTypeRef> = keys.iter().map(|&k| k as CFTypeRef).collect();
        let arr = collections::new_array(&values, Policy::from_type_callbacks(), false);
        unsafe { api::CFAutorelease(arr) as Id }
    }

    unsafe extern "C" fn all_values(receiver: Id, _sel: Sel) -> Id {
        let (_, objects) = unsafe { slices(receiver) };
        let values: Vec<CFTypeRef> = objects.iter().map(|&v| v as CFTypeRef).collect();
        let arr = collections::new_array(&values, Policy::from_type_callbacks(), false);
        unsafe { api::CFAutorelease(arr) as Id }
    }

    unsafe extern "C" fn key_enumerator(receiver: Id, sel: Sel) -> Id {
        let keys = unsafe { all_keys(receiver, sel) };
        let send: unsafe extern "C" fn(Id, Sel) -> Id =
            unsafe { std::mem::transmute(objc::msg::entry()) };
        unsafe { send(keys, objc::sel::get("objectEnumerator")) }
    }

    unsafe extern "C" fn object_enumerator(receiver: Id, sel: Sel) -> Id {
        let vals = unsafe { all_values(receiver, sel) };
        let send: unsafe extern "C" fn(Id, Sel) -> Id =
            unsafe { std::mem::transmute(objc::msg::entry()) };
        unsafe { send(vals, objc::sel::get("objectEnumerator")) }
    }

    unsafe extern "C" fn enumerate_keys_and_objects(receiver: Id, _sel: Sel, block: Id) {
        let Some(invoke) = (unsafe { objc::block::invoke(block) }) else {
            return;
        };
        let call: unsafe extern "C" fn(Id, Id, Id, *mut bool) =
            unsafe { std::mem::transmute(invoke) };
        let (keys, objects) = unsafe { slices(receiver) };
        let mut stop = false;
        for (&k, &v) in keys.iter().zip(objects) {
            unsafe { call(block, k, v, &mut stop) };
            if stop {
                break;
            }
        }
    }

    unsafe extern "C" fn enumerate_with_options(
        receiver: Id,
        sel: Sel,
        _options: usize,
        block: Id,
    ) {
        unsafe { enumerate_keys_and_objects(receiver, sel, block) };
    }

    unsafe extern "C" fn count_by_enumerating(
        receiver: Id,
        _sel: Sel,
        state: *mut FastEnumerationState,
        buffer: *mut Id,
        len: usize,
    ) -> usize {
        if state.is_null() || len == 0 {
            return 0;
        }
        let (keys, _) = unsafe { slices(receiver) };
        let st = unsafe { &mut *state };
        if st.state >= keys.len() {
            return 0;
        }
        let take = (keys.len() - st.state).min(len);
        if !buffer.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(keys[st.state..].as_ptr(), buffer, take);
            }
            st.items_ptr = buffer;
        } else {
            st.items_ptr = keys[st.state..].as_ptr() as *mut Id;
        }
        st.mutations_ptr = &raw const IMMUTABLE_MUTATION as *mut usize;
        st.state += take;
        take
    }

    unsafe extern "C" fn copy(receiver: Id, _sel: Sel) -> Id {
        receiver
    }

    unsafe extern "C" fn copy_with_zone(receiver: Id, _sel: Sel, _zone: *mut c_void) -> Id {
        receiver
    }

    unsafe extern "C" fn mutable_copy(receiver: Id, _sel: Sel) -> Id {
        let (keys, objects) = unsafe { slices(receiver) };
        let pairs: Vec<(CFTypeRef, CFTypeRef)> = keys
            .iter()
            .zip(objects)
            .map(|(&k, &v)| (k as CFTypeRef, v as CFTypeRef))
            .collect();
        collections::new_dictionary(
            &pairs,
            Policy::from_key_callbacks(),
            Policy::from_type_callbacks(),
            true,
        ) as Id
    }

    unsafe extern "C" fn mutable_copy_with_zone(
        receiver: Id,
        sel: Sel,
        _zone: *mut c_void,
    ) -> Id {
        unsafe { mutable_copy(receiver, sel) }
    }

    unsafe extern "C" fn is_equal_to_dictionary(receiver: Id, _sel: Sel, other: Id) -> bool {
        if receiver == other {
            return true;
        }
        let Some(other_pairs) = (unsafe { crate::pairs_of(other) }) else {
            return false;
        };
        let (keys, objects) = unsafe { slices(receiver) };
        if keys.len() != other_pairs.len() {
            return false;
        }
        let lookup: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            unsafe { std::mem::transmute(objc::msg::entry()) };
        let sel = objc::sel::get("objectForKey:");
        for (&k, &v) in keys.iter().zip(objects) {
            let ov = unsafe { lookup(other, sel, k) };
            if ov.is_null() || !unsafe { keys_equal(v, ov) } {
                return false;
            }
        }
        true
    }

    pub(super) fn install() {
        let base = objc::class::lookup(c"NSDictionary")
            .expect("CoreFoundation registered NSDictionary");
        let class = corefoundation::base::register(
            c"NSConstantDictionary",
            Some(base),
            size_of::<ConstantDictionary>(),
            false,
        );
        methods!(class, {
            "count" => count, c"Q16@0:8";
            "objectForKey:" => object_for_key, c"@24@0:8@16";
            "objectForKeyedSubscript:" => object_for_key, c"@24@0:8@16";
            "allKeys" => all_keys, c"@16@0:8";
            "allValues" => all_values, c"@16@0:8";
            "keyEnumerator" => key_enumerator, c"@16@0:8";
            "objectEnumerator" => object_enumerator, c"@16@0:8";
            "enumerateKeysAndObjectsUsingBlock:" => enumerate_keys_and_objects, c"v24@0:8@?16";
            "enumerateKeysAndObjectsWithOptions:usingBlock:" => enumerate_with_options,
                c"v32@0:8Q16@?24";
            "countByEnumeratingWithState:objects:count:" => count_by_enumerating,
                c"Q40@0:8^{?=Q^@^Q[5Q]}16^@24Q32";
            "isEqual:" => is_equal_to_dictionary, c"B24@0:8@16";
            "isEqualToDictionary:" => is_equal_to_dictionary, c"B24@0:8@16";
            "copy" => copy, c"@16@0:8";
            "copyWithZone:" => copy_with_zone, c"@24@0:8^v16";
            "mutableCopy" => mutable_copy, c"@16@0:8";
            "mutableCopyWithZone:" => mutable_copy_with_zone, c"@24@0:8^v16";
            "retain" => immortal_retain, c"@16@0:8";
            "autorelease" => immortal_retain, c"@16@0:8";
            "release" => immortal_release, c"v16@0:8";
            "dealloc" => immortal_release, c"v16@0:8";
            "retainCount" => immortal_retain_count, c"Q16@0:8";
        });
    }
}

mod array {
    use super::*;

    /// # Safety
    ///
    /// `receiver` is a live `NSConstantArray`.
    unsafe fn slice<'a>(receiver: Id) -> &'a [Id] {
        let arr = unsafe { &*(receiver as *const ConstantArray) };
        if arr.count == 0 || arr.objects.is_null() {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(arr.objects, arr.count) }
    }

    unsafe extern "C" fn count(receiver: Id, _sel: Sel) -> usize {
        unsafe { slice(receiver).len() }
    }

    unsafe extern "C" fn object_at_index(receiver: Id, _sel: Sel, index: usize) -> Id {
        let items = unsafe { slice(receiver) };
        match items.get(index) {
            Some(&v) => v,
            None => objc::fail!(
                "-[NSConstantArray objectAtIndex:]: index {index} beyond bounds {}",
                items.len()
            ),
        }
    }

    unsafe extern "C" fn copy(receiver: Id, _sel: Sel) -> Id {
        receiver
    }

    unsafe extern "C" fn copy_with_zone(receiver: Id, _sel: Sel, _zone: *mut c_void) -> Id {
        receiver
    }

    unsafe extern "C" fn mutable_copy(receiver: Id, _sel: Sel) -> Id {
        let items: Vec<CFTypeRef> = unsafe { slice(receiver) }
            .iter()
            .map(|&v| v as CFTypeRef)
            .collect();
        collections::new_array(&items, Policy::from_type_callbacks(), true) as Id
    }

    unsafe extern "C" fn mutable_copy_with_zone(
        receiver: Id,
        sel: Sel,
        _zone: *mut c_void,
    ) -> Id {
        unsafe { mutable_copy(receiver, sel) }
    }

    pub(super) fn install() {
        let base = objc::class::lookup(c"NSArray").expect("CoreFoundation registered NSArray");
        let class = corefoundation::base::register(
            c"NSConstantArray",
            Some(base),
            size_of::<ConstantArray>(),
            false,
        );
        methods!(class, {
            "count" => count, c"Q16@0:8";
            "objectAtIndex:" => object_at_index, c"@24@0:8Q16";
            "objectAtIndexedSubscript:" => object_at_index, c"@24@0:8Q16";
            "copy" => copy, c"@16@0:8";
            "copyWithZone:" => copy_with_zone, c"@24@0:8^v16";
            "mutableCopy" => mutable_copy, c"@16@0:8";
            "mutableCopyWithZone:" => mutable_copy_with_zone, c"@24@0:8^v16";
            "retain" => immortal_retain, c"@16@0:8";
            "autorelease" => immortal_retain, c"@16@0:8";
            "release" => immortal_release, c"v16@0:8";
            "dealloc" => immortal_release, c"v16@0:8";
            "retainCount" => immortal_retain_count, c"Q16@0:8";
        });
    }
}

/// Every class this module owns.
pub const CLASSES: &[&str] = &[
    "NSConstantDoubleNumber",
    "NSConstantFloatNumber",
    "NSConstantIntegerNumber",
    "NSConstantDictionary",
    "NSConstantArray",
];

pub(crate) fn install() {
    doubles::install(c"NSConstantDoubleNumber", size_of::<ConstantDouble>());
    floats::install(c"NSConstantFloatNumber", size_of::<ConstantFloat>());
    integers::install(c"NSConstantIntegerNumber", size_of::<ConstantInteger>());
    dictionary::install();
    array::install();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shapes are the compiler's, so the sizes are asserted rather than
    /// chosen: a wrong one reads the value out of the wrong word.
    #[test]
    fn the_layouts_are_the_ones_clang_emits() {
        assert_eq!(size_of::<ConstantDouble>(), 16);
        assert_eq!(size_of::<ConstantFloat>(), 16);
        assert_eq!(size_of::<ConstantInteger>(), 24);
        assert_eq!(size_of::<ConstantDictionary>(), 40);
        assert_eq!(size_of::<ConstantArray>(), 24);
        assert_eq!(std::mem::offset_of!(ConstantDouble, value), 8);
        assert_eq!(std::mem::offset_of!(ConstantFloat, value), 8);
        // The integer's value is the *third* word: the second is its encoding.
        assert_eq!(std::mem::offset_of!(ConstantInteger, value), 16);
        assert_eq!(std::mem::offset_of!(ConstantDictionary, options), 8);
        assert_eq!(std::mem::offset_of!(ConstantDictionary, count), 16);
        assert_eq!(std::mem::offset_of!(ConstantDictionary, keys), 24);
        assert_eq!(std::mem::offset_of!(ConstantDictionary, objects), 32);
        assert_eq!(std::mem::offset_of!(ConstantArray, count), 8);
        assert_eq!(std::mem::offset_of!(ConstantArray, objects), 16);
    }

    /// An object laid out as the compiler would lay one out reads back.
    #[test]
    fn a_constant_double_reads_its_second_word() {
        crate::bootstrap();
        let class = objc::class::lookup(c"NSConstantDoubleNumber").expect("registered");
        let literal = ConstantDouble {
            isa: objc::class::ptr(class),
            value: 9.25,
        };
        // SAFETY: exactly the layout the class was registered with.
        unsafe {
            let object = &literal as *const ConstantDouble as Id;
            assert_eq!(double_of(object), 9.25);
            assert_eq!(crate::real_of(object), Some(9.25));
            assert_eq!(crate::number_of(object), Some(9));
        }
    }

    #[test]
    fn constant_dictionary_and_array_bridge_and_lookup() {
        crate::bootstrap();
        let pool = objc::arc::pool_push();
        let k1 = crate::string::from_str("codec");
        let k2 = crate::string::from_str("profile");
        let v1 = crate::string::from_str("hevc");
        let v2 = crate::string::from_str("main10");
        let keys = [k1, k2];
        let vals = [v1, v2];

        let dict_class = objc::class::lookup(c"NSConstantDictionary").expect("registered");
        let dict = ConstantDictionary {
            isa: objc::class::ptr(dict_class),
            options: 0,
            count: 2,
            keys: keys.as_ptr(),
            objects: vals.as_ptr(),
        };
        let dict_id = &dict as *const ConstantDictionary as Id;

        let arr_class = objc::class::lookup(c"NSConstantArray").expect("registered");
        let arr = ConstantArray {
            isa: objc::class::ptr(arr_class),
            count: 2,
            objects: vals.as_ptr(),
        };
        let arr_id = &arr as *const ConstantArray as Id;

        // SAFETY: valid compile-time-shaped objects and registered selectors.
        unsafe {
            assert_eq!(
                api::CFGetTypeID(dict_id as CFTypeRef),
                api::CFDictionaryGetTypeID()
            );
            assert_eq!(api::CFGetTypeID(arr_id as CFTypeRef), api::CFArrayGetTypeID());

            let count_fn: unsafe extern "C" fn(Id, Sel) -> usize =
                std::mem::transmute(objc::msg::entry());
            let lookup_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                std::mem::transmute(objc::msg::entry());
            let is_ns_dict: unsafe extern "C" fn(Id, Sel) -> i8 =
                std::mem::transmute(objc::msg::entry());

            assert_eq!(count_fn(dict_id, objc::sel::get("count")), 2);
            assert_eq!(is_ns_dict(dict_id, objc::sel::get("isNSDictionary__")), 1);
            let probe = crate::string::from_str("codec");
            assert_eq!(lookup_fn(dict_id, objc::sel::get("objectForKey:"), probe), v1);
            objc::arc::release(probe);

            let pairs = crate::pairs_of(dict_id).expect("pairs_of supports NSConstantDictionary");
            assert_eq!(pairs.len(), 2);

            let mut_copy: Id = {
                let f: unsafe extern "C" fn(Id, Sel) -> Id =
                    std::mem::transmute(objc::msg::entry());
                f(dict_id, objc::sel::get("mutableCopy"))
            };
            assert_eq!(count_fn(mut_copy, objc::sel::get("count")), 2);
            objc::arc::release(mut_copy);

            // CFArrayCreateMutableCopy works on both CFArray and NSConstantArray.
            let mcopy = api::CFArrayCreateMutableCopy(std::ptr::null(), 0, arr_id as CFTypeRef);
            assert!(!mcopy.is_null());
            assert_eq!(api::CFArrayGetCount(mcopy), 2);
            api::CFArrayAppendValue(mcopy, k1 as CFTypeRef);
            assert_eq!(api::CFArrayGetCount(mcopy), 3);
            api::CFRelease(mcopy);
        }

        objc::arc::pool_pop(pool);
        for obj in [k1, k2, v1, v2] {
            objc::arc::release(obj);
        }
    }
}
