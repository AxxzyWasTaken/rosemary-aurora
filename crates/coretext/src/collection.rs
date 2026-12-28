//! Font collections, and choosing a font for text another font lacks.
//!
//! A collection is the array of descriptors it matches, as a font and a
//! descriptor here are both their attribute dictionary.

use std::collections::HashSet;

use corefoundation::base::CFTypeRef;
use corefoundation::collections;

use crate::{
    CTFontDescriptorCreateMatchingFontDescriptors, face_attributes, face_location, font_size,
    fonts, get, get_string, loaded, make_font, release,
};

/// `CTFontCollectionRef CTFontCollectionCreateFromAvailableFonts(CFDictionaryRef)`.
pub unsafe extern "C" fn CTFontCollectionCreateFromAvailableFonts(
    _options: CFTypeRef,
) -> CFTypeRef {
    let descriptors: Vec<CFTypeRef> = crate::macos_fonts::all_faces()
        .iter()
        .map(|face| face_attributes(face, 0.0))
        .collect();
    let array = collections::new_array(&descriptors, crate::type_policy(), false);
    descriptors.into_iter().for_each(release);
    array
}

fn should_remove_duplicates(options: CFTypeRef) -> bool {
    let val = get(options, "CTFontCollectionRemoveDuplicatesOption");
    if val.is_null() {
        return false;
    }
    // SAFETY: option value is a CFBoolean or CFNumber when provided.
    if unsafe { corefoundation::api::CFGetTypeID(val) == corefoundation::api::CFBooleanGetTypeID() }
    {
        return unsafe { corefoundation::api::CFBooleanGetValue(val) } != 0;
    }
    let mut n = 0i64;
    // SAFETY: CFNumberGetValue checks the object type.
    let ok = unsafe { corefoundation::api::CFNumberGetValue(val, 4, (&mut n as *mut i64).cast()) }
        != 0;
    ok && n != 0
}

/// `CTFontCollectionRef CTFontCollectionCreateWithFontDescriptors(CFArrayRef, CFDictionaryRef)`.
pub unsafe extern "C" fn CTFontCollectionCreateWithFontDescriptors(
    query_descriptors: CFTypeRef,
    options: CFTypeRef,
) -> CFTypeRef {
    let remove_dups = should_remove_duplicates(options);
    let mut matched: Vec<CFTypeRef> = Vec::new();
    let mut seen_loc: HashSet<(String, u32)> = HashSet::new();
    let mut seen_name: HashSet<String> = HashSet::new();

    // SAFETY: null or a live CFArray of CTFontDescriptorRef.
    if let Some(queries) = unsafe { collections::array(query_descriptors) } {
        for &query in &queries.values {
            if query.is_null() {
                continue;
            }
            // SAFETY: `query` is a font descriptor from `query_descriptors`.
            let found = unsafe { CTFontDescriptorCreateMatchingFontDescriptors(query, std::ptr::null()) };
            if found.is_null() {
                continue;
            }
            // SAFETY: `found` is an array just returned above.
            if let Some(arr) = unsafe { collections::array(found) } {
                for &desc in &arr.values {
                    if desc.is_null() {
                        continue;
                    }
                    if remove_dups {
                        if let Some(loc) = face_location(desc) {
                            if !seen_loc.insert(loc) {
                                continue;
                            }
                        } else if let Some(name) = get_string(desc, "CTFontNameAttribute") {
                            if !seen_name.insert(name) {
                                continue;
                            }
                        }
                    }
                    // SAFETY: retain descriptor for our collection.
                    matched.push(unsafe { corefoundation::api::CFRetain(desc) });
                }
            }
            release(found);
        }
    }
    let array = collections::new_array(&matched, crate::type_policy(), false);
    matched.into_iter().for_each(release);
    array
}

/// `CFArrayRef CTFontCollectionCreateMatchingFontDescriptors(CTFontCollectionRef)`:
/// null for an empty collection, as CoreText answers.
pub unsafe extern "C" fn CTFontCollectionCreateMatchingFontDescriptors(
    collection: CFTypeRef,
) -> CFTypeRef {
    // SAFETY: null or an object this runtime allocated.
    match unsafe { collections::array(collection) } {
        Some(array) if !array.values.is_empty() => {
            // SAFETY: an immutable array, shared rather than copied.
            unsafe { corefoundation::api::CFRetain(collection) }
        }
        _ => std::ptr::null(),
    }
}

/// `CFRange`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CFRange {
    pub location: isize,
    pub length: isize,
}

/// `CTFontRef CTFontCreateForString(CTFontRef current, CFStringRef, CFRange)`:
/// `current` if it has a glyph for every character of the range, and
/// otherwise a face of the same size with one for the first it lacks.
pub unsafe extern "C" fn CTFontCreateForString(
    current: CFTypeRef,
    text: CFTypeRef,
    range: CFRange,
) -> CFTypeRef {
    if current.is_null() {
        return std::ptr::null();
    }
    // SAFETY: a string, or something `bytes` answers empty for.
    let utf8 = unsafe { foundation::string::bytes(text as _) };
    let units: Vec<u16> = String::from_utf8_lossy(&utf8).encode_utf16().collect();
    let start = usize::try_from(range.location)
        .unwrap_or(0)
        .min(units.len());
    let end = start
        .saturating_add(usize::try_from(range.length).unwrap_or(0))
        .min(units.len());
    let face = loaded(current);
    let covers = |c: char| {
        face.as_ref()
            .is_some_and(|face| face.face().glyph_index(c).is_some())
    };
    let missing = char::decode_utf16(units[start..end].iter().copied())
        .filter_map(Result::ok)
        .find(|c| !covers(*c));
    let Some(missing) = missing else {
        // SAFETY: a live font, retained for the caller.
        return unsafe { corefoundation::api::CFRetain(current) };
    };
    let family = get_string(current, "CTFontFamilyNameAttribute");
    let current_traits = unsafe { crate::CTFontGetSymbolicTraits(current) };
    let want_bold = current_traits & 0x2 != 0;
    let want_italic = current_traits & 0x1 != 0;
    // The current family's other faces first, then trait-matched faces, then any face at all.
    let mut faces = crate::macos_fonts::all_faces();
    faces.sort_by_key(|face| {
        (
            Some(&face.family) != family.as_ref(),
            face.italic != want_italic,
            (face.weight >= 600) != want_bold,
        )
    });
    let Some(found) = faces.into_iter().find(|face| {
        fonts::load(&face.path, face.index)
            .is_some_and(|loaded| loaded.face().glyph_index(missing).is_some())
    }) else {
        // SAFETY: as above. No face has the character, so `current` is as
        // good as any.
        return unsafe { corefoundation::api::CFRetain(current) };
    };
    let descriptor = face_attributes(&found, font_size(current));
    let font = make_font(descriptor, font_size(current));
    release(descriptor);
    font
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn font_collection_create_with_descriptors_and_deduplicates() {
        foundation::bootstrap();
        unsafe {
            let all = CTFontCollectionCreateFromAvailableFonts(std::ptr::null());
            assert!(!all.is_null());
            let descs = CTFontCollectionCreateMatchingFontDescriptors(all);
            if !descs.is_null() && corefoundation::api::CFArrayGetCount(descs) > 0 {
                let first = corefoundation::api::CFArrayGetValueAtIndex(descs, 0);
                let pair = collections::new_array(
                    &[first, first],
                    corefoundation::callbacks::Policy::from_type_callbacks(),
                    false,
                );
                let dup_key =
                    corefoundation::string::from_bytes(b"CTFontCollectionRemoveDuplicatesOption", false);
                let opts = collections::new_dictionary(
                    &[(dup_key, collections::boolean(true))],
                    corefoundation::callbacks::Policy::from_key_callbacks(),
                    corefoundation::callbacks::Policy::from_type_callbacks(),
                    false,
                );
                let col_keep = CTFontCollectionCreateWithFontDescriptors(pair, std::ptr::null());
                let col_dedup = CTFontCollectionCreateWithFontDescriptors(pair, opts);
                assert!(!col_keep.is_null());
                assert!(!col_dedup.is_null());
                let keep_arr = CTFontCollectionCreateMatchingFontDescriptors(col_keep);
                let dedup_arr = CTFontCollectionCreateMatchingFontDescriptors(col_dedup);
                assert!(corefoundation::api::CFArrayGetCount(keep_arr) >= corefoundation::api::CFArrayGetCount(dedup_arr));
                assert_eq!(corefoundation::api::CFArrayGetCount(dedup_arr), 1);
                for o in [dedup_arr, keep_arr, col_dedup, col_keep, opts, dup_key, pair, descs] {
                    corefoundation::api::CFRelease(o);
                }
            } else if !descs.is_null() {
                corefoundation::api::CFRelease(descs);
            }
            corefoundation::api::CFRelease(all);
        }
    }
}
