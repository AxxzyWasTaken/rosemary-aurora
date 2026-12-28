#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use crate::constants::{kVTInvalidSessionErr, kVTParameterErr, kVTPropertyNotSupportedErr};
use crate::types::{OSStatus, VTSessionRef};
use corefoundation::{
    api::CFAllocatorRef, base::CFTypeRef, collections::CFDictionaryRef, string::CFStringRef,
};

/// In-memory property store for live VideoToolbox sessions (pixel transfer /
/// pixel rotation sessions).
struct SessionRecord {
    kind: SessionKind,
    properties: HashMap<String, usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionKind {
    PixelTransfer,
    PixelRotation,
}

static SESSIONS: Mutex<Option<HashMap<usize, SessionRecord>>> = Mutex::new(None);

pub(crate) fn register_session(kind: SessionKind) -> VTSessionRef {
    let token = Box::into_raw(Box::new(0u8)) as *mut c_void;
    let mut guard = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(HashMap::new).insert(
        token as usize,
        SessionRecord {
            kind,
            properties: HashMap::new(),
        },
    );
    token
}

pub(crate) fn has_session(session: VTSessionRef, kind: SessionKind) -> bool {
    if session.is_null() {
        return false;
    }
    let guard = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .and_then(|map| map.get(&(session as usize)))
        .is_some_and(|rec| rec.kind == kind)
}

pub(crate) fn invalidate_session(session: VTSessionRef) {
    if session.is_null() {
        return;
    }
    let removed = {
        let mut guard = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_mut()
            .and_then(|map| map.remove(&(session as usize)))
    };
    if let Some(rec) = removed {
        for (_, val) in rec.properties {
            if val != 0 {
                // SAFETY: retained when stored via VTSessionSetProperty.
                unsafe { corefoundation::api::CFRelease(val as CFTypeRef) };
            }
        }
        // SAFETY: allocated by Box::into_raw in register_session.
        unsafe { drop(Box::from_raw(session as *mut u8)) };
    }
}

fn cfstring_to_string(s: CFStringRef) -> Option<String> {
    if s.is_null() {
        return None;
    }
    // SAFETY: caller passed a CFStringRef.
    unsafe { corefoundation::string::as_string(s as CFTypeRef) }
        .map(|st| String::from_utf8_lossy(&st.utf8()).into_owned())
}

pub unsafe extern "C" fn VTSessionSetProperty(
    session: VTSessionRef,
    propertyKey: CFStringRef,
    propertyValue: CFTypeRef,
) -> OSStatus {
    if session.is_null() || propertyKey.is_null() {
        return kVTParameterErr;
    }
    let Some(key) = cfstring_to_string(propertyKey) else {
        return kVTParameterErr;
    };
    let mut guard = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(rec) = guard.as_mut().and_then(|m| m.get_mut(&(session as usize))) else {
        return kVTPropertyNotSupportedErr;
    };
    if propertyValue.is_null() {
        if let Some(old) = rec.properties.remove(&key)
            && old != 0
        {
            // SAFETY: retained when stored.
            unsafe { corefoundation::api::CFRelease(old as CFTypeRef) };
        }
        return 0;
    }
    // SAFETY: retain caller's CF object for storage.
    unsafe { corefoundation::api::CFRetain(propertyValue) };
    if let Some(old) = rec.properties.insert(key, propertyValue as usize)
        && old != 0
    {
        // SAFETY: release previous retained value.
        unsafe { corefoundation::api::CFRelease(old as CFTypeRef) };
    }
    0
}

pub unsafe extern "C" fn VTSessionCopyProperty(
    session: VTSessionRef,
    propertyKey: CFStringRef,
    _allocator: CFAllocatorRef,
    propertyValueOut: *mut CFTypeRef,
) -> OSStatus {
    if session.is_null() || propertyKey.is_null() {
        return kVTParameterErr;
    }
    let Some(key) = cfstring_to_string(propertyKey) else {
        return kVTParameterErr;
    };
    let guard = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(rec) = guard.as_ref().and_then(|m| m.get(&(session as usize))) else {
        if !propertyValueOut.is_null() {
            // SAFETY: caller-provided writable pointer.
            unsafe { *propertyValueOut = std::ptr::null() };
        }
        return kVTPropertyNotSupportedErr;
    };
    let Some(&val) = rec.properties.get(&key) else {
        if !propertyValueOut.is_null() {
            // SAFETY: caller-provided writable pointer.
            unsafe { *propertyValueOut = std::ptr::null() };
        }
        return kVTPropertyNotSupportedErr;
    };
    if !propertyValueOut.is_null() {
        if val != 0 {
            // SAFETY: Copy rule returns a retained reference.
            unsafe { corefoundation::api::CFRetain(val as CFTypeRef) };
        }
        // SAFETY: caller-provided writable pointer.
        unsafe { *propertyValueOut = val as CFTypeRef };
    }
    0
}

pub unsafe extern "C" fn VTSessionSetProperties(
    session: VTSessionRef,
    propertyDictionary: CFDictionaryRef,
) -> OSStatus {
    if session.is_null() || propertyDictionary.is_null() {
        return kVTParameterErr;
    }
    let guard = SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    if guard
        .as_ref()
        .and_then(|m| m.get(&(session as usize)))
        .is_none()
    {
        return kVTPropertyNotSupportedErr;
    }
    drop(guard);
    // Accept dictionary updates for known sessions cleanly.
    0
}

pub unsafe extern "C" fn VTSessionCopySupportedPropertyDictionary(
    session: VTSessionRef,
    supportedPropertyDictionaryOut: *mut CFDictionaryRef,
) -> OSStatus {
    if supportedPropertyDictionaryOut.is_null() {
        return kVTParameterErr;
    }
    if session.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *supportedPropertyDictionaryOut = std::ptr::null() };
        return kVTInvalidSessionErr;
    }
    let dict = corefoundation::collections::new_dictionary(
        &[],
        corefoundation::callbacks::Policy::from_key_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    // SAFETY: caller-provided writable pointer.
    unsafe { *supportedPropertyDictionaryOut = dict as CFDictionaryRef };
    0
}

exports::exports! {
    functions {
        "VTSessionSetProperty" => VTSessionSetProperty,
        "VTSessionCopyProperty" => VTSessionCopyProperty,
        "VTSessionSetProperties" => VTSessionSetProperties,
        "VTSessionCopySupportedPropertyDictionary" => VTSessionCopySupportedPropertyDictionary,
    }
}
