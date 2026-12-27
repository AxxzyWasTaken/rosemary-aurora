//! Minimal SecureTransport (`SSL*`) state-machine surface for callers that link
//! Security's legacy TLS symbols.

#![allow(non_snake_case)]

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};

use corefoundation::base::CFTypeRef;
use objc::class::Class;
use objc::object::Id;

type OSStatus = i32;
type SSLCipherSuite = u16;
type SSLProtocol = i32;
type SSLSessionState = i32;
type SSLSessionOption = i32;

const SUCCESS: OSStatus = 0;
const ERR_SEC_PARAM: OSStatus = -50;
const ERR_SSL_CLOSED_ABORT: OSStatus = -9806;

const SSL_STATE_IDLE: SSLSessionState = 0;
const SSL_STATE_CLOSED: SSLSessionState = 3;
const SSL_STATE_ABORTED: SSLSessionState = 4;

const TLS_PROTOCOL_1_2: SSLProtocol = 8;
const TLS_PROTOCOL_1_3: SSLProtocol = 10;

/// Standard TLS 1.2 / 1.3 cipher suites advertised by `SSLGetEnabledCiphers`.
const DEFAULT_CIPHERS: &[SSLCipherSuite] = &[
    0x1301, // TLS_AES_128_GCM_SHA256
    0x1302, // TLS_AES_256_GCM_SHA384
    0x1303, // TLS_CHACHA20_POLY1305_SHA256
    0xc02f, // TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256
    0xc030, // TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384
    0xc02b, // TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256
    0xc02c, // TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384
];

struct SslContext {
    connection: *const c_void,
    read_fn: *const c_void,
    write_fn: *const c_void,
    peer_domain: Option<String>,
    min_version: SSLProtocol,
    max_version: SSLProtocol,
    state: SSLSessionState,
    options: BTreeMap<SSLSessionOption, bool>,
    ciphers: Vec<SSLCipherSuite>,
    certificates: CFTypeRef,
}

impl Drop for SslContext {
    fn drop(&mut self) {
        if !self.certificates.is_null() {
            // SAFETY: retained in `SSLSetCertificate`.
            unsafe { corefoundation::api::CFRelease(self.certificates) };
        }
    }
}

#[repr(C)]
struct Body {
    isa: *const Class,
    ctx: *mut SslContext,
}

fn class() -> &'static Class {
    static CLASS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let pointer = *CLASS.get_or_init(|| {
        let class =
            corefoundation::base::register(c"__R3SSLContext", None, size_of::<Body>(), true);
        class.replace_method(
            objc::sel::get("dealloc"),
            dealloc as *const c_void,
            c"v16@0:8",
        );
        objc::class::ptr(class) as usize
    });
    // SAFETY: registered above and kept for the process.
    unsafe { objc::class::from_ptr(pointer as *const Class).expect("an SSL context class") }
}

unsafe extern "C" fn dealloc(receiver: Id, _sel: objc::sel::Sel) {
    // SAFETY: `Body` is this class's layout and `ctx` came from `Box::into_raw`.
    unsafe {
        let body = receiver as *mut Body;
        if !(*body).ctx.is_null() {
            drop(Box::from_raw((*body).ctx));
            (*body).ctx = std::ptr::null_mut();
        }
        objc::arc::finalize(receiver);
    }
}

unsafe fn context_mut<'a>(object: CFTypeRef) -> Option<&'a mut SslContext> {
    // SAFETY: `object` is null or a live CF object allocated by this runtime.
    if object.is_null() || !unsafe { corefoundation::base::is_kind_of(object, class()) } {
        return None;
    }
    let ptr = unsafe { (*(object as *const Body)).ctx };
    (!ptr.is_null()).then(|| unsafe { &mut *ptr })
}

/// `SSLContextRef SSLCreateContext(CFAllocatorRef, SSLProtocolSide, SSLConnectionType)`.
pub unsafe extern "C" fn SSLCreateContext(
    _allocator: CFTypeRef,
    _protocol_side: i32,
    _connection_type: i32,
) -> CFTypeRef {
    // SAFETY: `Body` is the registered layout.
    let body = unsafe { corefoundation::base::allocate::<Body>(class()) };
    if body.is_null() {
        return std::ptr::null();
    }
    let ctx = SslContext {
        connection: std::ptr::null(),
        read_fn: std::ptr::null(),
        write_fn: std::ptr::null(),
        peer_domain: None,
        min_version: TLS_PROTOCOL_1_2,
        max_version: TLS_PROTOCOL_1_3,
        state: SSL_STATE_IDLE,
        options: BTreeMap::new(),
        ciphers: DEFAULT_CIPHERS.to_vec(),
        certificates: std::ptr::null(),
    };
    // SAFETY: freshly allocated body.
    unsafe { (*body).ctx = Box::into_raw(Box::new(ctx)) };
    body as CFTypeRef
}

pub unsafe extern "C" fn SSLClose(context: CFTypeRef) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    ctx.state = SSL_STATE_CLOSED;
    SUCCESS
}

pub unsafe extern "C" fn SSLCopyPeerTrust(context: CFTypeRef, trust: *mut CFTypeRef) -> OSStatus {
    if trust.is_null() || unsafe { context_mut(context) }.is_none() {
        return ERR_SEC_PARAM;
    }
    // SAFETY: writable out-parameter.
    unsafe { trust.write(std::ptr::null()) };
    SUCCESS
}

pub unsafe extern "C" fn SSLGetBufferedReadSize(
    context: CFTypeRef,
    buf_size: *mut usize,
) -> OSStatus {
    if buf_size.is_null() || unsafe { context_mut(context) }.is_none() {
        return ERR_SEC_PARAM;
    }
    // SAFETY: writable out-parameter.
    unsafe { buf_size.write(0) };
    SUCCESS
}

pub unsafe extern "C" fn SSLGetConnection(
    context: CFTypeRef,
    connection: *mut *const c_void,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    if connection.is_null() {
        return ERR_SEC_PARAM;
    }
    // SAFETY: writable out-parameter.
    unsafe { connection.write(ctx.connection) };
    SUCCESS
}

pub unsafe extern "C" fn SSLSetConnection(
    context: CFTypeRef,
    connection: *const c_void,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    ctx.connection = connection;
    SUCCESS
}

pub unsafe extern "C" fn SSLGetNumberEnabledCiphers(
    context: CFTypeRef,
    num_ciphers: *mut usize,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    if num_ciphers.is_null() {
        return ERR_SEC_PARAM;
    }
    // SAFETY: writable out-parameter.
    unsafe { num_ciphers.write(ctx.ciphers.len()) };
    SUCCESS
}

pub unsafe extern "C" fn SSLGetEnabledCiphers(
    context: CFTypeRef,
    ciphers: *mut SSLCipherSuite,
    num_ciphers: *mut usize,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    if ciphers.is_null() || num_ciphers.is_null() {
        return ERR_SEC_PARAM;
    }
    // SAFETY: `num_ciphers` holds the caller's capacity.
    let capacity = unsafe { *num_ciphers };
    let count = capacity.min(ctx.ciphers.len());
    // SAFETY: caller sized `ciphers` for at least `capacity` suites.
    unsafe {
        std::ptr::copy_nonoverlapping(ctx.ciphers.as_ptr(), ciphers, count);
        *num_ciphers = count;
    }
    SUCCESS
}

pub unsafe extern "C" fn SSLSetEnabledCiphers(
    context: CFTypeRef,
    ciphers: *const SSLCipherSuite,
    num_ciphers: usize,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    if num_ciphers > 0 && ciphers.is_null() {
        return ERR_SEC_PARAM;
    }
    ctx.ciphers = if num_ciphers == 0 {
        Vec::new()
    } else {
        // SAFETY: caller provided `num_ciphers` readable suites.
        unsafe { std::slice::from_raw_parts(ciphers, num_ciphers) }.to_vec()
    };
    SUCCESS
}

pub unsafe extern "C" fn SSLGetSessionState(
    context: CFTypeRef,
    state: *mut SSLSessionState,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    if state.is_null() {
        return ERR_SEC_PARAM;
    }
    // SAFETY: writable out-parameter.
    unsafe { state.write(ctx.state) };
    SUCCESS
}

pub unsafe extern "C" fn SSLSetIOFuncs(
    context: CFTypeRef,
    read_func: *const c_void,
    write_func: *const c_void,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    ctx.read_fn = read_func;
    ctx.write_fn = write_func;
    SUCCESS
}

pub unsafe extern "C" fn SSLSetPeerDomainName(
    context: CFTypeRef,
    peer_name: *const c_char,
    peer_name_len: usize,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    if peer_name.is_null() || peer_name_len == 0 {
        ctx.peer_domain = None;
        return SUCCESS;
    }
    // SAFETY: caller states `peer_name` has `peer_name_len` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(peer_name.cast::<u8>(), peer_name_len) };
    ctx.peer_domain = Some(String::from_utf8_lossy(bytes).into_owned());
    SUCCESS
}

pub unsafe extern "C" fn SSLSetProtocolVersionMin(
    context: CFTypeRef,
    min_version: SSLProtocol,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    ctx.min_version = min_version;
    SUCCESS
}

pub unsafe extern "C" fn SSLSetProtocolVersionMax(
    context: CFTypeRef,
    max_version: SSLProtocol,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    ctx.max_version = max_version;
    SUCCESS
}

pub unsafe extern "C" fn SSLSetSessionOption(
    context: CFTypeRef,
    option: SSLSessionOption,
    value: u8,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    ctx.options.insert(option, value != 0);
    SUCCESS
}

pub unsafe extern "C" fn SSLSetCertificate(
    context: CFTypeRef,
    cert_refs: CFTypeRef,
) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    if !ctx.certificates.is_null() {
        // SAFETY: previously retained by this context.
        unsafe { corefoundation::api::CFRelease(ctx.certificates) };
    }
    ctx.certificates = if cert_refs.is_null() {
        std::ptr::null()
    } else {
        // SAFETY: live CFArray passed by caller.
        unsafe { corefoundation::api::CFRetain(cert_refs) }
    };
    SUCCESS
}

pub unsafe extern "C" fn SSLHandshake(context: CFTypeRef) -> OSStatus {
    let Some(ctx) = (unsafe { context_mut(context) }) else {
        return ERR_SEC_PARAM;
    };
    ctx.state = SSL_STATE_ABORTED;
    ERR_SSL_CLOSED_ABORT
}

pub unsafe extern "C" fn SSLRead(
    context: CFTypeRef,
    _data: *mut c_void,
    _data_length: usize,
    processed: *mut usize,
) -> OSStatus {
    if !processed.is_null() {
        // SAFETY: writable out-parameter.
        unsafe { processed.write(0) };
    }
    if unsafe { context_mut(context) }.is_none() {
        return ERR_SEC_PARAM;
    }
    ERR_SSL_CLOSED_ABORT
}

pub unsafe extern "C" fn SSLWrite(
    context: CFTypeRef,
    _data: *const c_void,
    _data_length: usize,
    processed: *mut usize,
) -> OSStatus {
    if !processed.is_null() {
        // SAFETY: writable out-parameter.
        unsafe { processed.write(0) };
    }
    if unsafe { context_mut(context) }.is_none() {
        return ERR_SEC_PARAM;
    }
    ERR_SSL_CLOSED_ABORT
}

exports::exports! {
    functions {
        "SSLCreateContext" => SSLCreateContext,
        "SSLClose" => SSLClose,
        "SSLCopyPeerTrust" => SSLCopyPeerTrust,
        "SSLGetBufferedReadSize" => SSLGetBufferedReadSize,
        "SSLGetConnection" => SSLGetConnection,
        "SSLGetEnabledCiphers" => SSLGetEnabledCiphers,
        "SSLGetNumberEnabledCiphers" => SSLGetNumberEnabledCiphers,
        "SSLGetSessionState" => SSLGetSessionState,
        "SSLHandshake" => SSLHandshake,
        "SSLRead" => SSLRead,
        "SSLSetCertificate" => SSLSetCertificate,
        "SSLSetConnection" => SSLSetConnection,
        "SSLSetEnabledCiphers" => SSLSetEnabledCiphers,
        "SSLSetIOFuncs" => SSLSetIOFuncs,
        "SSLSetPeerDomainName" => SSLSetPeerDomainName,
        "SSLSetProtocolVersionMax" => SSLSetProtocolVersionMax,
        "SSLSetProtocolVersionMin" => SSLSetProtocolVersionMin,
        "SSLSetSessionOption" => SSLSetSessionOption,
        "SSLWrite" => SSLWrite,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssl_context_lifecycle_and_configuration() {
        unsafe {
            let ctx = SSLCreateContext(std::ptr::null(), 1, 0);
            assert!(!ctx.is_null());

            let mut state = -1;
            assert_eq!(SSLGetSessionState(ctx, &mut state), SUCCESS);
            assert_eq!(state, SSL_STATE_IDLE);

            let token = 0x1234usize as *const c_void;
            assert_eq!(SSLSetConnection(ctx, token), SUCCESS);
            let mut out_conn = std::ptr::null();
            assert_eq!(SSLGetConnection(ctx, &mut out_conn), SUCCESS);
            assert_eq!(out_conn, token);

            let mut count = 0usize;
            assert_eq!(SSLGetNumberEnabledCiphers(ctx, &mut count), SUCCESS);
            assert_eq!(count, DEFAULT_CIPHERS.len());

            let custom = [0x1301u16, 0x1302u16];
            assert_eq!(SSLSetEnabledCiphers(ctx, custom.as_ptr(), custom.len()), SUCCESS);
            let mut readback = [0u16; 4];
            let mut read_len = readback.len();
            assert_eq!(SSLGetEnabledCiphers(ctx, readback.as_mut_ptr(), &mut read_len), SUCCESS);
            assert_eq!(read_len, 2);
            assert_eq!(&readback[..2], &custom);

            assert_eq!(SSLSetPeerDomainName(ctx, c"example.com".as_ptr(), 11), SUCCESS);
            assert_eq!(SSLSetProtocolVersionMin(ctx, TLS_PROTOCOL_1_2), SUCCESS);
            assert_eq!(SSLSetProtocolVersionMax(ctx, TLS_PROTOCOL_1_3), SUCCESS);
            assert_eq!(SSLSetSessionOption(ctx, 0, 1), SUCCESS);

            let mut buffered = 99usize;
            assert_eq!(SSLGetBufferedReadSize(ctx, &mut buffered), SUCCESS);
            assert_eq!(buffered, 0);

            let mut trust = 0x1usize as CFTypeRef;
            assert_eq!(SSLCopyPeerTrust(ctx, &mut trust), SUCCESS);
            assert!(trust.is_null());

            assert_eq!(SSLHandshake(ctx), ERR_SSL_CLOSED_ABORT);
            let mut processed = 42usize;
            assert_eq!(SSLRead(ctx, std::ptr::null_mut(), 0, &mut processed), ERR_SSL_CLOSED_ABORT);
            assert_eq!(processed, 0);
            processed = 42;
            assert_eq!(SSLWrite(ctx, std::ptr::null(), 0, &mut processed), ERR_SSL_CLOSED_ABORT);
            assert_eq!(processed, 0);

            assert_eq!(SSLClose(ctx), SUCCESS);
            assert_eq!(SSLGetSessionState(ctx, &mut state), SUCCESS);
            assert_eq!(state, SSL_STATE_CLOSED);

            corefoundation::api::CFRelease(ctx);
        }
    }
}
