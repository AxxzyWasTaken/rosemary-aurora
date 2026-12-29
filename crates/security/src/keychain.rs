#![allow(non_snake_case)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use corefoundation::base::CFTypeRef;
use corefoundation::callbacks::Policy;

/// `OSStatus` values returned by these calls.
type OSStatus = i32;
const SUCCESS: OSStatus = 0;
/// `errSecUnimplemented`.
const UNIMPLEMENTED: OSStatus = -4;
/// `errSecParam`.
const PARAM: OSStatus = -50;
/// `errSecDuplicateItem`.
const DUPLICATE_ITEM: OSStatus = -25299;
/// `errSecItemNotFound`.
const ITEM_NOT_FOUND: OSStatus = -25300;

/// Non-identifying string attributes stored alongside an item's payload.
const EXTRA_ATTRS: &[&str] = &["labl", "pdmn", "icmt", "desc"];

/// The attribute names a query is built from, as their documented string
/// values.
///
/// The values matter and are not the symbol names: `kSecClass` is the string
/// `"class"`, and a caller that builds its query dictionary by hand - or reads
/// one back - uses the string. Published as data as well, because each is a
/// `CFStringRef` **variable**: unbound it binds to zero and the guest's
/// `CFDictionarySetValue` key is address zero.
pub const KEYS: &[(&str, &str)] = &[
    ("_kSecClass", "class"),
    ("_kSecClassGenericPassword", "genp"),
    ("_kSecClassInternetPassword", "inet"),
    ("_kSecAttrService", "svce"),
    ("_kSecAttrAccount", "acct"),
    ("_kSecAttrServer", "srvr"),
    ("_kSecAttrProtocol", "ptcl"),
    ("_kSecAttrProtocolFTPProxy", "ftpx"),
    ("_kSecAttrProtocolHTTPProxy", "htpx"),
    ("_kSecAttrProtocolHTTPSProxy", "htsx"),
    ("_kSecAttrLabel", "labl"),
    ("_kSecAttrAccessible", "pdmn"),
    ("_kSecAttrAccessibleAfterFirstUnlock", "ck"),
    ("_kSecAttrAccessibleWhenUnlocked", "ak"),
    ("_kSecValueData", "v_Data"),
    ("_kSecReturnData", "r_Data"),
    ("_kSecReturnAttributes", "r_Attributes"),
    ("_kSecMatchLimit", "m_Limit"),
    ("_kSecMatchLimitOne", "m_LimitOne"),
    ("_kSecMatchLimitAll", "m_LimitAll"),
    ("_kSecReturnRef", "r_Ref"),
    ("_kSecAttrComment", "icmt"),
    ("_kSecAttrDescription", "desc"),
    ("_kSecKeyAlgorithmRSAEncryptionRaw", "algid:encrypt:RSA:raw"),
    ("_kSecTransformInputAttributeName", "INPUT"),
];

/// Primary key of a stored keychain item.
///
/// Generic passwords are keyed by `(class, service, account)`; internet
/// passwords additionally distinguish `(server, protocol)`. Non-identifying
/// attributes like `labl` stay outside the primary key so a caller does not
/// have to repeat them to find or replace an item.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Identity {
    class: String,
    service: String,
    account: String,
    server: String,
    protocol: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Item {
    data: Vec<u8>,
    attributes: BTreeMap<String, String>,
}

type Store = BTreeMap<Identity, Item>;

static ITEMS: Mutex<Store> = Mutex::new(BTreeMap::new());
static LOADED: std::sync::Once = std::sync::Once::new();

fn items() -> std::sync::MutexGuard<'static, Store> {
    LOADED.call_once(|| {
        *ITEMS.lock().unwrap_or_else(|e| e.into_inner()) = load_from(&store_path());
    });
    ITEMS.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(not(test))]
fn store_path() -> PathBuf {
    foundation::host_home_directory().join("Library/Keychains/rosemary-items.tsv")
}

#[cfg(test)]
static TEST_STORE_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);

#[cfg(test)]
fn store_path() -> PathBuf {
    TEST_STORE_PATH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("rosemary-keychain-test-{}.tsv", std::process::id()))
        })
}

fn load_from(path: &Path) -> Store {
    let Ok(text) = std::fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    deserialize(&text)
}

fn save(items: &Store) {
    save_to(&store_path(), items);
}

fn save_to(path: &Path, items: &Store) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, serialize(items));
}

/// Tab-separated, with escaped text fields and hex-encoded data.
///
/// The first four columns keep the legacy `(class, service, account, hex)`
/// layout; internet-password keys and extra attributes follow in optional
/// trailing columns so existing four-column files load unchanged.
fn serialize(items: &Store) -> String {
    let mut text = String::new();
    for (identity, item) in items {
        text.push_str(&format!(
            "{}\t{}\t{}\t{}",
            escape_field(&identity.class),
            escape_field(&identity.service),
            escape_field(&identity.account),
            to_hex(&item.data),
        ));
        if !identity.server.is_empty()
            || !identity.protocol.is_empty()
            || !item.attributes.is_empty()
        {
            text.push_str(&format!(
                "\t{}\t{}",
                escape_field(&identity.server),
                escape_field(&identity.protocol),
            ));
            for (key, value) in &item.attributes {
                text.push_str(&format!("\t{}={}", escape_field(key), escape_field(value)));
            }
        }
        text.push('\n');
    }
    text
}

fn deserialize(text: &str) -> Store {
    text.lines().filter_map(parse_line).collect()
}

fn parse_line(line: &str) -> Option<(Identity, Item)> {
    let mut fields = line.split('\t');
    let class = unescape_field(fields.next()?)?;
    let service = unescape_field(fields.next()?)?;
    let account = unescape_field(fields.next()?)?;
    let data = from_hex(fields.next()?)?;
    let (server, protocol) = match (fields.next(), fields.next()) {
        (None, None) => (String::new(), String::new()),
        (Some(server), Some(protocol)) => (unescape_field(server)?, unescape_field(protocol)?),
        _ => return None,
    };
    let mut attributes = BTreeMap::new();
    for entry in fields {
        let (key, value) = entry.split_once('=')?;
        let key = unescape_field(key)?;
        let value = unescape_field(value)?;
        attributes.insert(key, value);
    }
    Some((
        Identity {
            class,
            service,
            account,
            server,
            protocol,
        },
        Item { data, attributes },
    ))
}

fn escape_field(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn unescape_field(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next()? {
            '\\' => out.push('\\'),
            't' => out.push('\t'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            _ => return None,
        }
    }
    Some(out)
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn from_hex(text: &str) -> Option<Vec<u8>> {
    let (pairs, remainder) = text.as_bytes().as_chunks::<2>();
    if !remainder.is_empty() {
        return None;
    }
    pairs
        .iter()
        .map(|&[hi, lo]| Some((hex_nibble(hi)? << 4) | hex_nibble(lo)?))
        .collect()
}

/// Raw value at `key` in `query`, or `None` if absent.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn raw_value(query: CFTypeRef, key: &str) -> Option<CFTypeRef> {
    let name = corefoundation::string::from_bytes(key.as_bytes(), false);
    // SAFETY: caller's obligation for `query`; `name` is a live `CFString`.
    let value = unsafe { corefoundation::api::CFDictionaryGetValue(query, name) };
    // SAFETY: a fresh string this call owns.
    unsafe { corefoundation::api::CFRelease(name) };
    (!value.is_null()).then_some(value)
}

/// UTF-8 bytes of a `CFString` or `NSString`, or `None` for any other object.
///
/// # Safety
///
/// `value` must be null or an object this runtime allocated.
unsafe fn string_bytes(value: CFTypeRef) -> Option<Vec<u8>> {
    if let Some(string) = unsafe { corefoundation::string::as_string(value) } {
        return Some(string.utf8());
    }
    let ns_string = objc::class::lookup(c"NSString")?;
    if !unsafe { corefoundation::base::is_kind_of(value, ns_string) } {
        return None;
    }
    Some(unsafe { foundation::string::bytes(value as objc::object::Id) })
}

/// The value at `key` in `query`, as text.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn attribute(query: CFTypeRef, key: &str) -> Option<String> {
    // SAFETY: caller's obligation for `query`.
    let value = unsafe { raw_value(query, key) }?;
    // SAFETY: value is a live object stored in `query`.
    let bytes = unsafe { string_bytes(value) }?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// A boolean query flag (`kCFBooleanTrue` or a non-zero `CFNumber`).
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn bool_flag(query: CFTypeRef, key: &str) -> bool {
    // SAFETY: caller's obligation for `query`.
    let Some(value) = (unsafe { raw_value(query, key) }) else {
        return false;
    };
    // SAFETY: value is a live object stored in `query`.
    match unsafe { corefoundation::collections::number(value) } {
        Some(corefoundation::collections::Number::Integer(n)) => n != 0,
        Some(corefoundation::collections::Number::Float(f)) => f != 0.0,
        None => false,
    }
}

/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn identity_of(query: CFTypeRef) -> Identity {
    Identity {
        class: unsafe { attribute(query, "class") }.unwrap_or_else(|| "genp".to_string()),
        service: unsafe { attribute(query, "svce") }.unwrap_or_default(),
        account: unsafe { attribute(query, "acct") }.unwrap_or_default(),
        server: unsafe { attribute(query, "srvr") }.unwrap_or_default(),
        protocol: unsafe { attribute(query, "ptcl") }.unwrap_or_default(),
    }
}

/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn extra_attributes_of(query: CFTypeRef) -> BTreeMap<String, String> {
    let mut attrs = BTreeMap::new();
    for &key in EXTRA_ATTRS {
        if let Some(value) = unsafe { attribute(query, key) } {
            attrs.insert(key.to_string(), value);
        }
    }
    attrs
}

struct QueryFilter {
    class: String,
    service: Option<String>,
    account: Option<String>,
    server: Option<String>,
    protocol: Option<String>,
    attributes: Vec<(String, String)>,
}

impl QueryFilter {
    /// # Safety
    ///
    /// `query` must be null or a `CFDictionary`.
    unsafe fn from_dict(query: CFTypeRef) -> Self {
        let mut attributes = Vec::new();
        for &key in EXTRA_ATTRS {
            if let Some(value) = unsafe { attribute(query, key) } {
                attributes.push((key.to_string(), value));
            }
        }
        Self {
            class: unsafe { attribute(query, "class") }.unwrap_or_else(|| "genp".to_string()),
            service: unsafe { attribute(query, "svce") },
            account: unsafe { attribute(query, "acct") },
            server: unsafe { attribute(query, "srvr") },
            protocol: unsafe { attribute(query, "ptcl") },
            attributes,
        }
    }

    fn matches(&self, identity: &Identity, item: &Item) -> bool {
        if identity.class != self.class {
            return false;
        }
        if let Some(service) = &self.service
            && identity.service != *service
        {
            return false;
        }
        if let Some(account) = &self.account
            && identity.account != *account
        {
            return false;
        }
        if let Some(server) = &self.server
            && identity.server != *server
        {
            return false;
        }
        if let Some(protocol) = &self.protocol
            && identity.protocol != *protocol
        {
            return false;
        }
        self.attributes
            .iter()
            .all(|(k, v)| item.attributes.get(k) == Some(v))
    }
}

enum MatchLimit {
    One,
    All,
    Count(usize),
}

/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn match_limit(query: CFTypeRef) -> Result<MatchLimit, OSStatus> {
    let Some(value) = (unsafe { raw_value(query, "m_Limit") }) else {
        return Ok(MatchLimit::One);
    };
    if let Some(bytes) = unsafe { string_bytes(value) } {
        return match bytes.as_slice() {
            b"m_LimitOne" => Ok(MatchLimit::One),
            b"m_LimitAll" => Ok(MatchLimit::All),
            _ => Err(PARAM),
        };
    }
    if let Some(corefoundation::collections::Number::Integer(n)) =
        unsafe { corefoundation::collections::number(value) }
    {
        return match n {
            ..=0 => Err(PARAM),
            1 => Ok(MatchLimit::One),
            n => Ok(MatchLimit::Count(n as usize)),
        };
    }
    Err(PARAM)
}

/// The bytes of `kSecValueData` in `query`: `Ok(None)` if absent, `Err(PARAM)`
/// if present with a type other than `CFData` or `CFString`/`NSString`.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn value_data(query: CFTypeRef) -> Result<Option<Vec<u8>>, OSStatus> {
    let Some(value) = (unsafe { raw_value(query, "v_Data") }) else {
        return Ok(None);
    };
    // Type-checked rather than read as bytes blindly: `CFDataGetLength` on a
    // non-`CFData` object reads another type's field as a huge allocation size.
    //
    // SAFETY: caller's obligation; both accessors verify the object's class.
    if let Some(data) = unsafe { corefoundation::collections::data(value) } {
        return Ok(Some(data.clone()));
    }
    if let Some(text) = unsafe { string_bytes(value) } {
        return Ok(Some(text));
    }
    Err(PARAM)
}

fn item_dictionary(identity: &Identity, item: &Item, include_data: bool) -> CFTypeRef {
    let mut pairs: Vec<(CFTypeRef, CFTypeRef)> = Vec::new();
    let mut push_str = |k: &str, v: &str| {
        let key = corefoundation::string::from_bytes(k.as_bytes(), false);
        let val = corefoundation::string::from_bytes(v.as_bytes(), false);
        pairs.push((key, val));
    };

    push_str("class", &identity.class);
    if !identity.service.is_empty() {
        push_str("svce", &identity.service);
    }
    if !identity.account.is_empty() {
        push_str("acct", &identity.account);
    }
    if !identity.server.is_empty() {
        push_str("srvr", &identity.server);
    }
    if !identity.protocol.is_empty() {
        push_str("ptcl", &identity.protocol);
    }
    for (k, v) in &item.attributes {
        push_str(k, v);
    }
    if include_data {
        let key = corefoundation::string::from_bytes(b"v_Data", false);
        let val = corefoundation::collections::new_data(item.data.clone());
        pairs.push((key, val));
    }

    let dict = corefoundation::collections::new_dictionary(
        &pairs,
        Policy::from_key_callbacks(),
        Policy::from_type_callbacks(),
        false,
    );
    for (k, v) in pairs {
        // SAFETY: `new_dictionary` retained its own reference to each object.
        unsafe {
            corefoundation::api::CFRelease(k);
            corefoundation::api::CFRelease(v);
        }
    }
    dict
}

fn format_match(
    identity: &Identity,
    item: &Item,
    return_data: bool,
    return_attributes: bool,
) -> CFTypeRef {
    if return_attributes {
        item_dictionary(identity, item, return_data)
    } else {
        corefoundation::collections::new_data(item.data.clone())
    }
}

/// `OSStatus SecItemAdd(CFDictionaryRef attributes, CFTypeRef *result)`.
///
/// `errSecDuplicateItem` for an identity already stored, which is Apple's
/// answer and the one a caller branches on to decide between `SecItemAdd` and
/// `SecItemUpdate`.
///
/// # Safety
///
/// `attributes` is null or a `CFDictionary`; `result` is null or writable.
pub unsafe extern "C" fn SecItemAdd(attributes: CFTypeRef, result: *mut CFTypeRef) -> OSStatus {
    if !result.is_null() {
        // SAFETY: caller states `result` is writable.
        unsafe { result.write(std::ptr::null()) };
    }
    // SAFETY: caller's obligation for `attributes`.
    if unsafe { corefoundation::collections::dictionary(attributes) }.is_none() {
        return PARAM;
    }
    if !result.is_null() && unsafe { bool_flag(attributes, "r_Ref") } {
        return UNIMPLEMENTED;
    }
    let data = match unsafe { value_data(attributes) } {
        Ok(data) => data,
        Err(status) => return status,
    };
    let has_class = unsafe { attribute(attributes, "class") }.is_some();
    if !has_class && data.is_none() {
        return PARAM;
    }
    let identity = unsafe { identity_of(attributes) };
    let item = Item {
        data: data.unwrap_or_default(),
        attributes: unsafe { extra_attributes_of(attributes) },
    };
    let mut store = items();
    if store.contains_key(&identity) {
        return DUPLICATE_ITEM;
    }
    store.insert(identity.clone(), item.clone());
    save(&store);
    drop(store);

    if !result.is_null() {
        let return_data = unsafe { bool_flag(attributes, "r_Data") };
        let return_attributes = unsafe { bool_flag(attributes, "r_Attributes") };
        if return_data || return_attributes {
            let object = format_match(&identity, &item, return_data, return_attributes);
            // SAFETY: caller owns the returned object.
            unsafe { result.write(object) };
        }
    }
    SUCCESS
}

/// `OSStatus SecItemCopyMatching(CFDictionaryRef query, CFTypeRef *result)`.
///
/// Matches items by the attributes supplied in `query`, honours
/// `kSecMatchLimit` (`kSecMatchLimitOne`, `kSecMatchLimitAll`, or a positive
/// `CFNumber`), and returns `CFData`, a `CFDictionary` of stored attributes, or
/// a `CFArray` of those according to `kSecReturnData` / `kSecReturnAttributes`.
///
/// # Safety
///
/// As [`SecItemAdd`].
pub unsafe extern "C" fn SecItemCopyMatching(query: CFTypeRef, result: *mut CFTypeRef) -> OSStatus {
    if !result.is_null() {
        // SAFETY: caller states `result` is writable.
        unsafe { result.write(std::ptr::null()) };
    }
    // SAFETY: caller's obligation for `query`.
    if unsafe { corefoundation::collections::dictionary(query) }.is_none() {
        return PARAM;
    }
    let limit = match unsafe { match_limit(query) } {
        Ok(limit) => limit,
        Err(status) => return status,
    };
    let return_ref = unsafe { bool_flag(query, "r_Ref") };
    if return_ref && !result.is_null() {
        return UNIMPLEMENTED;
    }
    let return_data = unsafe { bool_flag(query, "r_Data") };
    let return_attributes = unsafe { bool_flag(query, "r_Attributes") };
    let filter = unsafe { QueryFilter::from_dict(query) };

    let store = items();
    let matched: Vec<(Identity, Item)> = store
        .iter()
        .filter(|(id, item)| filter.matches(id, item))
        .map(|(id, item)| (id.clone(), item.clone()))
        .collect();
    drop(store);

    if matched.is_empty() {
        return ITEM_NOT_FOUND;
    }
    if result.is_null() || (!return_data && !return_attributes) {
        return SUCCESS;
    }

    let object = match limit {
        MatchLimit::One => {
            let (id, item) = &matched[0];
            format_match(id, item, return_data, return_attributes)
        }
        MatchLimit::All | MatchLimit::Count(_) => {
            let count = match limit {
                MatchLimit::Count(n) => n,
                _ => matched.len(),
            };
            let values: Vec<CFTypeRef> = matched
                .iter()
                .take(count)
                .map(|(id, item)| format_match(id, item, return_data, return_attributes))
                .collect();
            let array = corefoundation::collections::new_array(
                &values,
                Policy::from_type_callbacks(),
                false,
            );
            for value in values {
                // SAFETY: `new_array` retained its own reference.
                unsafe { corefoundation::api::CFRelease(value) };
            }
            array
        }
    };
    // SAFETY: a `Copy`, so the caller owns what it is handed.
    unsafe { result.write(object) };
    SUCCESS
}

/// `OSStatus SecItemDelete(CFDictionaryRef query)`.
///
/// # Safety
///
/// `query` is null or a `CFDictionary`.
pub unsafe extern "C" fn SecItemDelete(query: CFTypeRef) -> OSStatus {
    // SAFETY: caller's obligation for `query`.
    if unsafe { corefoundation::collections::dictionary(query) }.is_none() {
        return PARAM;
    }
    let filter = unsafe { QueryFilter::from_dict(query) };
    let mut store = items();
    let to_remove: Vec<Identity> = store
        .iter()
        .filter(|(id, item)| filter.matches(id, item))
        .map(|(id, _)| id.clone())
        .collect();
    if to_remove.is_empty() {
        return ITEM_NOT_FOUND;
    }
    for id in to_remove {
        store.remove(&id);
    }
    save(&store);
    SUCCESS
}

/// `OSStatus SecItemUpdate(CFDictionaryRef query, CFDictionaryRef changes)`.
///
/// Updates value data, stored attributes, and/or identifying attributes of
/// matching items atomically, returning `errSecDuplicateItem` if renaming would
/// collide with another item.
///
/// # Safety
///
/// Both are null or `CFDictionary`s.
pub unsafe extern "C" fn SecItemUpdate(query: CFTypeRef, changes: CFTypeRef) -> OSStatus {
    // SAFETY: caller's obligation for `query` and `changes`.
    if unsafe { corefoundation::collections::dictionary(query) }.is_none()
        || unsafe { corefoundation::collections::dictionary(changes) }.is_none()
    {
        return PARAM;
    }
    let new_data = match unsafe { value_data(changes) } {
        Ok(data) => data,
        Err(status) => return status,
    };
    let new_class = unsafe { attribute(changes, "class") };
    let new_service = unsafe { attribute(changes, "svce") };
    let new_account = unsafe { attribute(changes, "acct") };
    let new_server = unsafe { attribute(changes, "srvr") };
    let new_protocol = unsafe { attribute(changes, "ptcl") };
    let new_attrs = unsafe { extra_attributes_of(changes) };

    let filter = unsafe { QueryFilter::from_dict(query) };
    let mut store = items();
    let matched_keys: Vec<Identity> = store
        .iter()
        .filter(|(id, item)| filter.matches(id, item))
        .map(|(id, _)| id.clone())
        .collect();
    if matched_keys.is_empty() {
        return ITEM_NOT_FOUND;
    }
    if let Some(class) = &new_class
        && matched_keys.iter().any(|id| id.class != *class)
    {
        return PARAM;
    }

    let matched_set: BTreeSet<Identity> = matched_keys.iter().cloned().collect();
    let mut updates: Vec<(Identity, Identity, Item)> = Vec::with_capacity(matched_keys.len());
    let mut target_keys: BTreeSet<Identity> = BTreeSet::new();

    for old_id in matched_keys {
        let mut new_id = old_id.clone();
        if let Some(service) = &new_service {
            new_id.service.clone_from(service);
        }
        if let Some(account) = &new_account {
            new_id.account.clone_from(account);
        }
        if let Some(server) = &new_server {
            new_id.server.clone_from(server);
        }
        if let Some(protocol) = &new_protocol {
            new_id.protocol.clone_from(protocol);
        }
        if !target_keys.insert(new_id.clone())
            || (!matched_set.contains(&new_id) && store.contains_key(&new_id))
        {
            return DUPLICATE_ITEM;
        }
        let mut item = store[&old_id].clone();
        if let Some(data) = &new_data {
            item.data.clone_from(data);
        }
        for (k, v) in &new_attrs {
            item.attributes.insert(k.clone(), v.clone());
        }
        updates.push((old_id, new_id, item));
    }

    for (old_id, _, _) in &updates {
        store.remove(old_id);
    }
    for (_, new_id, item) in updates {
        store.insert(new_id, item);
    }
    save(&store);
    SUCCESS
}

exports::exports! {
    functions {
        "SecItemAdd" => SecItemAdd,
        "SecItemCopyMatching" => SecItemCopyMatching,
        "SecItemDelete" => SecItemDelete,
        "SecItemUpdate" => SecItemUpdate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestStore {
        _guard: std::sync::MutexGuard<'static, ()>,
        path: PathBuf,
    }

    impl TestStore {
        fn new() -> Self {
            objc::bootstrap();
            let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rosemary-keychain-unit-{}-{seq}.tsv",
                std::process::id()
            ));
            let _ = std::fs::remove_file(&path);
            *TEST_STORE_PATH.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.clone());
            items().clear();
            Self {
                _guard: guard,
                path,
            }
        }

        fn reload_from_disk(&self) {
            let loaded = load_from(&self.path);
            *items() = loaded;
        }
    }

    impl Drop for TestStore {
        fn drop(&mut self) {
            items().clear();
            let _ = std::fs::remove_file(&self.path);
            *TEST_STORE_PATH.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    enum Val<'a> {
        Str(&'a str),
        Data(&'a [u8]),
        Bool(bool),
        Int(i64),
    }

    fn make_dict(entries: &[(&str, Val<'_>)]) -> CFTypeRef {
        let mut pairs = Vec::with_capacity(entries.len());
        let mut owned = Vec::with_capacity(entries.len() * 2);
        for (k, v) in entries {
            let key = corefoundation::string::from_bytes(k.as_bytes(), false);
            owned.push(key);
            let val = match v {
                Val::Str(s) => {
                    let obj = corefoundation::string::from_bytes(s.as_bytes(), false);
                    owned.push(obj);
                    obj
                }
                Val::Data(bytes) => {
                    let obj = corefoundation::collections::new_data(bytes.to_vec());
                    owned.push(obj);
                    obj
                }
                Val::Bool(b) => corefoundation::collections::boolean(*b),
                Val::Int(n) => {
                    let obj = corefoundation::collections::new_number(
                        corefoundation::collections::Number::Integer(*n),
                    );
                    owned.push(obj);
                    obj
                }
            };
            pairs.push((key, val));
        }
        let dict = corefoundation::collections::new_dictionary(
            &pairs,
            Policy::from_key_callbacks(),
            Policy::from_type_callbacks(),
            false,
        );
        for obj in owned {
            // SAFETY: `new_dictionary` retained its own references.
            unsafe { corefoundation::api::CFRelease(obj) };
        }
        dict
    }

    fn read_data(obj: CFTypeRef) -> Vec<u8> {
        // SAFETY: test inspects a freshly returned `CFData`.
        unsafe { corefoundation::collections::data(obj) }
            .expect("expected CFData")
            .clone()
    }

    fn read_dict_str(dict: CFTypeRef, key: &str) -> Option<String> {
        // SAFETY: test inspects a freshly returned `CFDictionary`.
        unsafe { attribute(dict, key) }
    }

    fn read_dict_data(dict: CFTypeRef, key: &str) -> Option<Vec<u8>> {
        // SAFETY: test inspects a freshly returned `CFDictionary`.
        let val = unsafe { raw_value(dict, key) }?;
        unsafe { corefoundation::collections::data(val) }.cloned()
    }

    #[test]
    fn hex_round_trips_every_byte() {
        let bytes: Vec<u8> = (0..=255u8).collect();
        assert_eq!(from_hex(&to_hex(&bytes)), Some(bytes));
        assert_eq!(from_hex(""), Some(Vec::new()));
        assert_eq!(from_hex("0A1bFf"), Some(vec![0x0a, 0x1b, 0xff]));
    }

    /// Odd-length, non-hex, signed, and non-ASCII values must be rejected cleanly.
    #[test]
    fn a_malformed_value_is_refused_rather_than_half_read() {
        assert_eq!(from_hex("abc"), None);
        assert_eq!(from_hex("zz"), None);
        assert_eq!(from_hex("+1"), None);
        assert_eq!(from_hex("-a"), None);
        assert_eq!(from_hex("€a"), None);
        assert_eq!(from_hex("éé"), None);
    }

    #[test]
    fn persistence_round_trips_special_chars_empty_values_and_legacy_lines() {
        let mut store = Store::new();
        let special_id = Identity {
            class: "inet".to_string(),
            service: "svc\twith\ttabs".to_string(),
            account: "user\nline\r\\end".to_string(),
            server: "proxy\\host\t1.example".to_string(),
            protocol: "htsx".to_string(),
        };
        let mut attrs = BTreeMap::new();
        attrs.insert("labl".to_string(), "Work=Proxy\t#1\n".to_string());
        attrs.insert("icmt".to_string(), String::new());
        store.insert(
            special_id.clone(),
            Item {
                data: b"\0\t\n\r\xff".to_vec(),
                attributes: attrs,
            },
        );
        let empty_id = Identity {
            class: "genp".to_string(),
            service: String::new(),
            account: String::new(),
            server: String::new(),
            protocol: String::new(),
        };
        store.insert(
            empty_id.clone(),
            Item {
                data: Vec::new(),
                attributes: BTreeMap::new(),
            },
        );

        let encoded = serialize(&store);
        let decoded = deserialize(&encoded);
        assert_eq!(decoded, store);

        // Legacy 4-column lines remain loadable alongside malformed lines that are skipped.
        let legacy = "genp\tcom.example.app\talice\t736563726574\n\
                      broken\tonly_two\n\
                      genp\tsvc\tacct\t00\tmissing_protocol\n\
                      genp\tsvc\tacct\tbadhex\n";
        let loaded = deserialize(legacy);
        assert_eq!(loaded.len(), 1);
        let legacy_id = Identity {
            class: "genp".to_string(),
            service: "com.example.app".to_string(),
            account: "alice".to_string(),
            server: String::new(),
            protocol: String::new(),
        };
        assert_eq!(loaded[&legacy_id].data, b"secret");
    }

    #[test]
    fn add_copy_duplicate_and_missing_item_lifecycle() {
        let _store = TestStore::new();
        let item = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("com.example.mail")),
            ("acct", Val::Str("alice")),
            ("labl", Val::Str("Mail Password")),
            ("v_Data", Val::Data(b"s3cr3t")),
        ]);
        let query = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("com.example.mail")),
            ("acct", Val::Str("alice")),
            ("r_Data", Val::Bool(true)),
        ]);
        let missing = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("com.example.mail")),
            ("acct", Val::Str("nobody")),
            ("r_Data", Val::Bool(true)),
        ]);

        // SAFETY: valid CF dictionaries and writable out-parameter owned by this test.
        unsafe {
            assert_eq!(SecItemAdd(item, std::ptr::null_mut()), SUCCESS);
            assert_eq!(SecItemAdd(item, std::ptr::null_mut()), DUPLICATE_ITEM);

            let mut out = 1 as CFTypeRef;
            assert_eq!(SecItemCopyMatching(missing, &mut out), ITEM_NOT_FOUND);
            assert!(out.is_null());

            assert_eq!(SecItemCopyMatching(query, &mut out), SUCCESS);
            assert!(!out.is_null());
            assert_eq!(read_data(out), b"s3cr3t");
            corefoundation::api::CFRelease(out);

            // Existence check without out-parameter.
            assert_eq!(SecItemCopyMatching(query, std::ptr::null_mut()), SUCCESS);
            assert_eq!(
                SecItemCopyMatching(missing, std::ptr::null_mut()),
                ITEM_NOT_FOUND
            );

            assert_eq!(SecItemDelete(missing), ITEM_NOT_FOUND);
            assert_eq!(SecItemDelete(query), SUCCESS);
            assert_eq!(SecItemDelete(query), ITEM_NOT_FOUND);

            for obj in [item, query, missing] {
                corefoundation::api::CFRelease(obj);
            }
        }
    }

    #[test]
    fn null_and_invalid_parameters_return_param_or_unimplemented() {
        let _store = TestStore::new();
        let not_a_dict = corefoundation::string::from_bytes(b"oops", false);
        let bad_data = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("svc")),
            ("acct", Val::Str("alice")),
            ("v_Data", Val::Int(42)),
        ]);
        let empty_dict = make_dict(&[]);
        let bad_limit = make_dict(&[
            ("class", Val::Str("genp")),
            ("m_Limit", Val::Int(0)),
            ("r_Data", Val::Bool(true)),
        ]);
        let ref_query = make_dict(&[("class", Val::Str("genp")), ("r_Ref", Val::Bool(true))]);

        // SAFETY: null, non-dictionary, and valid CF objects owned by this test.
        unsafe {
            let mut out = 1 as CFTypeRef;
            assert_eq!(SecItemAdd(std::ptr::null(), &mut out), PARAM);
            assert!(out.is_null());
            assert_eq!(SecItemAdd(not_a_dict, std::ptr::null_mut()), PARAM);
            assert_eq!(SecItemAdd(bad_data, std::ptr::null_mut()), PARAM);
            assert_eq!(SecItemAdd(empty_dict, std::ptr::null_mut()), PARAM);

            assert_eq!(SecItemCopyMatching(std::ptr::null(), &mut out), PARAM);
            assert_eq!(SecItemCopyMatching(not_a_dict, &mut out), PARAM);
            assert_eq!(SecItemCopyMatching(bad_limit, &mut out), PARAM);
            assert_eq!(SecItemCopyMatching(ref_query, &mut out), UNIMPLEMENTED);

            assert_eq!(SecItemDelete(std::ptr::null()), PARAM);
            assert_eq!(SecItemDelete(not_a_dict), PARAM);

            assert_eq!(SecItemUpdate(std::ptr::null(), empty_dict), PARAM);
            assert_eq!(SecItemUpdate(empty_dict, std::ptr::null()), PARAM);
            assert_eq!(SecItemUpdate(not_a_dict, empty_dict), PARAM);
            assert_eq!(SecItemUpdate(empty_dict, bad_data), PARAM);

            for obj in [not_a_dict, bad_data, empty_dict, bad_limit, ref_query] {
                corefoundation::api::CFRelease(obj);
            }
        }
    }

    #[test]
    fn match_limit_all_and_numeric_limit_return_arrays() {
        let _store = TestStore::new();
        let a1 = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("shared")),
            ("acct", Val::Str("alice")),
            ("labl", Val::Str("Alice")),
            ("v_Data", Val::Data(b"pw-alice")),
        ]);
        let a2 = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("shared")),
            ("acct", Val::Str("bob")),
            ("labl", Val::Str("Bob")),
            ("v_Data", Val::Data(b"pw-bob")),
        ]);
        let a3 = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("shared")),
            ("acct", Val::Str("carol")),
            ("labl", Val::Str("Carol")),
            ("v_Data", Val::Data(b"pw-carol")),
        ]);
        let other = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("unrelated")),
            ("acct", Val::Str("dave")),
            ("v_Data", Val::Data(b"pw-dave")),
        ]);
        let query_all = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("shared")),
            ("m_Limit", Val::Str("m_LimitAll")),
            ("r_Data", Val::Bool(true)),
        ]);
        let query_two = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("shared")),
            ("m_Limit", Val::Int(2)),
            ("r_Attributes", Val::Bool(true)),
            ("r_Data", Val::Bool(true)),
        ]);
        let delete_shared = make_dict(&[("class", Val::Str("genp")), ("svce", Val::Str("shared"))]);

        // SAFETY: valid CF dictionaries owned by this test.
        unsafe {
            for item in [a1, a2, a3, other] {
                assert_eq!(SecItemAdd(item, std::ptr::null_mut()), SUCCESS);
            }

            let mut out = std::ptr::null();
            assert_eq!(SecItemCopyMatching(query_all, &mut out), SUCCESS);
            assert_eq!(
                corefoundation::api::CFGetTypeID(out),
                corefoundation::api::CFArrayGetTypeID()
            );
            assert_eq!(corefoundation::api::CFArrayGetCount(out), 3);
            let got: Vec<Vec<u8>> = (0..3)
                .map(|i| read_data(corefoundation::api::CFArrayGetValueAtIndex(out, i)))
                .collect();
            assert_eq!(
                got,
                vec![
                    b"pw-alice".to_vec(),
                    b"pw-bob".to_vec(),
                    b"pw-carol".to_vec(),
                ]
            );
            corefoundation::api::CFRelease(out);

            let mut out = std::ptr::null();
            assert_eq!(SecItemCopyMatching(query_two, &mut out), SUCCESS);
            assert_eq!(corefoundation::api::CFArrayGetCount(out), 2);
            let first = corefoundation::api::CFArrayGetValueAtIndex(out, 0);
            assert_eq!(read_dict_str(first, "acct").as_deref(), Some("alice"));
            assert_eq!(read_dict_str(first, "labl").as_deref(), Some("Alice"));
            assert_eq!(
                read_dict_data(first, "v_Data").as_deref(),
                Some(b"pw-alice".as_slice())
            );
            corefoundation::api::CFRelease(out);

            // Deleting by service removes all matching items without touching other services.
            assert_eq!(SecItemDelete(delete_shared), SUCCESS);
            assert_eq!(SecItemCopyMatching(query_all, &mut out), ITEM_NOT_FOUND);
            assert!(out.is_null());

            let query_other = make_dict(&[
                ("class", Val::Str("genp")),
                ("svce", Val::Str("unrelated")),
                ("acct", Val::Str("dave")),
                ("r_Data", Val::Bool(true)),
            ]);
            assert_eq!(SecItemCopyMatching(query_other, &mut out), SUCCESS);
            assert_eq!(read_data(out), b"pw-dave");
            corefoundation::api::CFRelease(out);

            for obj in [
                a1,
                a2,
                a3,
                other,
                query_all,
                query_two,
                delete_shared,
                query_other,
            ] {
                corefoundation::api::CFRelease(obj);
            }
        }
    }

    #[test]
    fn internet_passwords_distinguish_server_and_protocol() {
        let store = TestStore::new();
        let https_proxy = make_dict(&[
            ("class", Val::Str("inet")),
            ("srvr", Val::Str("proxy.example.com")),
            ("ptcl", Val::Str("htsx")),
            ("acct", Val::Str("alice")),
            ("v_Data", Val::Data(b"https-token")),
        ]);
        let http_proxy = make_dict(&[
            ("class", Val::Str("inet")),
            ("srvr", Val::Str("proxy.example.com")),
            ("ptcl", Val::Str("htpx")),
            ("acct", Val::Str("alice")),
            ("v_Data", Val::Data(b"http-token")),
        ]);
        let other_server = make_dict(&[
            ("class", Val::Str("inet")),
            ("srvr", Val::Str("backup.example.com")),
            ("ptcl", Val::Str("htsx")),
            ("acct", Val::Str("alice")),
            ("v_Data", Val::Data(b"backup-token")),
        ]);
        let query_https = make_dict(&[
            ("class", Val::Str("inet")),
            ("srvr", Val::Str("proxy.example.com")),
            ("ptcl", Val::Str("htsx")),
            ("acct", Val::Str("alice")),
            ("r_Data", Val::Bool(true)),
            ("r_Attributes", Val::Bool(true)),
        ]);
        let query_server_all = make_dict(&[
            ("class", Val::Str("inet")),
            ("srvr", Val::Str("proxy.example.com")),
            ("m_Limit", Val::Str("m_LimitAll")),
            ("r_Data", Val::Bool(true)),
        ]);

        // SAFETY: valid CF dictionaries owned by this test.
        unsafe {
            assert_eq!(SecItemAdd(https_proxy, std::ptr::null_mut()), SUCCESS);
            assert_eq!(SecItemAdd(http_proxy, std::ptr::null_mut()), SUCCESS);
            assert_eq!(SecItemAdd(other_server, std::ptr::null_mut()), SUCCESS);
            assert_eq!(
                SecItemAdd(https_proxy, std::ptr::null_mut()),
                DUPLICATE_ITEM
            );

            // Verify persistence to disk preserves server and protocol.
            store.reload_from_disk();

            let mut out = std::ptr::null();
            assert_eq!(SecItemCopyMatching(query_https, &mut out), SUCCESS);
            assert_eq!(read_dict_str(out, "class").as_deref(), Some("inet"));
            assert_eq!(
                read_dict_str(out, "srvr").as_deref(),
                Some("proxy.example.com")
            );
            assert_eq!(read_dict_str(out, "ptcl").as_deref(), Some("htsx"));
            assert_eq!(
                read_dict_data(out, "v_Data").as_deref(),
                Some(b"https-token".as_slice())
            );
            corefoundation::api::CFRelease(out);

            let mut out = std::ptr::null();
            assert_eq!(SecItemCopyMatching(query_server_all, &mut out), SUCCESS);
            assert_eq!(corefoundation::api::CFArrayGetCount(out), 2);
            corefoundation::api::CFRelease(out);

            for obj in [
                https_proxy,
                http_proxy,
                other_server,
                query_https,
                query_server_all,
            ] {
                corefoundation::api::CFRelease(obj);
            }
        }
    }

    #[test]
    fn update_changes_data_attributes_and_detects_rename_collisions() {
        let store = TestStore::new();
        let alice = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("app")),
            ("acct", Val::Str("alice")),
            ("labl", Val::Str("Old Label")),
            ("v_Data", Val::Data(b"old-secret")),
        ]);
        let bob = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("app")),
            ("acct", Val::Str("bob")),
            ("v_Data", Val::Data(b"bob-secret")),
        ]);
        let query_alice = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("app")),
            ("acct", Val::Str("alice")),
        ]);
        let update_attr_only = make_dict(&[
            ("labl", Val::Str("New Label")),
            ("icmt", Val::Str("rotated")),
        ]);
        let update_data_only = make_dict(&[("v_Data", Val::Data(b"new-secret"))]);
        let collide_with_bob = make_dict(&[("acct", Val::Str("bob"))]);
        let rename_to_charlie = make_dict(&[("acct", Val::Str("charlie"))]);
        let query_charlie = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("app")),
            ("acct", Val::Str("charlie")),
            ("r_Data", Val::Bool(true)),
            ("r_Attributes", Val::Bool(true)),
        ]);

        // SAFETY: valid CF dictionaries owned by this test.
        unsafe {
            assert_eq!(SecItemAdd(alice, std::ptr::null_mut()), SUCCESS);
            assert_eq!(SecItemAdd(bob, std::ptr::null_mut()), SUCCESS);

            // Attribute-only update preserves existing data.
            assert_eq!(SecItemUpdate(query_alice, update_attr_only), SUCCESS);
            // Data-only update preserves existing attributes.
            assert_eq!(SecItemUpdate(query_alice, update_data_only), SUCCESS);

            // Renaming onto an existing identity fails atomically without losing either item.
            assert_eq!(SecItemUpdate(query_alice, collide_with_bob), DUPLICATE_ITEM);

            // Renaming to a fresh account succeeds and survives disk reload.
            assert_eq!(SecItemUpdate(query_alice, rename_to_charlie), SUCCESS);
            store.reload_from_disk();

            let mut out = std::ptr::null();
            assert_eq!(SecItemCopyMatching(query_alice, &mut out), ITEM_NOT_FOUND);
            assert_eq!(SecItemCopyMatching(query_charlie, &mut out), SUCCESS);
            assert_eq!(read_dict_str(out, "acct").as_deref(), Some("charlie"));
            assert_eq!(read_dict_str(out, "labl").as_deref(), Some("New Label"));
            assert_eq!(read_dict_str(out, "icmt").as_deref(), Some("rotated"));
            assert_eq!(
                read_dict_data(out, "v_Data").as_deref(),
                Some(b"new-secret".as_slice())
            );
            corefoundation::api::CFRelease(out);

            for obj in [
                alice,
                bob,
                query_alice,
                update_attr_only,
                update_data_only,
                collide_with_bob,
                rename_to_charlie,
                query_charlie,
            ] {
                corefoundation::api::CFRelease(obj);
            }
        }
    }

    #[test]
    fn empty_data_and_string_values_and_no_return_flags_behave_accurately() {
        let store = TestStore::new();
        let empty_data_item = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("empty\tsvc")),
            ("acct", Val::Str("line\nbreak")),
            ("v_Data", Val::Data(b"")),
        ]);
        let empty_str_item = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("str-svc")),
            ("acct", Val::Str("empty")),
            ("v_Data", Val::Str("")),
        ]);
        let query_no_return = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("empty\tsvc")),
            ("acct", Val::Str("line\nbreak")),
        ]);
        let query_with_data = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("empty\tsvc")),
            ("acct", Val::Str("line\nbreak")),
            ("r_Data", Val::Bool(true)),
        ]);
        let query_str_item = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("str-svc")),
            ("acct", Val::Str("empty")),
            ("r_Data", Val::Bool(true)),
        ]);

        // SAFETY: valid CF dictionaries owned by this test.
        unsafe {
            let mut add_out = std::ptr::null();
            assert_eq!(SecItemAdd(empty_data_item, &mut add_out), SUCCESS);
            assert!(add_out.is_null());
            assert_eq!(SecItemAdd(empty_str_item, std::ptr::null_mut()), SUCCESS);

            store.reload_from_disk();

            // When no kSecReturn* flag is set, macOS returns SUCCESS with *result = NULL.
            let mut out = 1 as CFTypeRef;
            assert_eq!(SecItemCopyMatching(query_no_return, &mut out), SUCCESS);
            assert!(out.is_null());

            assert_eq!(SecItemCopyMatching(query_with_data, &mut out), SUCCESS);
            assert!(!out.is_null());
            assert!(read_data(out).is_empty());
            corefoundation::api::CFRelease(out);

            assert_eq!(SecItemCopyMatching(query_str_item, &mut out), SUCCESS);
            assert!(!out.is_null());
            assert!(read_data(out).is_empty());
            corefoundation::api::CFRelease(out);

            for obj in [
                empty_data_item,
                empty_str_item,
                query_no_return,
                query_with_data,
                query_str_item,
            ] {
                corefoundation::api::CFRelease(obj);
            }
        }
    }

    #[test]
    fn add_returns_requested_result_and_update_rejects_class_or_batch_collision() {
        let _store = TestStore::new();
        let add_with_return = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("batch")),
            ("acct", Val::Str("first")),
            ("labl", Val::Str("Primary")),
            ("v_Data", Val::Data(b"one")),
            ("r_Data", Val::Bool(true)),
            ("r_Attributes", Val::Bool(true)),
        ]);
        let second = make_dict(&[
            ("class", Val::Str("genp")),
            ("svce", Val::Str("batch")),
            ("acct", Val::Str("second")),
            ("v_Data", Val::Data(b"two")),
        ]);
        let query_batch = make_dict(&[("class", Val::Str("genp")), ("svce", Val::Str("batch"))]);
        let collapse_accounts = make_dict(&[("acct", Val::Str("same"))]);
        let change_class = make_dict(&[("class", Val::Str("inet"))]);
        let query_by_label = make_dict(&[
            ("class", Val::Str("genp")),
            ("labl", Val::Str("Primary")),
            ("r_Data", Val::Bool(true)),
        ]);

        // SAFETY: valid CF dictionaries owned by this test.
        unsafe {
            let mut out = std::ptr::null();
            assert_eq!(SecItemAdd(add_with_return, &mut out), SUCCESS);
            assert!(!out.is_null());
            assert_eq!(read_dict_str(out, "acct").as_deref(), Some("first"));
            assert_eq!(read_dict_str(out, "labl").as_deref(), Some("Primary"));
            assert_eq!(
                read_dict_data(out, "v_Data").as_deref(),
                Some(b"one".as_slice())
            );
            corefoundation::api::CFRelease(out);

            assert_eq!(SecItemAdd(second, std::ptr::null_mut()), SUCCESS);
            assert_eq!(SecItemUpdate(query_batch, change_class), PARAM);
            assert_eq!(
                SecItemUpdate(query_batch, collapse_accounts),
                DUPLICATE_ITEM
            );

            // Filter by non-identifying attribute still finds the unchanged first item.
            let mut out = std::ptr::null();
            assert_eq!(SecItemCopyMatching(query_by_label, &mut out), SUCCESS);
            assert_eq!(read_data(out), b"one");
            corefoundation::api::CFRelease(out);

            for obj in [
                add_with_return,
                second,
                query_batch,
                collapse_accounts,
                change_class,
                query_by_label,
            ] {
                corefoundation::api::CFRelease(obj);
            }
        }
    }
}
