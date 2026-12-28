//! macOS desktop notifications (`NSUserNotification` / `NSUserNotificationCenter`
//! and `UserNotifications.framework`) backed by `org.freedesktop.Notifications`
//! over D-Bus.
//!
//! Legacy AppKit/Foundation notifications and modern `UNUserNotificationCenter`
//! requests both map onto a single [`NotificationBackend`] abstraction. In
//! production, [`DbusBackend`] dispatches `Notify` and `CloseNotification` on a
//! dedicated background worker thread so a missing or slow desktop notification
//! daemon never blocks or crashes the guest application. Under unit tests, a
//! no-op default and injectable mock backend keep tests fast and offline.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, mpsc};
use std::time::Duration;

use corefoundation::base::CFTypeRef;
use corefoundation::callbacks::Policy;
use objc::class::Class;
use objc::object::Id;
use objc::sel::Sel;
use zbus::zvariant::Value;

use crate::define::{class_methods, methods};

const NOTIFICATIONS_DEST: &str = "org.freedesktop.Notifications";
const NOTIFICATIONS_PATH: &str = "/org/freedesktop/Notifications";
const NOTIFICATIONS_IFACE: &str = "org.freedesktop.Notifications";

/// Bounded D-Bus method timeout so a stalled daemon never wedges the worker.
const DBUS_METHOD_TIMEOUT: Duration = Duration::from_secs(2);
/// Upper bound on queued notification commands awaiting D-Bus delivery.
const DBUS_QUEUE_CAPACITY: usize = 256;

/// Freedesktop notification urgency levels (`urgency` hint byte).
pub const URGENCY_LOW: u8 = 0;
pub const URGENCY_NORMAL: u8 = 1;
pub const URGENCY_CRITICAL: u8 = 2;

/// Freedesktop `expire_timeout` sentinel meaning "use the server's default".
pub const EXPIRE_TIMEOUT_DEFAULT: i32 = -1;

/// `UNAuthorizationStatus` values from `UserNotifications/UNNotificationSettings.h`.
pub const UN_AUTHORIZATION_STATUS_NOT_DETERMINED: i64 = 0;
pub const UN_AUTHORIZATION_STATUS_DENIED: i64 = 1;
pub const UN_AUTHORIZATION_STATUS_AUTHORIZED: i64 = 2;
pub const UN_AUTHORIZATION_STATUS_PROVISIONAL: i64 = 3;

/// `UNNotificationSetting` values from `UserNotifications/UNNotificationSettings.h`.
pub const UN_NOTIFICATION_SETTING_NOT_SUPPORTED: i64 = 0;
pub const UN_NOTIFICATION_SETTING_DISABLED: i64 = 1;
pub const UN_NOTIFICATION_SETTING_ENABLED: i64 = 2;

/// `UNAlertStyle` values from `UserNotifications/UNNotificationSettings.h`.
pub const UN_ALERT_STYLE_NONE: i64 = 0;
pub const UN_ALERT_STYLE_BANNER: i64 = 1;
pub const UN_ALERT_STYLE_ALERT: i64 = 2;

/// `UNShowPreviewsSetting` values from `UserNotifications/UNNotificationSettings.h`.
pub const UN_SHOW_PREVIEWS_SETTING_ALWAYS: i64 = 0;
pub const UN_SHOW_PREVIEWS_SETTING_WHEN_AUTHENTICATED: i64 = 1;
pub const UN_SHOW_PREVIEWS_SETTING_NEVER: i64 = 2;

/// `UNNotificationInterruptionLevel` values.
pub const UN_INTERRUPTION_LEVEL_PASSIVE: usize = 0;
pub const UN_INTERRUPTION_LEVEL_ACTIVE: usize = 1;
pub const UN_INTERRUPTION_LEVEL_TIME_SENSITIVE: usize = 2;
pub const UN_INTERRUPTION_LEVEL_CRITICAL: usize = 3;

/// `NSUserNotificationActivationTypeNone`.
const NS_ACTIVATION_TYPE_NONE: i64 = 0;

/// `NSUserNotification` classes exported with Foundation's data symbols.
const NS_CLASSES: &[&str] = &["NSUserNotification", "NSUserNotificationCenter"];

/// `UserNotifications.framework` classes exported as their own framework row.
const UN_CLASSES: &[&str] = &[
    "UNUserNotificationCenter",
    "UNNotificationContent",
    "UNMutableNotificationContent",
    "UNNotificationRequest",
    "UNNotificationSettings",
    "UNNotification",
    "UNNotificationSound",
    "UNNotificationTrigger",
    "UNTimeIntervalNotificationTrigger",
    "UNCalendarNotificationTrigger",
    "UNPushNotificationTrigger",
    "UNLocationNotificationTrigger",
    "UNNotificationAction",
    "UNTextInputNotificationAction",
    "UNNotificationCategory",
    "UNNotificationResponse",
];

/// String constants exported by `UserNotifications.framework`.
const UN_STRING_GLOBALS: &[(&str, &str)] = &[
    ("_UNErrorDomain", "UNErrorDomain"),
    (
        "_UNNotificationDefaultActionIdentifier",
        "com.apple.UNNotificationDefaultActionIdentifier",
    ),
    (
        "_UNNotificationDismissActionIdentifier",
        "com.apple.UNNotificationDismissActionIdentifier",
    ),
];

/// Platform-neutral desktop notification payload sent to a [`NotificationBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DesktopNotification {
    pub app_name: String,
    pub replaces_id: u32,
    pub summary: String,
    pub body: String,
    pub desktop_entry: Option<String>,
    pub urgency: u8,
    pub expire_timeout: i32,
}

/// Delivery backend for desktop notifications.
pub trait NotificationBackend: Send + Sync {
    /// Show or update a notification. Returns a non-zero backend ID when
    /// accepted, or `None` when delivery is unavailable.
    fn notify(&self, notification: &DesktopNotification) -> Option<u32>;

    /// Dismiss a previously delivered notification by its backend ID.
    fn close(&self, id: u32);
}

/// Silent no-op backend used as the safe default under `#[cfg(test)]`.
#[cfg(test)]
struct NoopBackend;

#[cfg(test)]
impl NotificationBackend for NoopBackend {
    fn notify(&self, _notification: &DesktopNotification) -> Option<u32> {
        None
    }

    fn close(&self, _id: u32) {}
}

enum DbusEndpoint {
    Session,
    #[cfg(test)]
    Address(String),
}

enum DbusCommand {
    Notify {
        token: u32,
        notification: DesktopNotification,
    },
    Close {
        token: u32,
    },
}

enum WorkerState {
    Uninitialized,
    Active(mpsc::SyncSender<DbusCommand>),
    Unavailable,
}

/// Freedesktop `org.freedesktop.Notifications` backend over the session bus.
///
/// Connects lazily on first use and performs all D-Bus calls on a single FIFO
/// worker thread so a missing, slow, or unresponsive notification daemon never
/// stalls the calling thread. Local monotonic tokens map to real D-Bus IDs
/// inside the worker thread so updates and removals preserve `replaces_id`
/// ordering without synchronous IPC on the UI thread.
pub struct DbusBackend {
    endpoint: DbusEndpoint,
    next_token: AtomicU32,
    worker: Mutex<WorkerState>,
}

impl DbusBackend {
    /// Backend targeting the current D-Bus session bus.
    pub fn session() -> Self {
        Self {
            endpoint: DbusEndpoint::Session,
            next_token: AtomicU32::new(1),
            worker: Mutex::new(WorkerState::Uninitialized),
        }
    }

    /// Backend targeting an explicit D-Bus address (used to test connection
    /// failure degradation without touching the live session bus).
    #[cfg(test)]
    pub(crate) fn for_address(address: impl Into<String>) -> Self {
        Self {
            endpoint: DbusEndpoint::Address(address.into()),
            next_token: AtomicU32::new(1),
            worker: Mutex::new(WorkerState::Uninitialized),
        }
    }

    fn allocate_token(&self) -> u32 {
        loop {
            let token = self.next_token.fetch_add(1, Ordering::Relaxed);
            if token != 0 {
                return token;
            }
        }
    }

    fn connect(&self) -> zbus::Result<zbus::blocking::Connection> {
        let builder = match &self.endpoint {
            DbusEndpoint::Session => zbus::blocking::connection::Builder::session()?,
            #[cfg(test)]
            DbusEndpoint::Address(addr) => {
                zbus::blocking::connection::Builder::address(addr.as_str())?
            }
        };
        builder.method_timeout(DBUS_METHOD_TIMEOUT).build()
    }

    fn sender(&self) -> Option<mpsc::SyncSender<DbusCommand>> {
        let mut state = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        match &*state {
            WorkerState::Active(tx) => return Some(tx.clone()),
            WorkerState::Unavailable => return None,
            WorkerState::Uninitialized => {}
        }
        let connection = match self.connect() {
            Ok(connection) => connection,
            Err(error) => {
                crate::window::trace(format_args!("desktop notifications unavailable: {error}"));
                *state = WorkerState::Unavailable;
                return None;
            }
        };
        let (tx, rx) = mpsc::sync_channel::<DbusCommand>(DBUS_QUEUE_CAPACITY);
        match std::thread::Builder::new()
            .name("desktop notifications".to_string())
            .spawn(move || run_dbus_worker(connection, rx))
        {
            Ok(_) => {
                *state = WorkerState::Active(tx.clone());
                Some(tx)
            }
            Err(error) => {
                crate::window::trace(format_args!(
                    "desktop notification worker failed to start: {error}"
                ));
                *state = WorkerState::Unavailable;
                None
            }
        }
    }
}

impl NotificationBackend for DbusBackend {
    fn notify(&self, notification: &DesktopNotification) -> Option<u32> {
        let tx = self.sender()?;
        let token = match notification.replaces_id {
            0 => self.allocate_token(),
            existing => existing,
        };
        match tx.try_send(DbusCommand::Notify {
            token,
            notification: notification.clone(),
        }) {
            Ok(()) => Some(token),
            Err(mpsc::TrySendError::Full(_)) => {
                crate::window::trace(format_args!(
                    "desktop notification dropped: worker queue is full"
                ));
                None
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                let mut state = self.worker.lock().unwrap_or_else(|e| e.into_inner());
                *state = WorkerState::Unavailable;
                None
            }
        }
    }

    fn close(&self, id: u32) {
        if id == 0 {
            return;
        }
        let tx = {
            let state = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            match &*state {
                WorkerState::Active(tx) => tx.clone(),
                WorkerState::Uninitialized | WorkerState::Unavailable => return,
            }
        };
        if let Err(mpsc::TrySendError::Disconnected(_)) =
            tx.try_send(DbusCommand::Close { token: id })
        {
            let mut state = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            *state = WorkerState::Unavailable;
        }
    }
}

/// Build the Freedesktop `a{sv}` hints dictionary for `notification`.
fn build_dbus_hints(notification: &DesktopNotification) -> HashMap<&'static str, Value<'_>> {
    let mut hints: HashMap<&'static str, Value<'_>> = HashMap::new();
    hints.insert("urgency", Value::U8(notification.urgency));
    if let Some(entry) = notification.desktop_entry.as_deref()
        && !entry.is_empty()
    {
        hints.insert("desktop-entry", Value::from(entry));
    }
    hints
}

fn run_dbus_worker(connection: zbus::blocking::Connection, rx: mpsc::Receiver<DbusCommand>) {
    let mut real_ids: HashMap<u32, u32> = HashMap::new();
    let mut logged_failure = false;

    for command in rx {
        match command {
            DbusCommand::Notify {
                token,
                notification,
            } => {
                let replaces_id = real_ids.get(&token).copied().unwrap_or(0);
                let actions: [&str; 0] = [];
                let hints = build_dbus_hints(&notification);
                let result = connection.call_method(
                    Some(NOTIFICATIONS_DEST),
                    NOTIFICATIONS_PATH,
                    Some(NOTIFICATIONS_IFACE),
                    "Notify",
                    &(
                        notification.app_name.as_str(),
                        replaces_id,
                        "",
                        notification.summary.as_str(),
                        notification.body.as_str(),
                        &actions[..],
                        hints,
                        notification.expire_timeout,
                    ),
                );
                match result.and_then(|reply| reply.body().deserialize::<u32>()) {
                    Ok(dbus_id) => {
                        logged_failure = false;
                        if dbus_id != 0 {
                            real_ids.insert(token, dbus_id);
                        }
                    }
                    Err(error) => {
                        if !logged_failure {
                            crate::window::trace(format_args!(
                                "org.freedesktop.Notifications.Notify failed: {error}"
                            ));
                            logged_failure = true;
                        }
                    }
                }
            }
            DbusCommand::Close { token } => {
                let Some(dbus_id) = real_ids.remove(&token) else {
                    continue;
                };
                let message = zbus::Message::method_call(NOTIFICATIONS_PATH, "CloseNotification")
                    .and_then(|m| m.destination(NOTIFICATIONS_DEST))
                    .and_then(|m| m.interface(NOTIFICATIONS_IFACE))
                    .and_then(|m| m.with_flags(zbus::message::Flags::NoReplyExpected))
                    .and_then(|m| m.build(&(dbus_id,)));
                if let Err(error) = message.and_then(|m| connection.send(&m))
                    && !logged_failure
                {
                    crate::window::trace(format_args!(
                        "org.freedesktop.Notifications.CloseNotification failed: {error}"
                    ));
                    logged_failure = true;
                }
            }
        }
    }
}

fn default_backend() -> Arc<dyn NotificationBackend> {
    #[cfg(test)]
    {
        Arc::new(NoopBackend)
    }
    #[cfg(not(test))]
    {
        Arc::new(DbusBackend::session())
    }
}

static BACKEND: OnceLock<RwLock<Arc<dyn NotificationBackend>>> = OnceLock::new();

fn backend_slot() -> &'static RwLock<Arc<dyn NotificationBackend>> {
    BACKEND.get_or_init(|| RwLock::new(default_backend()))
}

fn current_backend() -> Arc<dyn NotificationBackend> {
    backend_slot()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Replace the active desktop notification backend.
pub fn set_backend(backend: Arc<dyn NotificationBackend>) {
    *backend_slot().write().unwrap_or_else(|e| e.into_inner()) = backend;
}

/// Application name shown by the notification server.
fn app_name() -> String {
    if let Some(name) = foundation::bundle::main()
        .and_then(|b| b.display_name())
        .filter(|s| !s.is_empty())
    {
        return name.to_string();
    }
    if let Ok(name) = crate::metadata::name().to_str()
        && !name.is_empty()
    {
        return name.to_string();
    }
    if let Some(stem) = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .filter(|s| !s.is_empty())
    {
        return stem;
    }
    "Rosemary".to_string()
}

/// Bundle identifier passed as the Freedesktop `desktop-entry` hint when known.
fn desktop_entry() -> Option<String> {
    foundation::bundle::main()
        .and_then(|b| b.identifier())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Combine optional subtitle and body text into a single Freedesktop body string.
fn compose_body(subtitle: &str, body: &str) -> String {
    match (subtitle.is_empty(), body.is_empty()) {
        (true, true) => String::new(),
        (false, true) => subtitle.to_string(),
        (true, false) => body.to_string(),
        (false, false) => format!("{subtitle}\n{body}"),
    }
}

fn urgency_for_interruption_level(level: usize) -> u8 {
    match level {
        UN_INTERRUPTION_LEVEL_PASSIVE => URGENCY_LOW,
        UN_INTERRUPTION_LEVEL_CRITICAL => URGENCY_CRITICAL,
        _ => URGENCY_NORMAL,
    }
}

// ============================================================================
// Shared Objective-C helpers
// ============================================================================

fn class(name: &std::ffi::CStr) -> &'static Class {
    objc::class::lookup(name).expect("notification class declared before use")
}

fn string_of(object: Id) -> String {
    if object.is_null() {
        return String::new();
    }
    // SAFETY: an `NSString` (or another object; `bytes` returns empty if not a string).
    String::from_utf8_lossy(&unsafe { foundation::string::bytes(object) }).into_owned()
}

fn empty_ns_string() -> Id {
    static EMPTY: OnceLock<usize> = OnceLock::new();
    *EMPTY.get_or_init(|| {
        let s = foundation::string::from_str("");
        objc::arc::make_immortal(s);
        s as usize
    }) as Id
}

fn empty_ns_dictionary() -> Id {
    static EMPTY: OnceLock<usize> = OnceLock::new();
    *EMPTY.get_or_init(|| {
        let d = corefoundation::collections::new_dictionary(
            &[],
            Policy::from_type_callbacks(),
            Policy::from_type_callbacks(),
            false,
        ) as Id;
        objc::arc::make_immortal(d);
        d as usize
    }) as Id
}

fn empty_ns_array() -> Id {
    static EMPTY: OnceLock<usize> = OnceLock::new();
    *EMPTY.get_or_init(|| {
        let a =
            corefoundation::collections::new_array(&[], Policy::from_type_callbacks(), false) as Id;
        objc::arc::make_immortal(a);
        a as usize
    }) as Id
}

fn empty_ns_set() -> Id {
    static EMPTY: OnceLock<usize> = OnceLock::new();
    *EMPTY.get_or_init(|| {
        let s = corefoundation::collections::new_set(&[], Policy::from_type_callbacks()) as Id;
        objc::arc::make_immortal(s);
        s as usize
    }) as Id
}

fn autoreleased_array(items: &[Id]) -> Id {
    let values: Vec<CFTypeRef> = items.iter().map(|item| *item as CFTypeRef).collect();
    let array =
        corefoundation::collections::new_array(&values, Policy::from_type_callbacks(), false);
    // SAFETY: a fresh CFArray owned by this function.
    unsafe { corefoundation::api::CFAutorelease(array) as Id }
}

fn now_ns_date_retained() -> Id {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let autoreleased = foundation::timer::date_since_1970(seconds);
    objc::arc::retain(autoreleased)
}

fn copy_or_retain(value: Id) -> Id {
    if value.is_null() {
        return std::ptr::null_mut();
    }
    let sel = objc::sel::get("copyWithZone:");
    // SAFETY: live object; check before invoking `-copy` so a non-copying custom
    // object degrades to retain rather than aborting.
    let implements_copy = unsafe { objc::object::class_of(value) }
        .and_then(|c| c.method(sel))
        .is_some();
    if implements_copy {
        // SAFETY: `-copy` is `id (id, SEL)` and returns an owned object.
        unsafe { objc::msg_send!(value, objc::sel::get("copy"); Id) }
    } else {
        objc::arc::retain(value)
    }
}

fn set_copied(slot: &mut Id, value: Id) {
    let previous = *slot;
    *slot = copy_or_retain(value);
    objc::arc::release(previous);
}

fn strings_from_ns_array(array: Id) -> Vec<String> {
    if array.is_null() {
        return Vec::new();
    }
    // SAFETY: `array` is a live NSArray or nil.
    unsafe { foundation::elements_of(array) }
        .unwrap_or_default()
        .into_iter()
        .map(|item| string_of(item as Id))
        .collect()
}

// ============================================================================
// Legacy API: NSUserNotification & NSUserNotificationCenter
// ============================================================================

#[repr(C)]
struct NsUserNotification {
    isa: *const c_void,
    title: Id,
    subtitle: Id,
    informative_text: Id,
    identifier: Id,
    sound_name: Id,
    user_info: Id,
    delivery_date: Id,
    actual_delivery_date: Id,
    action_button_title: Id,
    other_button_title: Id,
    response_placeholder: Id,
    content_image: Id,
    /// Stored inverted so zero-initialized instances default `hasActionButton`
    /// to YES, matching Apple's `NSUserNotification`.
    no_action_button: u8,
    has_reply_button: u8,
    delivered: u8,
    presented: u8,
}

fn ns_notification_of<'a>(receiver: Id) -> &'a mut NsUserNotification {
    // SAFETY: receiver is an `NSUserNotification` instance of this module.
    unsafe { &mut *(receiver as *mut NsUserNotification) }
}

unsafe extern "C" fn ns_notif_init(receiver: Id, _sel: Sel) -> Id {
    receiver
}

unsafe extern "C" fn ns_notif_dealloc(receiver: Id, _sel: Sel) {
    let n = ns_notification_of(receiver);
    for field in [
        n.title,
        n.subtitle,
        n.informative_text,
        n.identifier,
        n.sound_name,
        n.user_info,
        n.delivery_date,
        n.actual_delivery_date,
        n.action_button_title,
        n.other_button_title,
        n.response_placeholder,
        n.content_image,
    ] {
        objc::arc::release(field);
    }
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn ns_notif_copy_with_zone(receiver: Id, _sel: Sel, _zone: *const c_void) -> Id {
    let src = ns_notification_of(receiver);
    // SAFETY: receiver is a valid instance of `NSUserNotification` or a subclass.
    let cls =
        unsafe { objc::object::class_of(receiver) }.unwrap_or_else(|| class(c"NSUserNotification"));
    let copy = objc::object::create_instance(cls, 0);
    let dst = ns_notification_of(copy);
    dst.title = copy_or_retain(src.title);
    dst.subtitle = copy_or_retain(src.subtitle);
    dst.informative_text = copy_or_retain(src.informative_text);
    dst.identifier = copy_or_retain(src.identifier);
    dst.sound_name = copy_or_retain(src.sound_name);
    dst.user_info = copy_or_retain(src.user_info);
    dst.delivery_date = copy_or_retain(src.delivery_date);
    dst.actual_delivery_date = copy_or_retain(src.actual_delivery_date);
    dst.action_button_title = copy_or_retain(src.action_button_title);
    dst.other_button_title = copy_or_retain(src.other_button_title);
    dst.response_placeholder = copy_or_retain(src.response_placeholder);
    dst.content_image = copy_or_retain(src.content_image);
    dst.no_action_button = src.no_action_button;
    dst.has_reply_button = src.has_reply_button;
    dst.delivered = src.delivered;
    dst.presented = src.presented;
    copy
}

unsafe extern "C" fn ns_notif_title(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).title
}
unsafe extern "C" fn ns_notif_set_title(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).title, value);
}

unsafe extern "C" fn ns_notif_subtitle(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).subtitle
}
unsafe extern "C" fn ns_notif_set_subtitle(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).subtitle, value);
}

unsafe extern "C" fn ns_notif_informative_text(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).informative_text
}
unsafe extern "C" fn ns_notif_set_informative_text(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).informative_text, value);
}

unsafe extern "C" fn ns_notif_identifier(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).identifier
}
unsafe extern "C" fn ns_notif_set_identifier(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).identifier, value);
}

unsafe extern "C" fn ns_notif_sound_name(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).sound_name
}
unsafe extern "C" fn ns_notif_set_sound_name(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).sound_name, value);
}

unsafe extern "C" fn ns_notif_user_info(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).user_info
}
unsafe extern "C" fn ns_notif_set_user_info(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).user_info, value);
}

unsafe extern "C" fn ns_notif_delivery_date(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).delivery_date
}
unsafe extern "C" fn ns_notif_set_delivery_date(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).delivery_date, value);
}

unsafe extern "C" fn ns_notif_actual_delivery_date(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).actual_delivery_date
}

unsafe extern "C" fn ns_notif_delivered(receiver: Id, _sel: Sel) -> u8 {
    ns_notification_of(receiver).delivered
}

unsafe extern "C" fn ns_notif_is_presented(receiver: Id, _sel: Sel) -> u8 {
    ns_notification_of(receiver).presented
}

unsafe extern "C" fn ns_notif_is_remote(_receiver: Id, _sel: Sel) -> u8 {
    0
}

unsafe extern "C" fn ns_notif_activation_type(_receiver: Id, _sel: Sel) -> i64 {
    NS_ACTIVATION_TYPE_NONE
}

unsafe extern "C" fn ns_notif_has_action_button(receiver: Id, _sel: Sel) -> u8 {
    u8::from(ns_notification_of(receiver).no_action_button == 0)
}
unsafe extern "C" fn ns_notif_set_has_action_button(receiver: Id, _sel: Sel, value: u8) {
    ns_notification_of(receiver).no_action_button = u8::from(value == 0);
}

unsafe extern "C" fn ns_notif_action_button_title(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).action_button_title
}
unsafe extern "C" fn ns_notif_set_action_button_title(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).action_button_title, value);
}

unsafe extern "C" fn ns_notif_other_button_title(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).other_button_title
}
unsafe extern "C" fn ns_notif_set_other_button_title(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).other_button_title, value);
}

unsafe extern "C" fn ns_notif_has_reply_button(receiver: Id, _sel: Sel) -> u8 {
    ns_notification_of(receiver).has_reply_button
}
unsafe extern "C" fn ns_notif_set_has_reply_button(receiver: Id, _sel: Sel, value: u8) {
    ns_notification_of(receiver).has_reply_button = u8::from(value != 0);
}

unsafe extern "C" fn ns_notif_response_placeholder(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).response_placeholder
}
unsafe extern "C" fn ns_notif_set_response_placeholder(receiver: Id, _sel: Sel, value: Id) {
    set_copied(
        &mut ns_notification_of(receiver).response_placeholder,
        value,
    );
}

unsafe extern "C" fn ns_notif_content_image(receiver: Id, _sel: Sel) -> Id {
    ns_notification_of(receiver).content_image
}
unsafe extern "C" fn ns_notif_set_content_image(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut ns_notification_of(receiver).content_image, value);
}

struct NsDeliveredEntry {
    /// Retained `NSUserNotification` object pointer.
    object: usize,
    /// Non-empty macOS identifier, when present.
    identifier: Option<String>,
    /// Backend notification ID used for replacement/dismissal.
    backend_id: Option<u32>,
}

struct NsScheduledEntry {
    /// Retained `NSUserNotification` object pointer.
    object: usize,
    /// Non-empty macOS identifier, when present.
    identifier: Option<String>,
}

#[derive(Default)]
struct NsCenterState {
    delegate: usize,
    delivered: Vec<NsDeliveredEntry>,
    scheduled: Vec<NsScheduledEntry>,
}

static NS_CENTER_STATE: Mutex<Option<NsCenterState>> = Mutex::new(None);

fn with_ns_center<R>(f: impl FnOnce(&mut NsCenterState) -> R) -> R {
    let mut guard = NS_CENTER_STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(NsCenterState::default))
}

fn ns_identifier_of(notification: Id) -> Option<String> {
    let id = string_of(ns_notification_of(notification).identifier);
    (!id.is_empty()).then_some(id)
}

fn ns_matches(
    entry_object: usize,
    entry_id: Option<&str>,
    target: Id,
    target_id: Option<&str>,
) -> bool {
    entry_object == target as usize || (target_id.is_some() && entry_id == target_id)
}

fn ns_center_singleton() -> Id {
    static CENTER: OnceLock<usize> = OnceLock::new();
    *CENTER.get_or_init(|| {
        let center = objc::object::create_instance(class(c"NSUserNotificationCenter"), 0);
        objc::arc::make_immortal(center);
        center as usize
    }) as Id
}

unsafe extern "C" fn ns_default_center(_class: Id, _sel: Sel) -> Id {
    ns_center_singleton()
}

unsafe extern "C" fn ns_center_delegate(_receiver: Id, _sel: Sel) -> Id {
    with_ns_center(|state| state.delegate as Id)
}

unsafe extern "C" fn ns_center_set_delegate(_receiver: Id, _sel: Sel, delegate: Id) {
    with_ns_center(|state| state.delegate = delegate as usize);
}

/// Ask `-[delegate userNotificationCenter:shouldPresentNotification:]`,
/// defaulting to YES when there is no delegate or it does not implement it.
unsafe fn ns_delegate_should_present(center: Id, delegate: Id, notification: Id) -> bool {
    if delegate.is_null() {
        return true;
    }
    let sel = objc::sel::get("userNotificationCenter:shouldPresentNotification:");
    let Some(method) = (unsafe { objc::object::class_of(delegate) }).and_then(|c| c.method(sel))
    else {
        return true;
    };
    // SAFETY: `BOOL (id, SEL, NSUserNotificationCenter *, NSUserNotification *)`.
    let reply = unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id, Id) -> u8 =
            std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(delegate, sel, center, notification))
    };
    reply != 0
}

/// Notify `-[delegate userNotificationCenter:didDeliverNotification:]` if implemented.
unsafe fn ns_delegate_did_deliver(center: Id, delegate: Id, notification: Id) {
    if delegate.is_null() {
        return;
    }
    let sel = objc::sel::get("userNotificationCenter:didDeliverNotification:");
    let Some(method) = (unsafe { objc::object::class_of(delegate) }).and_then(|c| c.method(sel))
    else {
        return;
    };
    // SAFETY: `void (id, SEL, NSUserNotificationCenter *, NSUserNotification *)`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id, Id) = std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(delegate, sel, center, notification));
    }
}

unsafe extern "C" fn ns_deliver_notification(receiver: Id, _sel: Sel, notification: Id) {
    if notification.is_null() {
        return;
    }
    let delegate = with_ns_center(|state| state.delegate as Id);
    // SAFETY: `delegate` is null or the caller's live delegate object.
    let should_present = unsafe { ns_delegate_should_present(receiver, delegate, notification) };

    let (title, subtitle, body_text, identifier) = {
        let n = ns_notification_of(notification);
        n.delivered = 1;
        n.presented = u8::from(should_present);
        let now = now_ns_date_retained();
        let prev_date = n.actual_delivery_date;
        n.actual_delivery_date = now;
        objc::arc::release(prev_date);
        (
            string_of(n.title),
            string_of(n.subtitle),
            string_of(n.informative_text),
            ns_identifier_of(notification),
        )
    };

    let (replaces_id, replaced_object) = with_ns_center(|state| {
        if let Some(pos) = state.delivered.iter().position(|entry| {
            ns_matches(
                entry.object,
                entry.identifier.as_deref(),
                notification,
                identifier.as_deref(),
            )
        }) {
            let old = state.delivered.remove(pos);
            let old_obj = old.object as Id;
            if old_obj != notification {
                let old_n = ns_notification_of(old_obj);
                old_n.delivered = 0;
                old_n.presented = 0;
            }
            let retained = objc::arc::retain(notification) as usize;
            state.delivered.push(NsDeliveredEntry {
                object: retained,
                identifier: identifier.clone(),
                backend_id: old.backend_id,
            });
            (old.backend_id.unwrap_or(0), Some(old_obj))
        } else {
            let retained = objc::arc::retain(notification) as usize;
            state.delivered.push(NsDeliveredEntry {
                object: retained,
                identifier: identifier.clone(),
                backend_id: None,
            });
            (0, None)
        }
    });

    if let Some(old) = replaced_object {
        objc::arc::release(old);
    }

    if should_present {
        let payload = DesktopNotification {
            app_name: app_name(),
            replaces_id,
            summary: title,
            body: compose_body(&subtitle, &body_text),
            desktop_entry: desktop_entry(),
            urgency: URGENCY_NORMAL,
            expire_timeout: EXPIRE_TIMEOUT_DEFAULT,
        };
        let backend_id = current_backend().notify(&payload);
        if let Some(id) = backend_id {
            with_ns_center(|state| {
                if let Some(entry) = state.delivered.iter_mut().rev().find(|entry| {
                    ns_matches(
                        entry.object,
                        entry.identifier.as_deref(),
                        notification,
                        identifier.as_deref(),
                    )
                }) {
                    entry.backend_id = Some(id);
                }
            });
        }
    }

    // Re-read delegate in case `shouldPresentNotification:` changed it.
    let delegate = with_ns_center(|state| state.delegate as Id);
    // SAFETY: `delegate` is null or live.
    unsafe { ns_delegate_did_deliver(receiver, delegate, notification) };
}

// FIXME (ACCURACY): future-dated scheduled notifications are recorded in
// `scheduledNotifications` and can be removed, but no background timer fires
// them automatically when `deliveryDate` arrives.
unsafe extern "C" fn ns_schedule_notification(receiver: Id, sel: Sel, notification: Id) {
    if notification.is_null() {
        return;
    }
    let delivery_date = ns_notification_of(notification).delivery_date;
    let is_future = foundation::timer::interval_since_1970(delivery_date).is_some_and(|ts| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        ts > now
    });
    if !is_future {
        // SAFETY: immediate delivery when `deliveryDate` is nil or already reached.
        unsafe { ns_deliver_notification(receiver, sel, notification) };
        return;
    }
    let identifier = ns_identifier_of(notification);
    let replaced = with_ns_center(|state| {
        let old = state
            .scheduled
            .iter()
            .position(|entry| {
                ns_matches(
                    entry.object,
                    entry.identifier.as_deref(),
                    notification,
                    identifier.as_deref(),
                )
            })
            .map(|pos| state.scheduled.remove(pos).object as Id);
        state.scheduled.push(NsScheduledEntry {
            object: objc::arc::retain(notification) as usize,
            identifier,
        });
        old
    });
    if let Some(old) = replaced {
        objc::arc::release(old);
    }
}

unsafe extern "C" fn ns_remove_scheduled_notification(_receiver: Id, _sel: Sel, notification: Id) {
    if notification.is_null() {
        return;
    }
    let identifier = ns_identifier_of(notification);
    let removed = with_ns_center(|state| {
        state
            .scheduled
            .iter()
            .position(|entry| {
                ns_matches(
                    entry.object,
                    entry.identifier.as_deref(),
                    notification,
                    identifier.as_deref(),
                )
            })
            .map(|pos| state.scheduled.remove(pos).object as Id)
    });
    if let Some(object) = removed {
        objc::arc::release(object);
    }
}

unsafe extern "C" fn ns_scheduled_notifications(_receiver: Id, _sel: Sel) -> Id {
    let items: Vec<Id> =
        with_ns_center(|state| state.scheduled.iter().map(|e| e.object as Id).collect());
    autoreleased_array(&items)
}

unsafe extern "C" fn ns_set_scheduled_notifications(_receiver: Id, _sel: Sel, array: Id) {
    // SAFETY: `array` is null or an `NSArray`.
    let incoming: Vec<Id> = unsafe { foundation::elements_of(array) }
        .unwrap_or_default()
        .into_iter()
        .map(|ptr| ptr as Id)
        .filter(|ptr| !ptr.is_null())
        .collect();
    let old: Vec<Id> = with_ns_center(|state| {
        let prev = state
            .scheduled
            .drain(..)
            .map(|entry| entry.object as Id)
            .collect();
        for notification in incoming {
            let identifier = ns_identifier_of(notification);
            state.scheduled.push(NsScheduledEntry {
                object: objc::arc::retain(notification) as usize,
                identifier,
            });
        }
        prev
    });
    for object in old {
        objc::arc::release(object);
    }
}

unsafe extern "C" fn ns_delivered_notifications(_receiver: Id, _sel: Sel) -> Id {
    let items: Vec<Id> =
        with_ns_center(|state| state.delivered.iter().map(|e| e.object as Id).collect());
    autoreleased_array(&items)
}

unsafe extern "C" fn ns_remove_delivered_notification(_receiver: Id, _sel: Sel, notification: Id) {
    if notification.is_null() {
        return;
    }
    let identifier = ns_identifier_of(notification);
    let removed = with_ns_center(|state| {
        state
            .delivered
            .iter()
            .position(|entry| {
                ns_matches(
                    entry.object,
                    entry.identifier.as_deref(),
                    notification,
                    identifier.as_deref(),
                )
            })
            .map(|pos| state.delivered.remove(pos))
    });
    if let Some(entry) = removed {
        let obj = entry.object as Id;
        let n = ns_notification_of(obj);
        n.delivered = 0;
        n.presented = 0;
        if let Some(id) = entry.backend_id {
            current_backend().close(id);
        }
        objc::arc::release(obj);
    }
}

unsafe extern "C" fn ns_remove_all_delivered_notifications(_receiver: Id, _sel: Sel) {
    let removed = with_ns_center(|state| std::mem::take(&mut state.delivered));
    let backend = current_backend();
    for entry in removed {
        let obj = entry.object as Id;
        let n = ns_notification_of(obj);
        n.delivered = 0;
        n.presented = 0;
        if let Some(id) = entry.backend_id {
            backend.close(id);
        }
        objc::arc::release(obj);
    }
}

// ============================================================================
// Modern UserNotifications.framework API
// ============================================================================

#[repr(C)]
struct UnNotificationContent {
    isa: *const c_void,
    title: Id,
    subtitle: Id,
    body: Id,
    badge: Id,
    sound: Id,
    user_info: Id,
    category_identifier: Id,
    thread_identifier: Id,
    attachments: Id,
    target_content_identifier: Id,
    /// Stored as `level + 1` so zero-initialized instances default to
    /// [`UN_INTERRUPTION_LEVEL_ACTIVE`].
    interruption_level_plus_one: usize,
    relevance_score: f64,
}

fn un_content_of<'a>(receiver: Id) -> &'a mut UnNotificationContent {
    // SAFETY: receiver is a `UNNotificationContent` or `UNMutableNotificationContent`.
    unsafe { &mut *(receiver as *mut UnNotificationContent) }
}

fn interruption_level_of(content: &UnNotificationContent) -> usize {
    match content.interruption_level_plus_one {
        0 => UN_INTERRUPTION_LEVEL_ACTIVE,
        n => n - 1,
    }
}

fn clone_un_content(src_id: Id, target_class: &'static Class) -> Id {
    let src = un_content_of(src_id);
    let copy = objc::object::create_instance(target_class, 0);
    let dst = un_content_of(copy);
    dst.title = copy_or_retain(src.title);
    dst.subtitle = copy_or_retain(src.subtitle);
    dst.body = copy_or_retain(src.body);
    dst.badge = copy_or_retain(src.badge);
    dst.sound = copy_or_retain(src.sound);
    dst.user_info = copy_or_retain(src.user_info);
    dst.category_identifier = copy_or_retain(src.category_identifier);
    dst.thread_identifier = copy_or_retain(src.thread_identifier);
    dst.attachments = copy_or_retain(src.attachments);
    dst.target_content_identifier = copy_or_retain(src.target_content_identifier);
    dst.interruption_level_plus_one = src.interruption_level_plus_one;
    dst.relevance_score = src.relevance_score;
    copy
}

unsafe extern "C" fn un_content_dealloc(receiver: Id, _sel: Sel) {
    let c = un_content_of(receiver);
    for field in [
        c.title,
        c.subtitle,
        c.body,
        c.badge,
        c.sound,
        c.user_info,
        c.category_identifier,
        c.thread_identifier,
        c.attachments,
        c.target_content_identifier,
    ] {
        objc::arc::release(field);
    }
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn un_content_copy_with_zone(
    receiver: Id,
    _sel: Sel,
    _zone: *const c_void,
) -> Id {
    // Immutable `UNNotificationContent` copies return self retained; mutable
    // subclass produces an immutable `UNNotificationContent` snapshot.
    let mutable = class(c"UNMutableNotificationContent");
    // SAFETY: receiver is a live content instance.
    if unsafe { corefoundation::base::is_kind_of(receiver as CFTypeRef, mutable) } {
        clone_un_content(receiver, class(c"UNNotificationContent"))
    } else {
        objc::arc::retain(receiver)
    }
}

unsafe extern "C" fn un_content_mutable_copy_with_zone(
    receiver: Id,
    _sel: Sel,
    _zone: *const c_void,
) -> Id {
    clone_un_content(receiver, class(c"UNMutableNotificationContent"))
}

fn nonnull_string(slot: Id) -> Id {
    if slot.is_null() {
        empty_ns_string()
    } else {
        slot
    }
}

unsafe extern "C" fn un_content_title(receiver: Id, _sel: Sel) -> Id {
    nonnull_string(un_content_of(receiver).title)
}
unsafe extern "C" fn un_content_set_title(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).title, value);
}

unsafe extern "C" fn un_content_subtitle(receiver: Id, _sel: Sel) -> Id {
    nonnull_string(un_content_of(receiver).subtitle)
}
unsafe extern "C" fn un_content_set_subtitle(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).subtitle, value);
}

unsafe extern "C" fn un_content_body(receiver: Id, _sel: Sel) -> Id {
    nonnull_string(un_content_of(receiver).body)
}
unsafe extern "C" fn un_content_set_body(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).body, value);
}

unsafe extern "C" fn un_content_badge(receiver: Id, _sel: Sel) -> Id {
    un_content_of(receiver).badge
}
unsafe extern "C" fn un_content_set_badge(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).badge, value);
}

unsafe extern "C" fn un_content_sound(receiver: Id, _sel: Sel) -> Id {
    un_content_of(receiver).sound
}
unsafe extern "C" fn un_content_set_sound(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).sound, value);
}

unsafe extern "C" fn un_content_user_info(receiver: Id, _sel: Sel) -> Id {
    let dict = un_content_of(receiver).user_info;
    if dict.is_null() {
        empty_ns_dictionary()
    } else {
        dict
    }
}
unsafe extern "C" fn un_content_set_user_info(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).user_info, value);
}

unsafe extern "C" fn un_content_category_identifier(receiver: Id, _sel: Sel) -> Id {
    nonnull_string(un_content_of(receiver).category_identifier)
}
unsafe extern "C" fn un_content_set_category_identifier(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).category_identifier, value);
}

unsafe extern "C" fn un_content_thread_identifier(receiver: Id, _sel: Sel) -> Id {
    nonnull_string(un_content_of(receiver).thread_identifier)
}
unsafe extern "C" fn un_content_set_thread_identifier(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).thread_identifier, value);
}

unsafe extern "C" fn un_content_attachments(receiver: Id, _sel: Sel) -> Id {
    let arr = un_content_of(receiver).attachments;
    if arr.is_null() { empty_ns_array() } else { arr }
}
unsafe extern "C" fn un_content_set_attachments(receiver: Id, _sel: Sel, value: Id) {
    set_copied(&mut un_content_of(receiver).attachments, value);
}

unsafe extern "C" fn un_content_target_content_identifier(receiver: Id, _sel: Sel) -> Id {
    un_content_of(receiver).target_content_identifier
}
unsafe extern "C" fn un_content_set_target_content_identifier(receiver: Id, _sel: Sel, value: Id) {
    set_copied(
        &mut un_content_of(receiver).target_content_identifier,
        value,
    );
}

unsafe extern "C" fn un_content_interruption_level(receiver: Id, _sel: Sel) -> usize {
    interruption_level_of(un_content_of(receiver))
}
unsafe extern "C" fn un_content_set_interruption_level(receiver: Id, _sel: Sel, value: usize) {
    un_content_of(receiver).interruption_level_plus_one = value.saturating_add(1);
}

unsafe extern "C" fn un_content_relevance_score(receiver: Id, _sel: Sel) -> f64 {
    un_content_of(receiver).relevance_score
}
unsafe extern "C" fn un_content_set_relevance_score(receiver: Id, _sel: Sel, value: f64) {
    un_content_of(receiver).relevance_score = value;
}

// --- UNNotificationSound ---

unsafe extern "C" fn un_sound_default(_class: Id, _sel: Sel) -> Id {
    static SOUND: OnceLock<usize> = OnceLock::new();
    *SOUND.get_or_init(|| {
        let obj = objc::object::create_instance(class(c"UNNotificationSound"), 0);
        objc::arc::make_immortal(obj);
        obj as usize
    }) as Id
}

unsafe extern "C" fn un_sound_default_critical(_class: Id, _sel: Sel) -> Id {
    static SOUND: OnceLock<usize> = OnceLock::new();
    *SOUND.get_or_init(|| {
        let obj = objc::object::create_instance(class(c"UNNotificationSound"), 0);
        objc::arc::make_immortal(obj);
        obj as usize
    }) as Id
}

unsafe extern "C" fn un_sound_default_critical_volume(class_id: Id, sel: Sel, _volume: f32) -> Id {
    // SAFETY: returns the critical sound singleton.
    unsafe { un_sound_default_critical(class_id, sel) }
}

unsafe extern "C" fn un_sound_named(_class: Id, _sel: Sel, _name: Id) -> Id {
    objc::arc::autorelease(objc::object::create_instance(
        class(c"UNNotificationSound"),
        0,
    ))
}

unsafe extern "C" fn retain_copy_with_zone(receiver: Id, _sel: Sel, _zone: *const c_void) -> Id {
    objc::arc::retain(receiver)
}

// --- UNNotificationTrigger & subclasses ---

#[repr(C)]
struct UnNotificationTrigger {
    isa: *const c_void,
    repeats: u8,
}

#[repr(C)]
struct UnTimeIntervalTrigger {
    base: UnNotificationTrigger,
    time_interval: f64,
}

#[repr(C)]
struct UnCalendarTrigger {
    base: UnNotificationTrigger,
    date_components: Id,
}

unsafe extern "C" fn un_trigger_repeats(receiver: Id, _sel: Sel) -> u8 {
    // SAFETY: receiver is a `UNNotificationTrigger` or subclass.
    unsafe { (*(receiver as *const UnNotificationTrigger)).repeats }
}

unsafe extern "C" fn un_time_interval_trigger(
    cls: Id,
    _sel: Sel,
    interval: f64,
    repeats: u8,
) -> Id {
    // SAFETY: `cls` is `UNTimeIntervalNotificationTrigger` or a subclass.
    let c = unsafe { objc::class::from_ptr(cls as *const Class) }
        .unwrap_or_else(|| class(c"UNTimeIntervalNotificationTrigger"));
    let obj = objc::object::create_instance(c, 0);
    // SAFETY: freshly created `UnTimeIntervalTrigger`.
    let trigger = unsafe { &mut *(obj as *mut UnTimeIntervalTrigger) };
    trigger.base.repeats = u8::from(repeats != 0);
    trigger.time_interval = interval;
    objc::arc::autorelease(obj)
}

unsafe extern "C" fn un_time_interval_trigger_interval(receiver: Id, _sel: Sel) -> f64 {
    // SAFETY: receiver is a `UNTimeIntervalNotificationTrigger`.
    unsafe { (*(receiver as *const UnTimeIntervalTrigger)).time_interval }
}

unsafe extern "C" fn un_time_interval_next_trigger_date(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNTimeIntervalNotificationTrigger`.
    let interval = unsafe { (*(receiver as *const UnTimeIntervalTrigger)).time_interval };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    foundation::timer::date_since_1970(now + interval)
}

unsafe extern "C" fn un_calendar_trigger(cls: Id, _sel: Sel, components: Id, repeats: u8) -> Id {
    // SAFETY: `cls` is `UNCalendarNotificationTrigger` or a subclass.
    let c = unsafe { objc::class::from_ptr(cls as *const Class) }
        .unwrap_or_else(|| class(c"UNCalendarNotificationTrigger"));
    let obj = objc::object::create_instance(c, 0);
    // SAFETY: freshly created `UnCalendarTrigger`.
    let trigger = unsafe { &mut *(obj as *mut UnCalendarTrigger) };
    trigger.base.repeats = u8::from(repeats != 0);
    trigger.date_components = copy_or_retain(components);
    objc::arc::autorelease(obj)
}

unsafe extern "C" fn un_calendar_trigger_components(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNCalendarNotificationTrigger`.
    unsafe { (*(receiver as *const UnCalendarTrigger)).date_components }
}

unsafe extern "C" fn un_calendar_trigger_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: receiver is a `UNCalendarNotificationTrigger`.
    let components = unsafe { (*(receiver as *const UnCalendarTrigger)).date_components };
    objc::arc::release(components);
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn return_nil(_receiver: Id, _sel: Sel) -> Id {
    std::ptr::null_mut()
}

// --- UNNotificationRequest ---

#[repr(C)]
struct UnNotificationRequest {
    isa: *const c_void,
    identifier: Id,
    content: Id,
    trigger: Id,
}

fn un_request_of<'a>(receiver: Id) -> &'a mut UnNotificationRequest {
    // SAFETY: receiver is a `UNNotificationRequest`.
    unsafe { &mut *(receiver as *mut UnNotificationRequest) }
}

unsafe extern "C" fn un_request_with(
    cls: Id,
    _sel: Sel,
    identifier: Id,
    content: Id,
    trigger: Id,
) -> Id {
    // SAFETY: `cls` is `UNNotificationRequest` or a subclass.
    let c = unsafe { objc::class::from_ptr(cls as *const Class) }
        .unwrap_or_else(|| class(c"UNNotificationRequest"));
    let obj = objc::object::create_instance(c, 0);
    let req = un_request_of(obj);
    req.identifier = copy_or_retain(identifier);
    req.content = copy_or_retain(content);
    req.trigger = copy_or_retain(trigger);
    objc::arc::autorelease(obj)
}

unsafe extern "C" fn un_request_identifier(receiver: Id, _sel: Sel) -> Id {
    nonnull_string(un_request_of(receiver).identifier)
}

unsafe extern "C" fn un_request_content(receiver: Id, _sel: Sel) -> Id {
    un_request_of(receiver).content
}

unsafe extern "C" fn un_request_trigger(receiver: Id, _sel: Sel) -> Id {
    un_request_of(receiver).trigger
}

unsafe extern "C" fn un_request_dealloc(receiver: Id, _sel: Sel) {
    let req = un_request_of(receiver);
    for field in [req.identifier, req.content, req.trigger] {
        objc::arc::release(field);
    }
    objc::arc::finalize(receiver);
}

// --- UNNotification ---

#[repr(C)]
struct UnNotification {
    isa: *const c_void,
    date: Id,
    request: Id,
}

fn un_notification_of<'a>(receiver: Id) -> &'a mut UnNotification {
    // SAFETY: receiver is a `UNNotification`.
    unsafe { &mut *(receiver as *mut UnNotification) }
}

fn make_un_notification_retained(request: Id) -> Id {
    let obj = objc::object::create_instance(class(c"UNNotification"), 0);
    let notif = un_notification_of(obj);
    notif.date = now_ns_date_retained();
    notif.request = objc::arc::retain(request);
    obj
}

unsafe extern "C" fn un_notification_date(receiver: Id, _sel: Sel) -> Id {
    un_notification_of(receiver).date
}

unsafe extern "C" fn un_notification_request(receiver: Id, _sel: Sel) -> Id {
    un_notification_of(receiver).request
}

unsafe extern "C" fn un_notification_dealloc(receiver: Id, _sel: Sel) {
    let notif = un_notification_of(receiver);
    objc::arc::release(notif.date);
    objc::arc::release(notif.request);
    objc::arc::finalize(receiver);
}

// --- UNNotificationSettings ---

fn un_settings_singleton() -> Id {
    static SETTINGS: OnceLock<usize> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let obj = objc::object::create_instance(class(c"UNNotificationSettings"), 0);
        objc::arc::make_immortal(obj);
        obj as usize
    }) as Id
}

unsafe extern "C" fn un_settings_authorization_status(_receiver: Id, _sel: Sel) -> i64 {
    UN_AUTHORIZATION_STATUS_AUTHORIZED
}

unsafe extern "C" fn un_settings_enabled(_receiver: Id, _sel: Sel) -> i64 {
    UN_NOTIFICATION_SETTING_ENABLED
}

unsafe extern "C" fn un_settings_not_supported(_receiver: Id, _sel: Sel) -> i64 {
    UN_NOTIFICATION_SETTING_NOT_SUPPORTED
}

unsafe extern "C" fn un_settings_alert_style(_receiver: Id, _sel: Sel) -> i64 {
    UN_ALERT_STYLE_BANNER
}

unsafe extern "C" fn un_settings_show_previews(_receiver: Id, _sel: Sel) -> i64 {
    UN_SHOW_PREVIEWS_SETTING_ALWAYS
}

unsafe extern "C" fn un_settings_provides_app_settings(_receiver: Id, _sel: Sel) -> u8 {
    0
}

// --- UNNotificationAction / Category / Response ---

#[repr(C)]
struct UnNotificationAction {
    isa: *const c_void,
    identifier: Id,
    title: Id,
    options: usize,
}

unsafe extern "C" fn un_action_with(
    cls: Id,
    _sel: Sel,
    identifier: Id,
    title: Id,
    options: usize,
) -> Id {
    // SAFETY: `cls` is `UNNotificationAction` or a subclass.
    let c = unsafe { objc::class::from_ptr(cls as *const Class) }
        .unwrap_or_else(|| class(c"UNNotificationAction"));
    let obj = objc::object::create_instance(c, 0);
    // SAFETY: freshly created `UnNotificationAction`.
    let action = unsafe { &mut *(obj as *mut UnNotificationAction) };
    action.identifier = copy_or_retain(identifier);
    action.title = copy_or_retain(title);
    action.options = options;
    objc::arc::autorelease(obj)
}

unsafe extern "C" fn un_action_identifier(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNNotificationAction`.
    nonnull_string(unsafe { (*(receiver as *const UnNotificationAction)).identifier })
}

unsafe extern "C" fn un_action_title(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNNotificationAction`.
    nonnull_string(unsafe { (*(receiver as *const UnNotificationAction)).title })
}

unsafe extern "C" fn un_action_options(receiver: Id, _sel: Sel) -> usize {
    // SAFETY: receiver is a `UNNotificationAction`.
    unsafe { (*(receiver as *const UnNotificationAction)).options }
}

unsafe extern "C" fn un_action_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: receiver is a `UNNotificationAction`.
    let action = unsafe { &*(receiver as *const UnNotificationAction) };
    objc::arc::release(action.identifier);
    objc::arc::release(action.title);
    objc::arc::finalize(receiver);
}

#[repr(C)]
struct UnNotificationCategory {
    isa: *const c_void,
    identifier: Id,
    actions: Id,
    intent_identifiers: Id,
    options: usize,
}

unsafe extern "C" fn un_category_with(
    cls: Id,
    _sel: Sel,
    identifier: Id,
    actions: Id,
    intent_identifiers: Id,
    options: usize,
) -> Id {
    // SAFETY: `cls` is `UNNotificationCategory` or a subclass.
    let c = unsafe { objc::class::from_ptr(cls as *const Class) }
        .unwrap_or_else(|| class(c"UNNotificationCategory"));
    let obj = objc::object::create_instance(c, 0);
    // SAFETY: freshly created `UnNotificationCategory`.
    let category = unsafe { &mut *(obj as *mut UnNotificationCategory) };
    category.identifier = copy_or_retain(identifier);
    category.actions = copy_or_retain(actions);
    category.intent_identifiers = copy_or_retain(intent_identifiers);
    category.options = options;
    objc::arc::autorelease(obj)
}

unsafe extern "C" fn un_category_with_placeholder(
    cls: Id,
    sel: Sel,
    identifier: Id,
    actions: Id,
    intent_identifiers: Id,
    _placeholder: Id,
    options: usize,
) -> Id {
    // SAFETY: delegates to the 4-argument constructor.
    unsafe { un_category_with(cls, sel, identifier, actions, intent_identifiers, options) }
}

unsafe extern "C" fn un_category_identifier(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNNotificationCategory`.
    nonnull_string(unsafe { (*(receiver as *const UnNotificationCategory)).identifier })
}

unsafe extern "C" fn un_category_actions(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNNotificationCategory`.
    let arr = unsafe { (*(receiver as *const UnNotificationCategory)).actions };
    if arr.is_null() { empty_ns_array() } else { arr }
}

unsafe extern "C" fn un_category_intent_identifiers(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNNotificationCategory`.
    let arr = unsafe { (*(receiver as *const UnNotificationCategory)).intent_identifiers };
    if arr.is_null() { empty_ns_array() } else { arr }
}

unsafe extern "C" fn un_category_options(receiver: Id, _sel: Sel) -> usize {
    // SAFETY: receiver is a `UNNotificationCategory`.
    unsafe { (*(receiver as *const UnNotificationCategory)).options }
}

unsafe extern "C" fn un_category_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: receiver is a `UNNotificationCategory`.
    let category = unsafe { &*(receiver as *const UnNotificationCategory) };
    objc::arc::release(category.identifier);
    objc::arc::release(category.actions);
    objc::arc::release(category.intent_identifiers);
    objc::arc::finalize(receiver);
}

#[repr(C)]
struct UnNotificationResponse {
    isa: *const c_void,
    notification: Id,
    action_identifier: Id,
}

unsafe extern "C" fn un_response_notification(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNNotificationResponse`.
    unsafe { (*(receiver as *const UnNotificationResponse)).notification }
}

unsafe extern "C" fn un_response_action_identifier(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: receiver is a `UNNotificationResponse`.
    nonnull_string(unsafe { (*(receiver as *const UnNotificationResponse)).action_identifier })
}

unsafe extern "C" fn un_response_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: receiver is a `UNNotificationResponse`.
    let response = unsafe { &*(receiver as *const UnNotificationResponse) };
    objc::arc::release(response.notification);
    objc::arc::release(response.action_identifier);
    objc::arc::finalize(receiver);
}

// --- UNUserNotificationCenter ---

struct UnDeliveredEntry {
    /// Retained `UNNotification`.
    notification: usize,
    identifier: String,
    backend_id: Option<u32>,
}

struct UnPendingEntry {
    /// Retained `UNNotificationRequest`.
    request: usize,
    identifier: String,
}

#[derive(Default)]
struct UnCenterState {
    delegate: usize,
    categories: usize,
    delivered: Vec<UnDeliveredEntry>,
    pending: Vec<UnPendingEntry>,
}

static UN_CENTER_STATE: Mutex<Option<UnCenterState>> = Mutex::new(None);

fn with_un_center<R>(f: impl FnOnce(&mut UnCenterState) -> R) -> R {
    let mut guard = UN_CENTER_STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(UnCenterState::default))
}

fn un_center_singleton() -> Id {
    static CENTER: OnceLock<usize> = OnceLock::new();
    *CENTER.get_or_init(|| {
        let obj = objc::object::create_instance(class(c"UNUserNotificationCenter"), 0);
        objc::arc::make_immortal(obj);
        obj as usize
    }) as Id
}

/// Invoke `void (^)(id)` when `block` is non-null.
///
/// # Safety
///
/// `block` must be null or a block literal of prototype `void (^)(id)`.
unsafe fn call_block_id(block: Id, arg: Id) {
    if let Some(invoke) = unsafe { objc::block::invoke(block) } {
        unsafe {
            let f: unsafe extern "C" fn(Id, Id) = std::mem::transmute(invoke);
            darwin::call_as_darwin!(f(block, arg));
        }
    }
}

/// Invoke `void (^)(BOOL, id)` when `block` is non-null.
///
/// # Safety
///
/// `block` must be null or a block literal of prototype `void (^)(BOOL, id)`.
unsafe fn call_block_bool_id(block: Id, flag: u8, arg: Id) {
    if let Some(invoke) = unsafe { objc::block::invoke(block) } {
        unsafe {
            let f: unsafe extern "C" fn(Id, u8, Id) = std::mem::transmute(invoke);
            darwin::call_as_darwin!(f(block, flag, arg));
        }
    }
}

unsafe extern "C" fn un_current_center(_class: Id, _sel: Sel) -> Id {
    un_center_singleton()
}

unsafe extern "C" fn un_center_delegate(_receiver: Id, _sel: Sel) -> Id {
    with_un_center(|state| state.delegate as Id)
}

unsafe extern "C" fn un_center_set_delegate(_receiver: Id, _sel: Sel, delegate: Id) {
    with_un_center(|state| state.delegate = delegate as usize);
}

unsafe extern "C" fn un_center_supports_content_extensions(_receiver: Id, _sel: Sel) -> u8 {
    0
}

// FIXME (ACCURACY): completion handlers here run synchronously before the
// method returns; macOS dispatches them asynchronously on an internal queue.
unsafe extern "C" fn un_request_authorization(
    _receiver: Id,
    _sel: Sel,
    _options: usize,
    completion: Id,
) {
    // SAFETY: `void (^)(BOOL granted, NSError *error)`, as the selector declares.
    unsafe { call_block_bool_id(completion, 1, std::ptr::null_mut()) };
}

unsafe extern "C" fn un_get_notification_settings(_receiver: Id, _sel: Sel, completion: Id) {
    let settings = un_settings_singleton();
    // SAFETY: `void (^)(UNNotificationSettings *)`, as the selector declares.
    unsafe { call_block_id(completion, settings) };
}

unsafe extern "C" fn un_add_notification_request(
    _receiver: Id,
    _sel: Sel,
    request: Id,
    completion: Id,
) {
    if !request.is_null() {
        let req = un_request_of(request);
        let identifier = string_of(req.identifier);
        let trigger = req.trigger;
        let content = req.content;

        if !trigger.is_null() {
            // FIXME (ACCURACY): triggered requests are tracked as pending until
            // removed; timer/calendar triggers do not fire automatically.
            let replaced = with_un_center(|state| {
                let old = (!identifier.is_empty())
                    .then(|| {
                        state
                            .pending
                            .iter()
                            .position(|e| e.identifier == identifier)
                            .map(|pos| state.pending.remove(pos).request as Id)
                    })
                    .flatten();
                state.pending.push(UnPendingEntry {
                    request: objc::arc::retain(request) as usize,
                    identifier,
                });
                old
            });
            if let Some(old) = replaced {
                objc::arc::release(old);
            }
        } else {
            let (title, subtitle, body_text, urgency) = if !content.is_null() {
                let c = un_content_of(content);
                (
                    string_of(c.title),
                    string_of(c.subtitle),
                    string_of(c.body),
                    urgency_for_interruption_level(interruption_level_of(c)),
                )
            } else {
                (String::new(), String::new(), String::new(), URGENCY_NORMAL)
            };

            let delivered_obj = make_un_notification_retained(request);
            let (replaces_id, replaced_notif, removed_pending) = with_un_center(|state| {
                let removed_pending = (!identifier.is_empty())
                    .then(|| {
                        state
                            .pending
                            .iter()
                            .position(|e| e.identifier == identifier)
                            .map(|pos| state.pending.remove(pos).request as Id)
                    })
                    .flatten();
                let (replaces_id, replaced_notif) = if !identifier.is_empty()
                    && let Some(pos) = state
                        .delivered
                        .iter()
                        .position(|e| e.identifier == identifier)
                {
                    let old = state.delivered.remove(pos);
                    (old.backend_id.unwrap_or(0), Some(old.notification as Id))
                } else {
                    (0, None)
                };
                state.delivered.push(UnDeliveredEntry {
                    notification: delivered_obj as usize,
                    identifier: identifier.clone(),
                    backend_id: (replaces_id != 0).then_some(replaces_id),
                });
                (replaces_id, replaced_notif, removed_pending)
            });

            if let Some(old) = replaced_notif {
                objc::arc::release(old);
            }
            if let Some(pending) = removed_pending {
                objc::arc::release(pending);
            }

            let payload = DesktopNotification {
                app_name: app_name(),
                replaces_id,
                summary: title,
                body: compose_body(&subtitle, &body_text),
                desktop_entry: desktop_entry(),
                urgency,
                expire_timeout: EXPIRE_TIMEOUT_DEFAULT,
            };
            if let Some(id) = current_backend().notify(&payload) {
                with_un_center(|state| {
                    if let Some(entry) = state
                        .delivered
                        .iter_mut()
                        .rev()
                        .find(|e| e.notification == delivered_obj as usize)
                    {
                        entry.backend_id = Some(id);
                    }
                });
            }
        }
    }

    // SAFETY: `void (^)(NSError *)`, as the selector declares.
    unsafe { call_block_id(completion, std::ptr::null_mut()) };
}

unsafe extern "C" fn un_get_delivered_notifications(_receiver: Id, _sel: Sel, completion: Id) {
    let items: Vec<Id> = with_un_center(|state| {
        state
            .delivered
            .iter()
            .map(|e| e.notification as Id)
            .collect()
    });
    let array = autoreleased_array(&items);
    // SAFETY: `void (^)(NSArray<UNNotification *> *)`.
    unsafe { call_block_id(completion, array) };
}

unsafe extern "C" fn un_remove_delivered_with_identifiers(
    _receiver: Id,
    _sel: Sel,
    identifiers: Id,
) {
    let wanted = strings_from_ns_array(identifiers);
    if wanted.is_empty() {
        return;
    }
    let removed: Vec<UnDeliveredEntry> = with_un_center(|state| {
        state
            .delivered
            .extract_if(.., |entry| wanted.iter().any(|id| id == &entry.identifier))
            .collect()
    });
    let backend = current_backend();
    for entry in removed {
        if let Some(id) = entry.backend_id {
            backend.close(id);
        }
        objc::arc::release(entry.notification as Id);
    }
}

unsafe extern "C" fn un_remove_all_delivered(_receiver: Id, _sel: Sel) {
    let removed = with_un_center(|state| std::mem::take(&mut state.delivered));
    let backend = current_backend();
    for entry in removed {
        if let Some(id) = entry.backend_id {
            backend.close(id);
        }
        objc::arc::release(entry.notification as Id);
    }
}

unsafe extern "C" fn un_get_pending_requests(_receiver: Id, _sel: Sel, completion: Id) {
    let items: Vec<Id> =
        with_un_center(|state| state.pending.iter().map(|e| e.request as Id).collect());
    let array = autoreleased_array(&items);
    // SAFETY: `void (^)(NSArray<UNNotificationRequest *> *)`.
    unsafe { call_block_id(completion, array) };
}

unsafe extern "C" fn un_remove_pending_with_identifiers(_receiver: Id, _sel: Sel, identifiers: Id) {
    let wanted = strings_from_ns_array(identifiers);
    if wanted.is_empty() {
        return;
    }
    let removed: Vec<Id> = with_un_center(|state| {
        state
            .pending
            .extract_if(.., |entry| wanted.iter().any(|id| id == &entry.identifier))
            .map(|entry| entry.request as Id)
            .collect()
    });
    for request in removed {
        objc::arc::release(request);
    }
}

unsafe extern "C" fn un_remove_all_pending(_receiver: Id, _sel: Sel) {
    let removed: Vec<Id> = with_un_center(|state| {
        state
            .pending
            .drain(..)
            .map(|entry| entry.request as Id)
            .collect()
    });
    for request in removed {
        objc::arc::release(request);
    }
}

unsafe extern "C" fn un_set_notification_categories(_receiver: Id, _sel: Sel, categories: Id) {
    let copied = copy_or_retain(categories);
    let previous = with_un_center(|state| {
        let prev = state.categories as Id;
        state.categories = copied as usize;
        prev
    });
    objc::arc::release(previous);
}

unsafe extern "C" fn un_get_notification_categories(_receiver: Id, _sel: Sel, completion: Id) {
    let categories = with_un_center(|state| {
        let saved = state.categories as Id;
        if saved.is_null() {
            empty_ns_set()
        } else {
            objc::arc::autorelease(objc::arc::retain(saved))
        }
    });
    // SAFETY: `void (^)(NSSet<UNNotificationCategory *> *)`.
    unsafe { call_block_id(completion, categories) };
}

unsafe extern "C" fn un_set_badge_count(_receiver: Id, _sel: Sel, _count: i64, completion: Id) {
    // SAFETY: `void (^)(NSError *)`.
    unsafe { call_block_id(completion, std::ptr::null_mut()) };
}

// ============================================================================
// Class registration & framework data exports
// ============================================================================

pub(crate) fn install() {
    // Legacy Foundation/AppKit user notifications.
    let ns_notif = corefoundation::base::register(
        c"NSUserNotification",
        None,
        size_of::<NsUserNotification>(),
        false,
    );
    methods!(ns_notif, {
        "init" => ns_notif_init, c"@16@0:8";
        "dealloc" => ns_notif_dealloc, c"v16@0:8";
        "copyWithZone:" => ns_notif_copy_with_zone, c"@24@0:8^v16";
        "title" => ns_notif_title, c"@16@0:8";
        "setTitle:" => ns_notif_set_title, c"v24@0:8@16";
        "subtitle" => ns_notif_subtitle, c"@16@0:8";
        "setSubtitle:" => ns_notif_set_subtitle, c"v24@0:8@16";
        "informativeText" => ns_notif_informative_text, c"@16@0:8";
        "setInformativeText:" => ns_notif_set_informative_text, c"v24@0:8@16";
        "identifier" => ns_notif_identifier, c"@16@0:8";
        "setIdentifier:" => ns_notif_set_identifier, c"v24@0:8@16";
        "soundName" => ns_notif_sound_name, c"@16@0:8";
        "setSoundName:" => ns_notif_set_sound_name, c"v24@0:8@16";
        "userInfo" => ns_notif_user_info, c"@16@0:8";
        "setUserInfo:" => ns_notif_set_user_info, c"v24@0:8@16";
        "deliveryDate" => ns_notif_delivery_date, c"@16@0:8";
        "setDeliveryDate:" => ns_notif_set_delivery_date, c"v24@0:8@16";
        "actualDeliveryDate" => ns_notif_actual_delivery_date, c"@16@0:8";
        "delivered" => ns_notif_delivered, c"c16@0:8";
        "isDelivered" => ns_notif_delivered, c"c16@0:8";
        "isPresented" => ns_notif_is_presented, c"c16@0:8";
        "isRemote" => ns_notif_is_remote, c"c16@0:8";
        "activationType" => ns_notif_activation_type, c"q16@0:8";
        "hasActionButton" => ns_notif_has_action_button, c"c16@0:8";
        "setHasActionButton:" => ns_notif_set_has_action_button, c"v20@0:8c16";
        "actionButtonTitle" => ns_notif_action_button_title, c"@16@0:8";
        "setActionButtonTitle:" => ns_notif_set_action_button_title, c"v24@0:8@16";
        "otherButtonTitle" => ns_notif_other_button_title, c"@16@0:8";
        "setOtherButtonTitle:" => ns_notif_set_other_button_title, c"v24@0:8@16";
        "hasReplyButton" => ns_notif_has_reply_button, c"c16@0:8";
        "setHasReplyButton:" => ns_notif_set_has_reply_button, c"v20@0:8c16";
        "responsePlaceholder" => ns_notif_response_placeholder, c"@16@0:8";
        "setResponsePlaceholder:" => ns_notif_set_response_placeholder, c"v24@0:8@16";
        "contentImage" => ns_notif_content_image, c"@16@0:8";
        "setContentImage:" => ns_notif_set_content_image, c"v24@0:8@16";
    });

    let ns_center = corefoundation::base::abstract_class(c"NSUserNotificationCenter", None);
    class_methods!(ns_center, {
        "defaultUserNotificationCenter" => ns_default_center, c"@16@0:8";
    });
    methods!(ns_center, {
        "delegate" => ns_center_delegate, c"@16@0:8";
        "setDelegate:" => ns_center_set_delegate, c"v24@0:8@16";
        "deliverNotification:" => ns_deliver_notification, c"v24@0:8@16";
        "scheduleNotification:" => ns_schedule_notification, c"v24@0:8@16";
        "removeDeliveredNotification:" => ns_remove_delivered_notification, c"v24@0:8@16";
        "removeAllDeliveredNotifications" => ns_remove_all_delivered_notifications, c"v16@0:8";
        "deliveredNotifications" => ns_delivered_notifications, c"@16@0:8";
        "scheduledNotifications" => ns_scheduled_notifications, c"@16@0:8";
        "setScheduledNotifications:" => ns_set_scheduled_notifications, c"v24@0:8@16";
        "removeScheduledNotification:" => ns_remove_scheduled_notification, c"v24@0:8@16";
    });

    // Modern UserNotifications.framework classes.
    let un_content = corefoundation::base::register(
        c"UNNotificationContent",
        None,
        size_of::<UnNotificationContent>(),
        false,
    );
    methods!(un_content, {
        "dealloc" => un_content_dealloc, c"v16@0:8";
        "copyWithZone:" => un_content_copy_with_zone, c"@24@0:8^v16";
        "mutableCopyWithZone:" => un_content_mutable_copy_with_zone, c"@24@0:8^v16";
        "title" => un_content_title, c"@16@0:8";
        "subtitle" => un_content_subtitle, c"@16@0:8";
        "body" => un_content_body, c"@16@0:8";
        "badge" => un_content_badge, c"@16@0:8";
        "sound" => un_content_sound, c"@16@0:8";
        "userInfo" => un_content_user_info, c"@16@0:8";
        "categoryIdentifier" => un_content_category_identifier, c"@16@0:8";
        "threadIdentifier" => un_content_thread_identifier, c"@16@0:8";
        "attachments" => un_content_attachments, c"@16@0:8";
        "targetContentIdentifier" => un_content_target_content_identifier, c"@16@0:8";
        "interruptionLevel" => un_content_interruption_level, c"Q16@0:8";
        "relevanceScore" => un_content_relevance_score, c"d16@0:8";
    });

    let un_mutable_content = corefoundation::base::register(
        c"UNMutableNotificationContent",
        Some(un_content),
        size_of::<UnNotificationContent>(),
        false,
    );
    methods!(un_mutable_content, {
        "setTitle:" => un_content_set_title, c"v24@0:8@16";
        "setSubtitle:" => un_content_set_subtitle, c"v24@0:8@16";
        "setBody:" => un_content_set_body, c"v24@0:8@16";
        "setBadge:" => un_content_set_badge, c"v24@0:8@16";
        "setSound:" => un_content_set_sound, c"v24@0:8@16";
        "setUserInfo:" => un_content_set_user_info, c"v24@0:8@16";
        "setCategoryIdentifier:" => un_content_set_category_identifier, c"v24@0:8@16";
        "setThreadIdentifier:" => un_content_set_thread_identifier, c"v24@0:8@16";
        "setAttachments:" => un_content_set_attachments, c"v24@0:8@16";
        "setTargetContentIdentifier:" => un_content_set_target_content_identifier, c"v24@0:8@16";
        "setInterruptionLevel:" => un_content_set_interruption_level, c"v24@0:8Q16";
        "setRelevanceScore:" => un_content_set_relevance_score, c"v24@0:8d16";
    });

    let un_sound = corefoundation::base::abstract_class(c"UNNotificationSound", None);
    class_methods!(un_sound, {
        "defaultSound" => un_sound_default, c"@16@0:8";
        "defaultCriticalSound" => un_sound_default_critical, c"@16@0:8";
        "defaultCriticalSoundWithAudioVolume:" => un_sound_default_critical_volume, c"@20@0:8f16";
        "soundNamed:" => un_sound_named, c"@24@0:8@16";
    });
    methods!(un_sound, {
        "copyWithZone:" => retain_copy_with_zone, c"@24@0:8^v16";
    });

    let un_trigger = corefoundation::base::register(
        c"UNNotificationTrigger",
        None,
        size_of::<UnNotificationTrigger>(),
        false,
    );
    methods!(un_trigger, {
        "repeats" => un_trigger_repeats, c"c16@0:8";
        "copyWithZone:" => retain_copy_with_zone, c"@24@0:8^v16";
    });

    let un_time_trigger = corefoundation::base::register(
        c"UNTimeIntervalNotificationTrigger",
        Some(un_trigger),
        size_of::<UnTimeIntervalTrigger>(),
        false,
    );
    class_methods!(un_time_trigger, {
        "triggerWithTimeInterval:repeats:" => un_time_interval_trigger, c"@28@0:8d16c24";
    });
    methods!(un_time_trigger, {
        "timeInterval" => un_time_interval_trigger_interval, c"d16@0:8";
        "nextTriggerDate" => un_time_interval_next_trigger_date, c"@16@0:8";
    });

    let un_calendar_trigger_cls = corefoundation::base::register(
        c"UNCalendarNotificationTrigger",
        Some(un_trigger),
        size_of::<UnCalendarTrigger>(),
        false,
    );
    class_methods!(un_calendar_trigger_cls, {
        "triggerWithDateMatchingComponents:repeats:" => un_calendar_trigger, c"@28@0:8@16c24";
    });
    methods!(un_calendar_trigger_cls, {
        "dateComponents" => un_calendar_trigger_components, c"@16@0:8";
        "nextTriggerDate" => return_nil, c"@16@0:8";
        "dealloc" => un_calendar_trigger_dealloc, c"v16@0:8";
    });

    corefoundation::base::register(
        c"UNPushNotificationTrigger",
        Some(un_trigger),
        size_of::<UnNotificationTrigger>(),
        false,
    );
    corefoundation::base::register(
        c"UNLocationNotificationTrigger",
        Some(un_trigger),
        size_of::<UnNotificationTrigger>(),
        false,
    );

    let un_request = corefoundation::base::register(
        c"UNNotificationRequest",
        None,
        size_of::<UnNotificationRequest>(),
        false,
    );
    class_methods!(un_request, {
        "requestWithIdentifier:content:trigger:" => un_request_with, c"@40@0:8@16@24@32";
    });
    methods!(un_request, {
        "identifier" => un_request_identifier, c"@16@0:8";
        "content" => un_request_content, c"@16@0:8";
        "trigger" => un_request_trigger, c"@16@0:8";
        "copyWithZone:" => retain_copy_with_zone, c"@24@0:8^v16";
        "dealloc" => un_request_dealloc, c"v16@0:8";
    });

    let un_notification =
        corefoundation::base::register(c"UNNotification", None, size_of::<UnNotification>(), false);
    methods!(un_notification, {
        "date" => un_notification_date, c"@16@0:8";
        "request" => un_notification_request, c"@16@0:8";
        "copyWithZone:" => retain_copy_with_zone, c"@24@0:8^v16";
        "dealloc" => un_notification_dealloc, c"v16@0:8";
    });

    let un_settings = corefoundation::base::abstract_class(c"UNNotificationSettings", None);
    methods!(un_settings, {
        "authorizationStatus" => un_settings_authorization_status, c"q16@0:8";
        "alertSetting" => un_settings_enabled, c"q16@0:8";
        "soundSetting" => un_settings_enabled, c"q16@0:8";
        "badgeSetting" => un_settings_enabled, c"q16@0:8";
        "notificationCenterSetting" => un_settings_enabled, c"q16@0:8";
        "lockScreenSetting" => un_settings_not_supported, c"q16@0:8";
        "alertStyle" => un_settings_alert_style, c"q16@0:8";
        "showPreviewsSetting" => un_settings_show_previews, c"q16@0:8";
        "criticalAlertSetting" => un_settings_enabled, c"q16@0:8";
        "providesAppNotificationSettings" => un_settings_provides_app_settings, c"c16@0:8";
        "copyWithZone:" => retain_copy_with_zone, c"@24@0:8^v16";
    });

    let un_action = corefoundation::base::register(
        c"UNNotificationAction",
        None,
        size_of::<UnNotificationAction>(),
        false,
    );
    class_methods!(un_action, {
        "actionWithIdentifier:title:options:" => un_action_with, c"@40@0:8@16@24Q32";
    });
    methods!(un_action, {
        "identifier" => un_action_identifier, c"@16@0:8";
        "title" => un_action_title, c"@16@0:8";
        "options" => un_action_options, c"Q16@0:8";
        "copyWithZone:" => retain_copy_with_zone, c"@24@0:8^v16";
        "dealloc" => un_action_dealloc, c"v16@0:8";
    });

    corefoundation::base::register(
        c"UNTextInputNotificationAction",
        Some(un_action),
        size_of::<UnNotificationAction>(),
        false,
    );

    let un_category = corefoundation::base::register(
        c"UNNotificationCategory",
        None,
        size_of::<UnNotificationCategory>(),
        false,
    );
    class_methods!(un_category, {
        "categoryWithIdentifier:actions:intentIdentifiers:options:" => un_category_with, c"@48@0:8@16@24@32Q40";
        "categoryWithIdentifier:actions:intentIdentifiers:hiddenPreviewsBodyPlaceholder:options:" => un_category_with_placeholder, c"@56@0:8@16@24@32@40Q48";
    });
    methods!(un_category, {
        "identifier" => un_category_identifier, c"@16@0:8";
        "actions" => un_category_actions, c"@16@0:8";
        "intentIdentifiers" => un_category_intent_identifiers, c"@16@0:8";
        "options" => un_category_options, c"Q16@0:8";
        "copyWithZone:" => retain_copy_with_zone, c"@24@0:8^v16";
        "dealloc" => un_category_dealloc, c"v16@0:8";
    });

    let un_response = corefoundation::base::register(
        c"UNNotificationResponse",
        None,
        size_of::<UnNotificationResponse>(),
        false,
    );
    methods!(un_response, {
        "notification" => un_response_notification, c"@16@0:8";
        "actionIdentifier" => un_response_action_identifier, c"@16@0:8";
        "copyWithZone:" => retain_copy_with_zone, c"@24@0:8^v16";
        "dealloc" => un_response_dealloc, c"v16@0:8";
    });

    let un_center = corefoundation::base::abstract_class(c"UNUserNotificationCenter", None);
    class_methods!(un_center, {
        "currentNotificationCenter" => un_current_center, c"@16@0:8";
    });
    methods!(un_center, {
        "delegate" => un_center_delegate, c"@16@0:8";
        "setDelegate:" => un_center_set_delegate, c"v24@0:8@16";
        "supportsContentExtensions" => un_center_supports_content_extensions, c"c16@0:8";
        "requestAuthorizationWithOptions:completionHandler:" => un_request_authorization, c"v32@0:8Q16@?24";
        "getNotificationSettingsWithCompletionHandler:" => un_get_notification_settings, c"v24@0:8@?16";
        "addNotificationRequest:withCompletionHandler:" => un_add_notification_request, c"v32@0:8@16@?24";
        "getDeliveredNotificationsWithCompletionHandler:" => un_get_delivered_notifications, c"v24@0:8@?16";
        "removeDeliveredNotificationsWithIdentifiers:" => un_remove_delivered_with_identifiers, c"v24@0:8@16";
        "removeAllDeliveredNotifications" => un_remove_all_delivered, c"v16@0:8";
        "getPendingNotificationRequestsWithCompletionHandler:" => un_get_pending_requests, c"v24@0:8@?16";
        "removePendingNotificationRequestsWithIdentifiers:" => un_remove_pending_with_identifiers, c"v24@0:8@16";
        "removeAllPendingNotificationRequests" => un_remove_all_pending, c"v16@0:8";
        "setNotificationCategories:" => un_set_notification_categories, c"v24@0:8@16";
        "getNotificationCategoriesWithCompletionHandler:" => un_get_notification_categories, c"v24@0:8@?16";
        "setBadgeCount:withCompletionHandler:" => un_set_badge_count, c"v32@0:8q16@?24";
    });
}

fn class_symbols(names: &[&str]) -> Vec<(String, u64)> {
    let mut out = Vec::with_capacity(names.len() * 2);
    for name in names {
        let Some(class) = std::ffi::CString::new(*name)
            .ok()
            .and_then(|c| objc::class::lookup(&c))
        else {
            continue;
        };
        out.push((
            format!("_OBJC_CLASS_$_{name}"),
            objc::class::ptr(class) as usize as u64,
        ));
        out.push((
            format!("_OBJC_METACLASS_$_{name}"),
            objc::class::ptr(class.metaclass()) as usize as u64,
        ));
    }
    out
}

/// Objective-C class objects for `NSUserNotification` and `NSUserNotificationCenter`,
/// published through Foundation's data table.
pub fn ns_data_symbols() -> Vec<(String, u64)> {
    crate::bootstrap();
    class_symbols(NS_CLASSES)
}

/// Objective-C class objects and string constants for `UserNotifications.framework`.
pub fn un_data_symbols() -> Vec<(String, u64)> {
    crate::bootstrap();
    let mut out = class_symbols(UN_CLASSES);
    out.extend(corefoundation::base::string_globals(UN_STRING_GLOBALS));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[derive(Default)]
    struct MockState {
        delivered: Vec<DesktopNotification>,
        closed: Vec<u32>,
        next_id: u32,
        fail_delivery: bool,
    }

    struct MockBackend {
        state: Mutex<MockState>,
    }

    impl MockBackend {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                state: Mutex::new(MockState {
                    next_id: 100,
                    ..MockState::default()
                }),
            })
        }

        fn delivered(&self) -> Vec<DesktopNotification> {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .delivered
                .clone()
        }

        fn closed(&self) -> Vec<u32> {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .closed
                .clone()
        }
    }

    impl NotificationBackend for MockBackend {
        fn notify(&self, notification: &DesktopNotification) -> Option<u32> {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.fail_delivery {
                return None;
            }
            state.delivered.push(notification.clone());
            if notification.replaces_id != 0 {
                Some(notification.replaces_id)
            } else {
                state.next_id += 1;
                Some(state.next_id)
            }
        }

        fn close(&self, id: u32) {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .closed
                .push(id);
        }
    }

    fn reset_centers() {
        let (ns_delivered, ns_scheduled) = with_ns_center(|state| {
            state.delegate = 0;
            (
                std::mem::take(&mut state.delivered),
                std::mem::take(&mut state.scheduled),
            )
        });
        for entry in ns_delivered {
            objc::arc::release(entry.object as Id);
        }
        for entry in ns_scheduled {
            objc::arc::release(entry.object as Id);
        }

        let (un_delivered, un_pending, un_cats) = with_un_center(|state| {
            state.delegate = 0;
            let cats = state.categories as Id;
            state.categories = 0;
            (
                std::mem::take(&mut state.delivered),
                std::mem::take(&mut state.pending),
                cats,
            )
        });
        for entry in un_delivered {
            objc::arc::release(entry.notification as Id);
        }
        for entry in un_pending {
            objc::arc::release(entry.request as Id);
        }
        objc::arc::release(un_cats);
    }

    struct TestGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl TestGuard {
        fn with_backend(backend: Arc<dyn NotificationBackend>) -> Self {
            let lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            crate::bootstrap();
            reset_centers();
            set_backend(backend);
            Self { _lock: lock }
        }
    }

    impl Drop for TestGuard {
        fn drop(&mut self) {
            reset_centers();
            set_backend(Arc::new(NoopBackend));
        }
    }

    /// Global Objective-C block literal for unit tests (copied as a no-op).
    #[repr(C)]
    struct TestGlobalBlock {
        isa: *const c_void,
        flags: i32,
        reserved: i32,
        invoke: *const c_void,
        descriptor: *const TestBlockDescriptor,
    }

    #[repr(C)]
    struct TestBlockDescriptor {
        reserved: u64,
        size: u64,
    }

    // SAFETY: static descriptor metadata is immutable for the process lifetime.
    unsafe impl Sync for TestBlockDescriptor {}

    static TEST_BLOCK_DESCRIPTOR: TestBlockDescriptor = TestBlockDescriptor {
        reserved: 0,
        size: size_of::<TestGlobalBlock>() as u64,
    };

    fn make_block(imp: *const c_void) -> Box<TestGlobalBlock> {
        objc::bootstrap();
        let isa = objc::class::lookup(c"__NSGlobalBlock__")
            .map(|c| objc::class::ptr(c) as *const c_void)
            .expect("__NSGlobalBlock__");
        Box::new(TestGlobalBlock {
            isa,
            flags: 1 << 28,
            reserved: 0,
            invoke: imp,
            descriptor: &TEST_BLOCK_DESCRIPTOR,
        })
    }

    fn send0_id(receiver: Id, sel: &str) -> Id {
        // SAFETY: `id (id, SEL)`.
        unsafe { objc::msg_send!(receiver, objc::sel::get(sel); Id) }
    }

    fn send0_void(receiver: Id, sel: &str) {
        // SAFETY: `void (id, SEL)`.
        unsafe { objc::msg_send!(receiver, objc::sel::get(sel); ()) }
    }

    fn send0_bool(receiver: Id, sel: &str) -> bool {
        // SAFETY: `BOOL (id, SEL)`.
        unsafe { objc::msg_send!(receiver, objc::sel::get(sel); u8) != 0 }
    }

    fn send0_i64(receiver: Id, sel: &str) -> i64 {
        // SAFETY: `NSInteger (id, SEL)`.
        unsafe { objc::msg_send!(receiver, objc::sel::get(sel); i64) }
    }

    fn send1_void(receiver: Id, sel: &str, arg: Id) {
        // SAFETY: `void (id, SEL, id)`.
        unsafe { objc::msg_send!(receiver, objc::sel::get(sel), arg => Id; ()) }
    }

    fn send1_bool_void(receiver: Id, sel: &str, arg: bool) {
        // SAFETY: `void (id, SEL, BOOL)`.
        unsafe { objc::msg_send!(receiver, objc::sel::get(sel), u8::from(arg) => u8; ()) }
    }

    fn send1_usize_void(receiver: Id, sel: &str, arg: usize) {
        // SAFETY: `void (id, SEL, NSUInteger)`.
        unsafe { objc::msg_send!(receiver, objc::sel::get(sel), arg => usize; ()) }
    }

    fn ns_str(text: &str) -> Id {
        objc::arc::autorelease(foundation::string::from_str(text))
    }

    fn alloc_init(name: &std::ffi::CStr) -> Id {
        let cls = objc::class::ptr(class(name)) as Id;
        let obj = send0_id(cls, "alloc");
        send0_id(obj, "init")
    }

    fn ns_array_len(array: Id) -> usize {
        // SAFETY: `array` is an `NSArray`.
        unsafe { foundation::elements_of(array) }.map_or(0, |v| v.len())
    }

    #[test]
    fn ns_user_notification_properties_and_defaults() {
        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock);
        let pool = objc::arc::pool_push();

        let notif = alloc_init(c"NSUserNotification");
        assert!(send0_bool(notif, "hasActionButton"));
        assert!(!send0_bool(notif, "delivered"));
        assert!(!send0_bool(notif, "isPresented"));

        send1_void(notif, "setTitle:", ns_str("Build Complete"));
        send1_void(notif, "setSubtitle:", ns_str("Release"));
        send1_void(notif, "setInformativeText:", ns_str("All checks passed."));
        send1_void(notif, "setIdentifier:", ns_str("build-42"));
        send1_void(notif, "setSoundName:", ns_str("DefaultSoundName"));
        send1_void(notif, "setActionButtonTitle:", ns_str("Open"));
        send1_void(notif, "setOtherButtonTitle:", ns_str("Dismiss"));
        send1_bool_void(notif, "setHasActionButton:", false);

        let dict = corefoundation::collections::new_dictionary(
            &[(
                foundation::string::from_str("job") as CFTypeRef,
                foundation::string::from_str("ci") as CFTypeRef,
            )],
            Policy::from_type_callbacks(),
            Policy::from_type_callbacks(),
            false,
        ) as Id;
        send1_void(notif, "setUserInfo:", dict);
        objc::arc::release(dict);

        let date = foundation::timer::date_since_1970(1_700_000_000.0);
        send1_void(notif, "setDeliveryDate:", date);

        assert_eq!(string_of(send0_id(notif, "title")), "Build Complete");
        assert_eq!(string_of(send0_id(notif, "subtitle")), "Release");
        assert_eq!(
            string_of(send0_id(notif, "informativeText")),
            "All checks passed."
        );
        assert_eq!(string_of(send0_id(notif, "identifier")), "build-42");
        assert_eq!(string_of(send0_id(notif, "soundName")), "DefaultSoundName");
        assert_eq!(string_of(send0_id(notif, "actionButtonTitle")), "Open");
        assert_eq!(string_of(send0_id(notif, "otherButtonTitle")), "Dismiss");
        assert!(!send0_bool(notif, "hasActionButton"));
        assert!(!send0_id(notif, "userInfo").is_null());
        assert_eq!(
            foundation::timer::interval_since_1970(send0_id(notif, "deliveryDate")),
            Some(1_700_000_000.0)
        );

        objc::arc::release(notif);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn ns_center_delivers_updates_by_identifier_and_removes() {
        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock.clone());
        let pool = objc::arc::pool_push();

        let center_cls = objc::class::ptr(class(c"NSUserNotificationCenter")) as Id;
        let center = send0_id(center_cls, "defaultUserNotificationCenter");
        assert_eq!(
            center,
            send0_id(center_cls, "defaultUserNotificationCenter")
        );

        // Deliver first notification with identifier "sync-1".
        let n1 = alloc_init(c"NSUserNotification");
        send1_void(n1, "setIdentifier:", ns_str("sync-1"));
        send1_void(n1, "setTitle:", ns_str("Syncing"));
        send1_void(n1, "setSubtitle:", ns_str("Step 1"));
        send1_void(n1, "setInformativeText:", ns_str("Uploading files"));
        send1_void(center, "deliverNotification:", n1);

        assert!(send0_bool(n1, "delivered"));
        assert!(send0_bool(n1, "isPresented"));
        assert!(!send0_id(n1, "actualDeliveryDate").is_null());
        assert_eq!(ns_array_len(send0_id(center, "deliveredNotifications")), 1);

        let delivered = mock.delivered();
        assert_eq!(delivered.len(), 1);
        assert_eq!(delivered[0].replaces_id, 0);
        assert_eq!(delivered[0].summary, "Syncing");
        assert_eq!(delivered[0].body, "Step 1\nUploading files");
        assert_eq!(delivered[0].urgency, URGENCY_NORMAL);
        assert_eq!(delivered[0].expire_timeout, EXPIRE_TIMEOUT_DEFAULT);

        // Update with a new object sharing identifier "sync-1".
        let n2 = alloc_init(c"NSUserNotification");
        send1_void(n2, "setIdentifier:", ns_str("sync-1"));
        send1_void(n2, "setTitle:", ns_str("Sync Complete"));
        send1_void(n2, "setInformativeText:", ns_str("Done"));
        send1_void(center, "deliverNotification:", n2);

        assert!(!send0_bool(n1, "delivered"));
        assert!(send0_bool(n2, "delivered"));
        assert_eq!(ns_array_len(send0_id(center, "deliveredNotifications")), 1);

        let delivered = mock.delivered();
        assert_eq!(delivered.len(), 2);
        assert_eq!(delivered[1].replaces_id, 101);
        assert_eq!(delivered[1].summary, "Sync Complete");
        assert_eq!(delivered[1].body, "Done");

        // Deliver a second distinct notification.
        let n3 = alloc_init(c"NSUserNotification");
        send1_void(n3, "setIdentifier:", ns_str("alert-2"));
        send1_void(n3, "setTitle:", ns_str("New Message"));
        send1_void(center, "deliverNotification:", n3);
        assert_eq!(ns_array_len(send0_id(center, "deliveredNotifications")), 2);

        // Remove single notification by identifier.
        send1_void(center, "removeDeliveredNotification:", n2);
        assert!(!send0_bool(n2, "delivered"));
        assert_eq!(mock.closed(), vec![101]);
        assert_eq!(ns_array_len(send0_id(center, "deliveredNotifications")), 1);

        // Remove all remaining notifications.
        send0_void(center, "removeAllDeliveredNotifications");
        assert!(!send0_bool(n3, "delivered"));
        assert_eq!(mock.closed(), vec![101, 102]);
        assert_eq!(ns_array_len(send0_id(center, "deliveredNotifications")), 0);

        objc::arc::release(n1);
        objc::arc::release(n2);
        objc::arc::release(n3);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn ns_center_schedule_and_remove_scheduled() {
        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock.clone());
        let pool = objc::arc::pool_push();

        let center = send0_id(
            objc::class::ptr(class(c"NSUserNotificationCenter")) as Id,
            "defaultUserNotificationCenter",
        );

        // Future deliveryDate stays in scheduledNotifications.
        let future = alloc_init(c"NSUserNotification");
        send1_void(future, "setIdentifier:", ns_str("later"));
        send1_void(future, "setTitle:", ns_str("Reminder"));
        let future_date = send0_id(objc::class::ptr(class(c"NSDate")) as Id, "distantFuture");
        send1_void(future, "setDeliveryDate:", future_date);
        send1_void(center, "scheduleNotification:", future);

        assert_eq!(ns_array_len(send0_id(center, "scheduledNotifications")), 1);
        assert!(mock.delivered().is_empty());

        send1_void(center, "removeScheduledNotification:", future);
        assert_eq!(ns_array_len(send0_id(center, "scheduledNotifications")), 0);

        // Nil deliveryDate delivers immediately.
        let immediate = alloc_init(c"NSUserNotification");
        send1_void(immediate, "setTitle:", ns_str("Immediate"));
        send1_void(center, "scheduleNotification:", immediate);
        assert_eq!(mock.delivered().len(), 1);
        assert_eq!(mock.delivered()[0].summary, "Immediate");

        objc::arc::release(future);
        objc::arc::release(immediate);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn ns_center_invokes_delegate_should_present_and_did_deliver() {
        static SHOULD_PRESENT_RESULT: AtomicBool = AtomicBool::new(true);
        static SHOULD_PRESENT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static DID_DELIVER_CALLS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn should_present(_self: Id, _sel: Sel, _center: Id, _notif: Id) -> u8 {
            SHOULD_PRESENT_CALLS.fetch_add(1, Ordering::SeqCst);
            u8::from(SHOULD_PRESENT_RESULT.load(Ordering::SeqCst))
        }

        unsafe extern "C" fn did_deliver(_self: Id, _sel: Sel, _center: Id, _notif: Id) {
            DID_DELIVER_CALLS.fetch_add(1, Ordering::SeqCst);
        }

        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock.clone());
        let pool = objc::arc::pool_push();

        SHOULD_PRESENT_CALLS.store(0, Ordering::SeqCst);
        DID_DELIVER_CALLS.store(0, Ordering::SeqCst);

        let delegate_cls =
            corefoundation::base::abstract_class(c"RosemaryTestNsNotifDelegate", None);
        methods!(delegate_cls, {
            "userNotificationCenter:shouldPresentNotification:" => should_present, c"c32@0:8@16@24";
            "userNotificationCenter:didDeliverNotification:" => did_deliver, c"v32@0:8@16@24";
        });
        let delegate = objc::object::create_instance(delegate_cls, 0);

        let center = send0_id(
            objc::class::ptr(class(c"NSUserNotificationCenter")) as Id,
            "defaultUserNotificationCenter",
        );
        send1_void(center, "setDelegate:", delegate);
        assert_eq!(send0_id(center, "delegate"), delegate);

        // First: delegate suppresses presentation (NO).
        SHOULD_PRESENT_RESULT.store(false, Ordering::SeqCst);
        let suppressed = alloc_init(c"NSUserNotification");
        send1_void(suppressed, "setTitle:", ns_str("Quiet"));
        send1_void(center, "deliverNotification:", suppressed);
        assert_eq!(SHOULD_PRESENT_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(DID_DELIVER_CALLS.load(Ordering::SeqCst), 1);
        assert!(mock.delivered().is_empty());
        assert!(send0_bool(suppressed, "delivered"));
        assert!(!send0_bool(suppressed, "isPresented"));

        // Second: delegate allows presentation (YES).
        SHOULD_PRESENT_RESULT.store(true, Ordering::SeqCst);
        let presented = alloc_init(c"NSUserNotification");
        send1_void(presented, "setTitle:", ns_str("Visible"));
        send1_void(center, "deliverNotification:", presented);
        assert_eq!(SHOULD_PRESENT_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(DID_DELIVER_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(mock.delivered().len(), 1);
        assert_eq!(mock.delivered()[0].summary, "Visible");
        assert!(send0_bool(presented, "isPresented"));

        send1_void(center, "setDelegate:", std::ptr::null_mut());
        objc::arc::release(suppressed);
        objc::arc::release(presented);
        objc::arc::release(delegate);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn un_center_authorization_and_settings() {
        static AUTH_CALLED: AtomicBool = AtomicBool::new(false);
        static AUTH_GRANTED: AtomicBool = AtomicBool::new(false);
        static AUTH_ERROR_NIL: AtomicBool = AtomicBool::new(false);

        static SETTINGS_CALLED: AtomicBool = AtomicBool::new(false);
        static SETTINGS_AUTH: AtomicI64 = AtomicI64::new(-1);
        static SETTINGS_ALERT: AtomicI64 = AtomicI64::new(-1);
        static SETTINGS_SOUND: AtomicI64 = AtomicI64::new(-1);
        static SETTINGS_BADGE: AtomicI64 = AtomicI64::new(-1);

        unsafe extern "C" fn on_auth(_block: Id, granted: u8, error: Id) {
            AUTH_CALLED.store(true, Ordering::SeqCst);
            AUTH_GRANTED.store(granted != 0, Ordering::SeqCst);
            AUTH_ERROR_NIL.store(error.is_null(), Ordering::SeqCst);
        }

        unsafe extern "C" fn on_settings(_block: Id, settings: Id) {
            SETTINGS_CALLED.store(true, Ordering::SeqCst);
            SETTINGS_AUTH.store(send0_i64(settings, "authorizationStatus"), Ordering::SeqCst);
            SETTINGS_ALERT.store(send0_i64(settings, "alertSetting"), Ordering::SeqCst);
            SETTINGS_SOUND.store(send0_i64(settings, "soundSetting"), Ordering::SeqCst);
            SETTINGS_BADGE.store(send0_i64(settings, "badgeSetting"), Ordering::SeqCst);
        }

        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock);
        let pool = objc::arc::pool_push();

        AUTH_CALLED.store(false, Ordering::SeqCst);
        SETTINGS_CALLED.store(false, Ordering::SeqCst);

        let center_cls = objc::class::ptr(class(c"UNUserNotificationCenter")) as Id;
        let center = send0_id(center_cls, "currentNotificationCenter");
        assert_eq!(center, send0_id(center_cls, "currentNotificationCenter"));

        let auth_block = make_block(on_auth as *const c_void);
        // SAFETY: `-requestAuthorizationWithOptions:completionHandler:` is `void (id, SEL, NSUInteger, block)`.
        unsafe {
            let f: unsafe extern "C" fn(Id, Sel, usize, Id) =
                std::mem::transmute(objc::msg::entry());
            f(
                center,
                objc::sel::get("requestAuthorizationWithOptions:completionHandler:"),
                0x7,
                &*auth_block as *const TestGlobalBlock as Id,
            );
        }
        assert!(AUTH_CALLED.load(Ordering::SeqCst));
        assert!(AUTH_GRANTED.load(Ordering::SeqCst));
        assert!(AUTH_ERROR_NIL.load(Ordering::SeqCst));

        let settings_block = make_block(on_settings as *const c_void);
        send1_void(
            center,
            "getNotificationSettingsWithCompletionHandler:",
            &*settings_block as *const TestGlobalBlock as Id,
        );
        assert!(SETTINGS_CALLED.load(Ordering::SeqCst));
        assert_eq!(
            SETTINGS_AUTH.load(Ordering::SeqCst),
            UN_AUTHORIZATION_STATUS_AUTHORIZED
        );
        assert_eq!(
            SETTINGS_ALERT.load(Ordering::SeqCst),
            UN_NOTIFICATION_SETTING_ENABLED
        );
        assert_eq!(
            SETTINGS_SOUND.load(Ordering::SeqCst),
            UN_NOTIFICATION_SETTING_ENABLED
        );
        assert_eq!(
            SETTINGS_BADGE.load(Ordering::SeqCst),
            UN_NOTIFICATION_SETTING_ENABLED
        );

        objc::arc::pool_pop(pool);
    }

    #[test]
    fn un_center_delivers_tracks_updates_and_removes_notifications() {
        static ADD_COMPLETIONS: AtomicUsize = AtomicUsize::new(0);
        static ADD_ERROR_NIL: AtomicBool = AtomicBool::new(false);
        static DELIVERED_COUNT: AtomicUsize = AtomicUsize::new(usize::MAX);
        static PENDING_COUNT: AtomicUsize = AtomicUsize::new(usize::MAX);

        unsafe extern "C" fn on_add(_block: Id, error: Id) {
            ADD_COMPLETIONS.fetch_add(1, Ordering::SeqCst);
            ADD_ERROR_NIL.store(error.is_null(), Ordering::SeqCst);
        }

        unsafe extern "C" fn on_delivered(_block: Id, notifications: Id) {
            DELIVERED_COUNT.store(ns_array_len(notifications), Ordering::SeqCst);
        }

        unsafe extern "C" fn on_pending(_block: Id, requests: Id) {
            PENDING_COUNT.store(ns_array_len(requests), Ordering::SeqCst);
        }

        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock.clone());
        let pool = objc::arc::pool_push();

        ADD_COMPLETIONS.store(0, Ordering::SeqCst);
        ADD_ERROR_NIL.store(false, Ordering::SeqCst);

        let center = send0_id(
            objc::class::ptr(class(c"UNUserNotificationCenter")) as Id,
            "currentNotificationCenter",
        );

        let content = alloc_init(c"UNMutableNotificationContent");
        send1_void(content, "setTitle:", ns_str("Download Finished"));
        send1_void(content, "setSubtitle:", ns_str("Archive"));
        send1_void(content, "setBody:", ns_str("file.tar.gz is ready"));
        send1_void(content, "setCategoryIdentifier:", ns_str("DOWNLOADS"));
        send1_void(content, "setThreadIdentifier:", ns_str("dl-thread"));
        let sound = send0_id(
            objc::class::ptr(class(c"UNNotificationSound")) as Id,
            "defaultSound",
        );
        assert!(!sound.is_null());
        send1_void(content, "setSound:", sound);
        send1_usize_void(
            content,
            "setInterruptionLevel:",
            UN_INTERRUPTION_LEVEL_CRITICAL,
        );

        let req_cls = objc::class::ptr(class(c"UNNotificationRequest")) as Id;
        // SAFETY: `+requestWithIdentifier:content:trigger:` is `id (Class, SEL, id, id, id)`.
        let make_request = |id: &str, content: Id, trigger: Id| -> Id {
            unsafe {
                let f: unsafe extern "C" fn(Id, Sel, Id, Id, Id) -> Id =
                    std::mem::transmute(objc::msg::entry());
                f(
                    req_cls,
                    objc::sel::get("requestWithIdentifier:content:trigger:"),
                    ns_str(id),
                    content,
                    trigger,
                )
            }
        };

        let req1 = make_request("dl-1", content, std::ptr::null_mut());
        assert_eq!(string_of(send0_id(req1, "identifier")), "dl-1");
        assert_eq!(
            string_of(send0_id(send0_id(req1, "content"), "title")),
            "Download Finished"
        );
        assert!(send0_id(req1, "trigger").is_null());

        // Mutating the mutable content after creating req1 must not affect req1's snapshot.
        send1_void(content, "setTitle:", ns_str("Updated Title"));
        assert_eq!(
            string_of(send0_id(send0_id(req1, "content"), "title")),
            "Download Finished"
        );

        let add_block = make_block(on_add as *const c_void);
        let add_req = |req: Id| unsafe {
            let f: unsafe extern "C" fn(Id, Sel, Id, Id) = std::mem::transmute(objc::msg::entry());
            f(
                center,
                objc::sel::get("addNotificationRequest:withCompletionHandler:"),
                req,
                &*add_block as *const TestGlobalBlock as Id,
            );
        };

        add_req(req1);
        assert_eq!(ADD_COMPLETIONS.load(Ordering::SeqCst), 1);
        assert!(ADD_ERROR_NIL.load(Ordering::SeqCst));

        let delivered = mock.delivered();
        assert_eq!(delivered.len(), 1);
        assert_eq!(delivered[0].replaces_id, 0);
        assert_eq!(delivered[0].summary, "Download Finished");
        assert_eq!(delivered[0].body, "Archive\nfile.tar.gz is ready");
        assert_eq!(delivered[0].urgency, URGENCY_CRITICAL);

        // Re-adding with the same identifier replaces the existing desktop notification.
        send1_usize_void(
            content,
            "setInterruptionLevel:",
            UN_INTERRUPTION_LEVEL_ACTIVE,
        );
        let req1_update = make_request("dl-1", content, std::ptr::null_mut());
        add_req(req1_update);
        assert_eq!(ADD_COMPLETIONS.load(Ordering::SeqCst), 2);
        let delivered = mock.delivered();
        assert_eq!(delivered.len(), 2);
        assert_eq!(delivered[1].replaces_id, 101);
        assert_eq!(delivered[1].summary, "Updated Title");
        assert_eq!(delivered[1].urgency, URGENCY_NORMAL);

        // Check delivered count via completion block.
        let delivered_block = make_block(on_delivered as *const c_void);
        send1_void(
            center,
            "getDeliveredNotificationsWithCompletionHandler:",
            &*delivered_block as *const TestGlobalBlock as Id,
        );
        assert_eq!(DELIVERED_COUNT.load(Ordering::SeqCst), 1);

        // Add a second delivered notification, then remove only "dl-1".
        let req2 = make_request("dl-2", content, std::ptr::null_mut());
        add_req(req2);
        let ids_to_remove = autoreleased_array(&[ns_str("dl-1")]);
        send1_void(
            center,
            "removeDeliveredNotificationsWithIdentifiers:",
            ids_to_remove,
        );
        assert_eq!(mock.closed(), vec![101]);

        send1_void(
            center,
            "getDeliveredNotificationsWithCompletionHandler:",
            &*delivered_block as *const TestGlobalBlock as Id,
        );
        assert_eq!(DELIVERED_COUNT.load(Ordering::SeqCst), 1);

        // Remove all remaining delivered notifications.
        send0_void(center, "removeAllDeliveredNotifications");
        assert_eq!(mock.closed(), vec![101, 102]);
        send1_void(
            center,
            "getDeliveredNotificationsWithCompletionHandler:",
            &*delivered_block as *const TestGlobalBlock as Id,
        );
        assert_eq!(DELIVERED_COUNT.load(Ordering::SeqCst), 0);

        // Pending request with a time-interval trigger.
        let trigger_cls = objc::class::ptr(class(c"UNTimeIntervalNotificationTrigger")) as Id;
        let trigger = unsafe {
            let f: unsafe extern "C" fn(Id, Sel, f64, u8) -> Id =
                std::mem::transmute(objc::msg::entry());
            f(
                trigger_cls,
                objc::sel::get("triggerWithTimeInterval:repeats:"),
                60.0,
                0,
            )
        };
        let pending_req = make_request("pend-1", content, trigger);
        add_req(pending_req);

        let pending_block = make_block(on_pending as *const c_void);
        send1_void(
            center,
            "getPendingNotificationRequestsWithCompletionHandler:",
            &*pending_block as *const TestGlobalBlock as Id,
        );
        assert_eq!(PENDING_COUNT.load(Ordering::SeqCst), 1);

        let pending_ids = autoreleased_array(&[ns_str("pend-1")]);
        send1_void(
            center,
            "removePendingNotificationRequestsWithIdentifiers:",
            pending_ids,
        );
        send1_void(
            center,
            "getPendingNotificationRequestsWithCompletionHandler:",
            &*pending_block as *const TestGlobalBlock as Id,
        );
        assert_eq!(PENDING_COUNT.load(Ordering::SeqCst), 0);

        // Pending removeAll.
        add_req(make_request("pend-2", content, trigger));
        send0_void(center, "removeAllPendingNotificationRequests");
        send1_void(
            center,
            "getPendingNotificationRequestsWithCompletionHandler:",
            &*pending_block as *const TestGlobalBlock as Id,
        );
        assert_eq!(PENDING_COUNT.load(Ordering::SeqCst), 0);

        objc::arc::release(content);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn dbus_backend_degrades_gracefully_when_bus_is_unavailable() {
        let dbus = Arc::new(DbusBackend::for_address(
            "unix:path=/tmp/rosemary-nonexistent-dbus-test.sock",
        ));
        let _guard = TestGuard::with_backend(dbus.clone());
        let pool = objc::arc::pool_push();

        let payload = DesktopNotification {
            app_name: "TestApp".to_string(),
            replaces_id: 0,
            summary: "Offline".to_string(),
            body: "No session bus".to_string(),
            desktop_entry: Some("com.example.TestApp".to_string()),
            urgency: URGENCY_NORMAL,
            expire_timeout: EXPIRE_TIMEOUT_DEFAULT,
        };
        // Must return None cleanly without panicking or hanging.
        assert_eq!(dbus.notify(&payload), None);
        dbus.close(1);

        // Both centers continue tracking notifications cleanly when D-Bus is unavailable.
        let ns_center = send0_id(
            objc::class::ptr(class(c"NSUserNotificationCenter")) as Id,
            "defaultUserNotificationCenter",
        );
        let notif = alloc_init(c"NSUserNotification");
        send1_void(notif, "setTitle:", ns_str("Still tracked"));
        send1_void(ns_center, "deliverNotification:", notif);
        assert!(send0_bool(notif, "delivered"));
        assert_eq!(
            ns_array_len(send0_id(ns_center, "deliveredNotifications")),
            1
        );
        send0_void(ns_center, "removeAllDeliveredNotifications");

        objc::arc::release(notif);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn dbus_hints_map_urgency_and_desktop_entry() {
        let with_entry = DesktopNotification {
            app_name: "MyApp".to_string(),
            replaces_id: 0,
            summary: "Hi".to_string(),
            body: String::new(),
            desktop_entry: Some("com.example.MyApp".to_string()),
            urgency: URGENCY_CRITICAL,
            expire_timeout: EXPIRE_TIMEOUT_DEFAULT,
        };
        let hints = build_dbus_hints(&with_entry);
        assert_eq!(hints.get("urgency"), Some(&Value::U8(URGENCY_CRITICAL)));
        assert_eq!(
            hints.get("desktop-entry"),
            Some(&Value::from("com.example.MyApp"))
        );

        let without_entry = DesktopNotification {
            desktop_entry: None,
            urgency: URGENCY_LOW,
            ..with_entry
        };
        let hints = build_dbus_hints(&without_entry);
        assert_eq!(hints.get("urgency"), Some(&Value::U8(URGENCY_LOW)));
        assert!(!hints.contains_key("desktop-entry"));
    }

    #[test]
    fn framework_exports_register_all_classes_and_constants() {
        crate::bootstrap();
        let ns_syms = ns_data_symbols();
        for name in NS_CLASSES {
            let cls_sym = format!("_OBJC_CLASS_$_{name}");
            assert!(
                ns_syms.iter().any(|(s, a)| s == &cls_sym && *a != 0),
                "missing {cls_sym}"
            );
        }

        let un_syms = un_data_symbols();
        for name in UN_CLASSES {
            let cls_sym = format!("_OBJC_CLASS_$_{name}");
            assert!(
                un_syms.iter().any(|(s, a)| s == &cls_sym && *a != 0),
                "missing {cls_sym}"
            );
        }
        for (sym, _) in UN_STRING_GLOBALS {
            assert!(
                un_syms.iter().any(|(s, a)| s == sym && *a != 0),
                "missing {sym}"
            );
        }
    }

    #[test]
    fn ns_center_nil_identifier_notifications_are_tracked_independently() {
        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock.clone());
        let pool = objc::arc::pool_push();

        let center = send0_id(
            objc::class::ptr(class(c"NSUserNotificationCenter")) as Id,
            "defaultUserNotificationCenter",
        );

        let a = alloc_init(c"NSUserNotification");
        send1_void(a, "setTitle:", ns_str("First"));
        let b = alloc_init(c"NSUserNotification");
        send1_void(b, "setTitle:", ns_str("Second"));

        send1_void(center, "deliverNotification:", a);
        send1_void(center, "deliverNotification:", b);

        assert_eq!(ns_array_len(send0_id(center, "deliveredNotifications")), 2);
        let delivered = mock.delivered();
        assert_eq!(delivered.len(), 2);
        assert_eq!(delivered[0].replaces_id, 0);
        assert_eq!(delivered[1].replaces_id, 0);

        send1_void(center, "removeDeliveredNotification:", a);
        assert!(!send0_bool(a, "delivered"));
        assert!(send0_bool(b, "delivered"));
        assert_eq!(mock.closed(), vec![101]);
        assert_eq!(ns_array_len(send0_id(center, "deliveredNotifications")), 1);

        objc::arc::release(a);
        objc::arc::release(b);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn ns_center_delegate_defaults_should_present_to_yes_when_unimplemented() {
        static DID_DELIVER: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn did_deliver(_self: Id, _sel: Sel, _center: Id, _notif: Id) {
            DID_DELIVER.fetch_add(1, Ordering::SeqCst);
        }

        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock.clone());
        let pool = objc::arc::pool_push();

        DID_DELIVER.store(0, Ordering::SeqCst);
        let delegate_cls =
            corefoundation::base::abstract_class(c"RosemaryTestPartialNsNotifDelegate", None);
        methods!(delegate_cls, {
            "userNotificationCenter:didDeliverNotification:" => did_deliver, c"v32@0:8@16@24";
        });
        let delegate = objc::object::create_instance(delegate_cls, 0);

        let center = send0_id(
            objc::class::ptr(class(c"NSUserNotificationCenter")) as Id,
            "defaultUserNotificationCenter",
        );
        send1_void(center, "setDelegate:", delegate);

        let notif = alloc_init(c"NSUserNotification");
        send1_void(notif, "setTitle:", ns_str("Default Present"));
        send1_void(center, "deliverNotification:", notif);

        assert_eq!(DID_DELIVER.load(Ordering::SeqCst), 1);
        assert_eq!(mock.delivered().len(), 1);
        assert!(send0_bool(notif, "isPresented"));

        send1_void(center, "setDelegate:", std::ptr::null_mut());
        objc::arc::release(notif);
        objc::arc::release(delegate);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn ns_user_notification_copy_preserves_fields() {
        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock);
        let pool = objc::arc::pool_push();

        let original = alloc_init(c"NSUserNotification");
        send1_void(original, "setTitle:", ns_str("Title"));
        send1_void(original, "setInformativeText:", ns_str("Body"));
        send1_void(original, "setIdentifier:", ns_str("copy-id"));
        send1_bool_void(original, "setHasActionButton:", false);

        let copy = send0_id(original, "copy");
        assert_ne!(copy, original);
        assert_eq!(string_of(send0_id(copy, "title")), "Title");
        assert_eq!(string_of(send0_id(copy, "informativeText")), "Body");
        assert_eq!(string_of(send0_id(copy, "identifier")), "copy-id");
        assert!(!send0_bool(copy, "hasActionButton"));

        objc::arc::release(copy);
        objc::arc::release(original);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn un_center_handles_nil_blocks_defaults_and_delivered_notification_fields() {
        static FIRST_ID_MATCHED: AtomicBool = AtomicBool::new(false);
        static FIRST_HAS_DATE: AtomicBool = AtomicBool::new(false);

        unsafe extern "C" fn inspect_delivered(_block: Id, notifications: Id) {
            // SAFETY: `notifications` is an `NSArray<UNNotification *>`.
            let items = unsafe { foundation::elements_of(notifications) }.unwrap_or_default();
            if let Some(&first) = items.first() {
                let first = first as Id;
                let date = send0_id(first, "date");
                let req = send0_id(first, "request");
                let id = string_of(send0_id(req, "identifier"));
                FIRST_HAS_DATE.store(!date.is_null(), Ordering::SeqCst);
                FIRST_ID_MATCHED.store(id == "inspect-1", Ordering::SeqCst);
            }
        }

        let mock = MockBackend::new();
        let _guard = TestGuard::with_backend(mock.clone());
        let pool = objc::arc::pool_push();

        FIRST_ID_MATCHED.store(false, Ordering::SeqCst);
        FIRST_HAS_DATE.store(false, Ordering::SeqCst);

        // Verify defaults on a fresh UNMutableNotificationContent.
        let content = alloc_init(c"UNMutableNotificationContent");
        assert_eq!(string_of(send0_id(content, "title")), "");
        assert_eq!(string_of(send0_id(content, "subtitle")), "");
        assert_eq!(string_of(send0_id(content, "body")), "");
        assert_eq!(string_of(send0_id(content, "categoryIdentifier")), "");
        assert_eq!(string_of(send0_id(content, "threadIdentifier")), "");
        assert!(send0_id(content, "badge").is_null());
        assert!(send0_id(content, "sound").is_null());
        assert!(!send0_id(content, "userInfo").is_null());

        let center = send0_id(
            objc::class::ptr(class(c"UNUserNotificationCenter")) as Id,
            "currentNotificationCenter",
        );

        // Nil completion handlers must not crash.
        unsafe {
            let auth: unsafe extern "C" fn(Id, Sel, usize, Id) =
                std::mem::transmute(objc::msg::entry());
            auth(
                center,
                objc::sel::get("requestAuthorizationWithOptions:completionHandler:"),
                0x7,
                std::ptr::null_mut(),
            );
        }
        send1_void(
            center,
            "getNotificationSettingsWithCompletionHandler:",
            std::ptr::null_mut(),
        );

        send1_void(content, "setTitle:", ns_str("Inspectable"));
        let req_cls = objc::class::ptr(class(c"UNNotificationRequest")) as Id;
        let req = unsafe {
            let f: unsafe extern "C" fn(Id, Sel, Id, Id, Id) -> Id =
                std::mem::transmute(objc::msg::entry());
            f(
                req_cls,
                objc::sel::get("requestWithIdentifier:content:trigger:"),
                ns_str("inspect-1"),
                content,
                std::ptr::null_mut(),
            )
        };
        unsafe {
            let add: unsafe extern "C" fn(Id, Sel, Id, Id) =
                std::mem::transmute(objc::msg::entry());
            add(
                center,
                objc::sel::get("addNotificationRequest:withCompletionHandler:"),
                req,
                std::ptr::null_mut(),
            );
        }

        let inspect_block = make_block(inspect_delivered as *const c_void);
        send1_void(
            center,
            "getDeliveredNotificationsWithCompletionHandler:",
            &*inspect_block as *const TestGlobalBlock as Id,
        );
        assert!(FIRST_HAS_DATE.load(Ordering::SeqCst));
        assert!(FIRST_ID_MATCHED.load(Ordering::SeqCst));

        objc::arc::release(content);
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn un_center_degrades_gracefully_when_dbus_unavailable() {
        static COMPLETED: AtomicBool = AtomicBool::new(false);
        static ERROR_WAS_NIL: AtomicBool = AtomicBool::new(false);

        unsafe extern "C" fn on_add(_block: Id, error: Id) {
            COMPLETED.store(true, Ordering::SeqCst);
            ERROR_WAS_NIL.store(error.is_null(), Ordering::SeqCst);
        }

        let dbus = Arc::new(DbusBackend::for_address(
            "unix:path=/tmp/rosemary-nonexistent-un-dbus-test.sock",
        ));
        let _guard = TestGuard::with_backend(dbus);
        let pool = objc::arc::pool_push();

        COMPLETED.store(false, Ordering::SeqCst);
        ERROR_WAS_NIL.store(false, Ordering::SeqCst);

        let center = send0_id(
            objc::class::ptr(class(c"UNUserNotificationCenter")) as Id,
            "currentNotificationCenter",
        );
        let content = alloc_init(c"UNMutableNotificationContent");
        send1_void(content, "setTitle:", ns_str("Offline UN"));
        let req_cls = objc::class::ptr(class(c"UNNotificationRequest")) as Id;
        let req = unsafe {
            let f: unsafe extern "C" fn(Id, Sel, Id, Id, Id) -> Id =
                std::mem::transmute(objc::msg::entry());
            f(
                req_cls,
                objc::sel::get("requestWithIdentifier:content:trigger:"),
                ns_str("offline-un-1"),
                content,
                std::ptr::null_mut(),
            )
        };
        let block = make_block(on_add as *const c_void);
        unsafe {
            let add: unsafe extern "C" fn(Id, Sel, Id, Id) =
                std::mem::transmute(objc::msg::entry());
            add(
                center,
                objc::sel::get("addNotificationRequest:withCompletionHandler:"),
                req,
                &*block as *const TestGlobalBlock as Id,
            );
        }
        assert!(COMPLETED.load(Ordering::SeqCst));
        assert!(ERROR_WAS_NIL.load(Ordering::SeqCst));
        send0_void(center, "removeAllDeliveredNotifications");

        objc::arc::release(content);
        objc::arc::pool_pop(pool);
    }
}
