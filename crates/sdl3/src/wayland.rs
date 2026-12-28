//! Left-button presses on SDL's Wayland surfaces, seen through a `wl_pointer`
//! of this crate's own.
//!
//! A press in a region SDL's hit test calls draggable goes straight to the
//! compositor as an interactive move, and SDL reports nothing of it - so a
//! double click on a client-side titlebar would never be seen. Every
//! `wl_pointer` of a seat gets the seat's events, so a second one on SDL's
//! display sees the presses SDL keeps to itself. Its events arrive on the
//! display's default queue, which SDL dispatches while pumping events.
//!
//! The same pointers say which surface the pointer is over and where, whether a
//! scroll came from a wheel and which gesture phase it is in (see
//! [`take_scroll_meta`]), and can be warped through a momentary pointer lock
//! (see [`warp_through_lock`]).

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};

/// Where a scroll event sits in a touchpad's gesture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScrollPhase {
    /// A wheel notch, or a scroll outside any tracked gesture.
    #[default]
    None,
    Began,
    Changed,
    Ended,
}

/// What Wayland's `wl_pointer` said of one scroll event that SDL drops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrollMeta {
    /// Whether the scroll came from fingers or another continuous surface
    /// rather than a wheel's notches.
    pub precise: bool,
    pub phase: ScrollPhase,
}

/// What a pointer did that SDL may not report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointerEvent {
    /// The left button went down.
    Press {
        /// The `wl_surface` it landed on.
        surface: usize,
        /// Surface-local, which is SDL's window coordinates.
        x: f32,
        y: f32,
        /// The compositor's timestamp, in milliseconds.
        time: u32,
    },
    /// The left button came up over one of the client's surfaces. A
    /// compositor moving a window keeps this to itself.
    Release,
    /// The pointer came onto `surface`, which is also how a compositor hands
    /// the pointer back after moving a window.
    Enter { surface: usize },
}

#[allow(non_snake_case)]
struct Client {
    wl_proxy_marshal_flags:
        unsafe extern "C" fn(*mut c_void, u32, *const c_void, u32, u32, ...) -> *mut c_void,
    wl_proxy_add_listener: unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int,
    wl_proxy_get_version: unsafe extern "C" fn(*mut c_void) -> u32,
    wl_proxy_create_wrapper: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    wl_proxy_wrapper_destroy: unsafe extern "C" fn(*mut c_void),
    wl_proxy_set_queue: unsafe extern "C" fn(*mut c_void, *mut c_void),
    wl_proxy_destroy: unsafe extern "C" fn(*mut c_void),
    wl_display_create_queue: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    wl_display_roundtrip_queue: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    wl_registry_interface: *const c_void,
    wl_seat_interface: *const c_void,
    wl_pointer_interface: *const c_void,
    wl_compositor_interface: *const c_void,
    wl_region_interface: *const c_void,
}

/// `struct wl_message`.
#[repr(C)]
struct Message {
    name: *const c_char,
    signature: *const c_char,
    types: *const *const Interface,
}

/// `struct wl_interface`.
#[repr(C)]
struct Interface {
    name: *const c_char,
    version: c_int,
    method_count: c_int,
    methods: *const Message,
    event_count: c_int,
    events: *const Message,
}

#[repr(transparent)]
struct Types<const N: usize>([*const Interface; N]);

// SAFETY: immutable descriptions pointing only at other statics, the shape
// wayland-scanner emits as plain C globals.
unsafe impl Sync for Message {}
unsafe impl Sync for Interface {}
unsafe impl<const N: usize> Sync for Types<N> {}

const NO_TYPES: *const *const Interface = std::ptr::null();

/// `zwp_pointer_constraints_v1`. SDL builds its copy with hidden visibility.
/// Object arguments are untyped: libwayland reads a request's types only to
/// name a new object in `WAYLAND_DEBUG` output.
static POINTER_CONSTRAINTS_INTERFACE: Interface = Interface {
    name: c"zwp_pointer_constraints_v1".as_ptr(),
    version: 1,
    method_count: 3,
    methods: (&raw const POINTER_CONSTRAINTS_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static POINTER_CONSTRAINTS_REQUESTS: [Message; 3] = [
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"lock_pointer".as_ptr(),
        signature: c"noo?ou".as_ptr(),
        types: (&raw const LOCK_POINTER_TYPES).cast(),
    },
    Message {
        name: c"confine_pointer".as_ptr(),
        signature: c"noo?ou".as_ptr(),
        types: (&raw const UNTYPED_FIVE).cast(),
    },
];
static LOCK_POINTER_TYPES: Types<5> = Types([
    &raw const LOCKED_POINTER_INTERFACE,
    std::ptr::null(),
    std::ptr::null(),
    std::ptr::null(),
    std::ptr::null(),
]);
static UNTYPED_FIVE: Types<5> = Types([std::ptr::null(); 5]);

/// `zwp_locked_pointer_v1`. Its events are described so libwayland can
/// discard the ones that arrive after the proxy is gone.
static LOCKED_POINTER_INTERFACE: Interface = Interface {
    name: c"zwp_locked_pointer_v1".as_ptr(),
    version: 1,
    method_count: 3,
    methods: (&raw const LOCKED_POINTER_REQUESTS).cast(),
    event_count: 2,
    events: (&raw const LOCKED_POINTER_EVENTS).cast(),
};
static LOCKED_POINTER_REQUESTS: [Message; 3] = [
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"set_cursor_position_hint".as_ptr(),
        signature: c"ff".as_ptr(),
        types: (&raw const UNTYPED_PAIR).cast(),
    },
    Message {
        name: c"set_region".as_ptr(),
        signature: c"?o".as_ptr(),
        types: (&raw const UNTYPED_PAIR).cast(),
    },
];
static LOCKED_POINTER_EVENTS: [Message; 2] = [
    Message {
        name: c"locked".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"unlocked".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
];
static UNTYPED_PAIR: Types<2> = Types([std::ptr::null(); 2]);

/// `org_kde_kwin_appmenu_manager`, KWin's way for a surface to name the
/// dbusmenu object that holds its window's menus.
static APPMENU_MANAGER_INTERFACE: Interface = Interface {
    name: c"org_kde_kwin_appmenu_manager".as_ptr(),
    version: 2,
    method_count: 2,
    methods: (&raw const APPMENU_MANAGER_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static APPMENU_MANAGER_REQUESTS: [Message; 2] = [
    Message {
        name: c"create".as_ptr(),
        signature: c"no".as_ptr(),
        types: (&raw const APPMENU_CREATE_TYPES).cast(),
    },
    Message {
        name: c"release".as_ptr(),
        signature: c"2".as_ptr(),
        types: NO_TYPES,
    },
];
static APPMENU_CREATE_TYPES: Types<2> = Types([&raw const APPMENU_INTERFACE, std::ptr::null()]);

/// `org_kde_kwin_appmenu`.
static APPMENU_INTERFACE: Interface = Interface {
    name: c"org_kde_kwin_appmenu".as_ptr(),
    version: 2,
    method_count: 2,
    methods: (&raw const APPMENU_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static APPMENU_REQUESTS: [Message; 2] = [
    Message {
        name: c"set_address".as_ptr(),
        signature: c"ss".as_ptr(),
        types: (&raw const UNTYPED_PAIR).cast(),
    },
    Message {
        name: c"release".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
];

static UNTYPED_SINGLE: Types<1> = Types([std::ptr::null()]);

/// `ext_background_effect_manager_v1` (Wayland staging background blur).
static EXT_BACKGROUND_EFFECT_MANAGER_V1_INTERFACE: Interface = Interface {
    name: c"ext_background_effect_manager_v1".as_ptr(),
    version: 1,
    method_count: 2,
    methods: (&raw const EXT_BACKGROUND_EFFECT_MANAGER_V1_REQUESTS).cast(),
    event_count: 1,
    events: (&raw const EXT_BACKGROUND_EFFECT_MANAGER_V1_EVENTS).cast(),
};
static EXT_BACKGROUND_EFFECT_MANAGER_V1_REQUESTS: [Message; 2] = [
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"get_background_effect".as_ptr(),
        signature: c"no".as_ptr(),
        types: (&raw const EXT_BACKGROUND_EFFECT_GET_TYPES).cast(),
    },
];
static EXT_BACKGROUND_EFFECT_MANAGER_V1_EVENTS: [Message; 1] = [Message {
    name: c"capabilities".as_ptr(),
    signature: c"u".as_ptr(),
    types: (&raw const UNTYPED_SINGLE).cast(),
}];
static EXT_BACKGROUND_EFFECT_GET_TYPES: Types<2> = Types([
    &raw const EXT_BACKGROUND_EFFECT_SURFACE_V1_INTERFACE,
    std::ptr::null(),
]);

/// `ext_background_effect_surface_v1`.
static EXT_BACKGROUND_EFFECT_SURFACE_V1_INTERFACE: Interface = Interface {
    name: c"ext_background_effect_surface_v1".as_ptr(),
    version: 1,
    method_count: 2,
    methods: (&raw const EXT_BACKGROUND_EFFECT_SURFACE_V1_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static EXT_BACKGROUND_EFFECT_SURFACE_V1_REQUESTS: [Message; 2] = [
    Message {
        name: c"destroy".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"set_blur_region".as_ptr(),
        signature: c"?o".as_ptr(),
        types: (&raw const UNTYPED_SINGLE).cast(),
    },
];

/// `org_kde_kwin_blur_manager`, KWin / Hyprland background blur fallback.
static KWIN_BLUR_MANAGER_INTERFACE: Interface = Interface {
    name: c"org_kde_kwin_blur_manager".as_ptr(),
    version: 1,
    method_count: 2,
    methods: (&raw const KWIN_BLUR_MANAGER_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static KWIN_BLUR_MANAGER_REQUESTS: [Message; 2] = [
    Message {
        name: c"create".as_ptr(),
        signature: c"no".as_ptr(),
        types: (&raw const KWIN_BLUR_CREATE_TYPES).cast(),
    },
    Message {
        name: c"unset".as_ptr(),
        signature: c"o".as_ptr(),
        types: (&raw const UNTYPED_SINGLE).cast(),
    },
];
static KWIN_BLUR_CREATE_TYPES: Types<2> =
    Types([&raw const KWIN_BLUR_INTERFACE, std::ptr::null()]);

/// `org_kde_kwin_blur`.
static KWIN_BLUR_INTERFACE: Interface = Interface {
    name: c"org_kde_kwin_blur".as_ptr(),
    version: 1,
    method_count: 3,
    methods: (&raw const KWIN_BLUR_REQUESTS).cast(),
    event_count: 0,
    events: std::ptr::null(),
};
static KWIN_BLUR_REQUESTS: [Message; 3] = [
    Message {
        name: c"commit".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
    Message {
        name: c"set_region".as_ptr(),
        signature: c"?o".as_ptr(),
        types: (&raw const UNTYPED_SINGLE).cast(),
    },
    Message {
        name: c"release".as_ptr(),
        signature: c"".as_ptr(),
        types: NO_TYPES,
    },
];

// SAFETY: function pointers and pointers to libwayland's static interface
// descriptions.
unsafe impl Send for Client {}
unsafe impl Sync for Client {}

fn client() -> Option<&'static Client> {
    static CLIENT: OnceLock<Option<Client>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            // SAFETY: a NUL-terminated soname. SDL has it loaded already when
            // it runs on Wayland; never closed, as with every other `dlopen`
            // in this crate.
            let handle = unsafe {
                libc::dlopen(
                    c"libwayland-client.so.0".as_ptr(),
                    libc::RTLD_LAZY | libc::RTLD_GLOBAL,
                )
            };
            if handle.is_null() {
                return None;
            }
            let symbol = |name: &CStr| {
                // SAFETY: a handle from `dlopen` and a NUL-terminated name.
                let found = unsafe { libc::dlsym(handle, name.as_ptr()) };
                (!found.is_null()).then_some(found)
            };
            // SAFETY: each is the prototype wayland-client.h declares.
            unsafe {
                Some(Client {
                    wl_proxy_marshal_flags: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(
                            *mut c_void,
                            u32,
                            *const c_void,
                            u32,
                            u32,
                            ...
                        ) -> *mut c_void,
                    >(symbol(
                        c"wl_proxy_marshal_flags",
                    )?),
                    wl_proxy_add_listener: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int,
                    >(symbol(c"wl_proxy_add_listener")?),
                    wl_proxy_get_version: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void) -> u32,
                    >(symbol(c"wl_proxy_get_version")?),
                    wl_proxy_create_wrapper: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void) -> *mut c_void,
                    >(symbol(
                        c"wl_proxy_create_wrapper",
                    )?),
                    wl_proxy_wrapper_destroy: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void),
                    >(symbol(
                        c"wl_proxy_wrapper_destroy",
                    )?),
                    wl_proxy_set_queue: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void, *mut c_void),
                    >(symbol(c"wl_proxy_set_queue")?),
                    wl_proxy_destroy: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void),
                    >(symbol(c"wl_proxy_destroy")?),
                    wl_display_create_queue: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void) -> *mut c_void,
                    >(symbol(
                        c"wl_display_create_queue",
                    )?),
                    wl_display_roundtrip_queue: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
                    >(symbol(
                        c"wl_display_roundtrip_queue",
                    )?),
                    wl_registry_interface: symbol(c"wl_registry_interface")?,
                    wl_seat_interface: symbol(c"wl_seat_interface")?,
                    wl_pointer_interface: symbol(c"wl_pointer_interface")?,
                    wl_compositor_interface: symbol(c"wl_compositor_interface")?,
                    wl_region_interface: symbol(c"wl_region_interface")?,
                })
            }
        })
        .as_ref()
}

const WL_DISPLAY_GET_REGISTRY: u32 = 1;
const WL_REGISTRY_BIND: u32 = 0;
const WL_SEAT_GET_POINTER: u32 = 0;
const WL_COMPOSITOR_CREATE_REGION: u32 = 1;
const WL_REGION_DESTROY: u32 = 0;
const WL_REGION_ADD: u32 = 1;
const WL_SURFACE_SET_OPAQUE_REGION: u32 = 4;
const WL_SURFACE_SET_INPUT_REGION: u32 = 5;
const WL_SURFACE_COMMIT: u32 = 6;
const WL_MARSHAL_FLAG_DESTROY: u32 = 1;
const ORG_KDE_KWIN_APPMENU_MANAGER_CREATE: u32 = 0;
const ORG_KDE_KWIN_APPMENU_SET_ADDRESS: u32 = 0;
const ORG_KDE_KWIN_APPMENU_RELEASE: u32 = 1;
const EXT_BACKGROUND_EFFECT_MANAGER_V1_GET_BACKGROUND_EFFECT: u32 = 1;
const EXT_BACKGROUND_EFFECT_CAPABILITY_BLUR: u32 = 1 << 0;
const EXT_BACKGROUND_EFFECT_SURFACE_V1_DESTROY: u32 = 0;
const EXT_BACKGROUND_EFFECT_SURFACE_V1_SET_BLUR_REGION: u32 = 1;
const ORG_KDE_KWIN_BLUR_MANAGER_CREATE: u32 = 0;
const ORG_KDE_KWIN_BLUR_MANAGER_UNSET: u32 = 1;
const ORG_KDE_KWIN_BLUR_COMMIT: u32 = 0;
const ORG_KDE_KWIN_BLUR_SET_REGION: u32 = 1;
const ORG_KDE_KWIN_BLUR_RELEASE: u32 = 2;
const ZWP_POINTER_CONSTRAINTS_V1_LOCK_POINTER: u32 = 1;
const ZWP_POINTER_CONSTRAINTS_V1_LIFETIME_ONESHOT: u32 = 1;
const ZWP_LOCKED_POINTER_V1_DESTROY: u32 = 0;
const ZWP_LOCKED_POINTER_V1_SET_CURSOR_POSITION_HINT: u32 = 1;
const WL_SEAT_CAPABILITY_POINTER: u32 = 1;
/// The first `wl_seat` version whose pointers say what a scroll came from.
const WL_SEAT_AXIS_SOURCE_VERSION: u32 = 5;
const WL_POINTER_AXIS_SOURCE_FINGER: u32 = 1;
const WL_POINTER_AXIS_SOURCE_CONTINUOUS: u32 = 2;
const AXIS_VERTICAL: u8 = 1 << 0;
const AXIS_HORIZONTAL: u8 = 1 << 1;
const MAX_QUEUED_SCROLLS: usize = 64;
const BTN_LEFT: u32 = 0x110;
const PRESSED: u32 = 1;

fn axis_bit(axis: u32) -> u8 {
    match axis {
        0 => AXIS_VERTICAL,
        1 => AXIS_HORIZONTAL,
        _ => 0,
    }
}

/// What a pointer's events up to its next `frame` say of a scroll.
#[derive(Default)]
struct ScrollGroup {
    source: Option<u32>,
    /// Axes that carried a non-zero scroll distance in this frame.
    nonzero_axes: u8,
    /// Axes whose scroll ended in this frame (`wl_pointer.axis_stop`).
    stopped_axes: u8,
}

impl ScrollGroup {
    fn note_axis(&mut self, axis: u32, value: i32) {
        if value != 0 {
            self.nonzero_axes |= axis_bit(axis);
        }
    }

    fn note_source(&mut self, source: u32) {
        self.source = Some(source);
    }

    fn note_stop(&mut self, axis: u32) {
        self.stopped_axes |= axis_bit(axis);
    }

    /// Commit one `wl_pointer.frame` against `active_axes`.
    ///
    /// Returns the metadata for the scroll event SDL will emit for this frame
    /// (only when a non-zero axis moved, matching `SDL_SendMouseWheel`), and
    /// whether a precise scroll gesture ended on this frame.
    fn finish(&mut self, active_axes: &mut u8) -> (Option<ScrollMeta>, bool) {
        let group = std::mem::take(self);
        if group.nonzero_axes != 0 {
            let precise = matches!(
                group.source,
                Some(WL_POINTER_AXIS_SOURCE_FINGER | WL_POINTER_AXIS_SOURCE_CONTINUOUS)
            );
            if precise {
                let was_active = *active_axes != 0;
                *active_axes = (*active_axes | group.nonzero_axes) & !group.stopped_axes;
                let phase = match was_active {
                    true => ScrollPhase::Changed,
                    false => ScrollPhase::Began,
                };
                let ended = *active_axes == 0;
                (Some(ScrollMeta { precise: true, phase }), ended)
            } else {
                *active_axes = 0;
                (
                    Some(ScrollMeta {
                        precise: false,
                        phase: ScrollPhase::None,
                    }),
                    false,
                )
            }
        } else if group.stopped_axes != 0 {
            let was_active = *active_axes != 0;
            *active_axes &= !group.stopped_axes;
            (None, was_active && *active_axes == 0)
        } else {
            (None, false)
        }
    }
}

/// A `wl_pointer` of this crate's.
struct Pointer {
    seat: usize,
    proxy: usize,
    scroll: ScrollGroup,
    /// Axes currently inside an active precise (finger/continuous) scroll.
    active_axes: u8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlurBackend {
    ExtBackgroundEffect,
    KwinBlur,
}

#[derive(Clone, Copy)]
struct BlurSurface {
    backend: BlurBackend,
    proxy: usize,
}

#[derive(Default)]
struct State {
    /// The surface each of this crate's pointers is over, by pointer.
    focus: Vec<(usize, usize, f32, f32)>,
    /// The pointer of each seat which has one.
    pointers: Vec<Pointer>,
    /// Per-event scroll metadata queued 1:1 with SDL's non-zero wheel events.
    scrolls: VecDeque<ScrollMeta>,
    /// Fallback metadata when SDL delivers a wheel event with no queued entry.
    last_scroll: ScrollMeta,
    /// Whether a precise scroll gesture ended after the last queued scroll.
    scroll_ended: bool,
    /// The display's `zwp_pointer_constraints_v1`, once bound.
    constraints: usize,
    /// The display's `wl_compositor`, once bound.
    compositor: usize,
    /// The display's `ext_background_effect_manager_v1`, once bound.
    background_effect_manager: usize,
    /// Capability bitmask advertised by `ext_background_effect_manager_v1`.
    background_effect_caps: u32,
    /// Whether `ext_background_effect_manager_v1.capabilities` has arrived.
    background_effect_caps_known: bool,
    /// The display's `org_kde_kwin_blur_manager`, once bound.
    kwin_blur_manager: usize,
    /// Active blur proxy per `wl_surface` address.
    blur_surfaces: std::collections::HashMap<usize, BlurSurface>,
    /// Surfaces a pointer came onto since [`take_entered`] last asked.
    entered: Vec<usize>,
    events: Vec<PointerEvent>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(state.get_or_insert_with(State::default))
}

/// Start watching `display`'s pointers. Only the first display is watched:
/// SDL has one.
pub fn watch(display: *mut c_void) {
    static WATCHED: OnceLock<()> = OnceLock::new();
    if display.is_null() || WATCHED.get().is_some() {
        return;
    }
    WATCHED.get_or_init(|| ());
    let Some(client) = client() else {
        return;
    };
    // SAFETY: SDL's live display; `wl_display_get_registry` spelled as the
    // header's inline wrapper spells it.
    unsafe {
        let registry = (client.wl_proxy_marshal_flags)(
            display,
            WL_DISPLAY_GET_REGISTRY,
            client.wl_registry_interface,
            (client.wl_proxy_get_version)(display),
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if registry.is_null() {
            return;
        }
        (client.wl_proxy_add_listener)(
            registry,
            (&raw const REGISTRY_LISTENER).cast(),
            std::ptr::null_mut(),
        );
    }
}

/// The surfaces a pointer came onto since the last call, each once.
///
/// Apart from [`take_events`], which belongs to the titlebar. SDL reports no
/// entry of its own for a relative-mode window it still counts as the mouse
/// focus.
pub fn take_entered() -> Vec<usize> {
    with_state(|state| std::mem::take(&mut state.entered))
}

/// Metadata for the next Wayland scroll event, in arrival order.
///
/// Each non-zero `wl_pointer.frame` pushes one entry matching the
/// `SDL_EVENT_MOUSE_WHEEL` SDL queues for it, so mixed wheel and touchpad
/// scrolls pumped together keep their own precision and gesture phase.
pub fn take_scroll_meta() -> ScrollMeta {
    with_state(|state| state.scrolls.pop_front().unwrap_or(state.last_scroll))
}

/// Whether a precise scroll gesture ended once every queued scroll from it has
/// been taken by [`take_scroll_meta`].
pub fn take_scroll_end() -> bool {
    with_state(|state| state.scrolls.is_empty() && std::mem::replace(&mut state.scroll_ended, false))
}

/// Where a pointer is on `surface`, surface-local, or `None` when none is
/// over it. A locked pointer stays where it was locked, and so does this.
pub fn pointer_at(surface: *mut c_void) -> Option<(f32, f32)> {
    with_state(|state| {
        state
            .focus
            .iter()
            .find(|focus| focus.1 == surface as usize)
            .map(|focus| (focus.2, focus.3))
    })
}

/// Whether the compositor offers `zwp_pointer_constraints_v1`.
pub fn has_pointer_constraints() -> bool {
    with_state(|state| state.constraints != 0)
}

/// Whether the compositor offers a background blur protocol
/// (`ext_background_effect_v1` with blur capability, or `org_kde_kwin_blur_manager`).
pub fn has_background_blur() -> bool {
    with_state(|state| {
        let ext_ok = state.background_effect_manager != 0
            && (!state.background_effect_caps_known
                || state.background_effect_caps & EXT_BACKGROUND_EFFECT_CAPABILITY_BLUR != 0);
        ext_ok || state.kwin_blur_manager != 0
    })
}

/// Apply Wayland compositor background blur to `regions` (each `(x, y, w, h)`
/// in surface-local coordinates) on `surface`, or clear blur when `regions` has
/// no non-empty rectangles.
///
/// Prefers `ext_background_effect_v1` and falls back to `org_kde_kwin_blur_manager`.
/// Returns `false` if libwayland is unavailable, `surface` is null, or neither
/// blur protocol (nor `wl_compositor` when setting non-empty regions) is bound.
pub(crate) fn set_blur_regions(surface: *mut c_void, regions: &[(i32, i32, i32, i32)]) -> bool {
    if surface.is_null() {
        return false;
    }
    let Some(client) = client() else {
        return false;
    };
    let valid: Vec<(i32, i32, i32, i32)> = regions
        .iter()
        .copied()
        .filter(|&(_, _, w, h)| w > 0 && h > 0)
        .collect();
    let key = surface as usize;
    let (compositor, ext_mgr, kwin_mgr, existing) = with_state(|state| {
        let ext_mgr = if state.background_effect_manager != 0
            && (!state.background_effect_caps_known
                || state.background_effect_caps & EXT_BACKGROUND_EFFECT_CAPABILITY_BLUR != 0)
        {
            state.background_effect_manager
        } else {
            0
        };
        (
            state.compositor,
            ext_mgr,
            state.kwin_blur_manager,
            state.blur_surfaces.get(&key).copied(),
        )
    });

    if valid.is_empty() {
        let Some(existing) = existing else {
            return ext_mgr != 0 || kwin_mgr != 0;
        };
        with_state(|state| {
            state.blur_surfaces.remove(&key);
        });
        let _commits = crate::compositor::guard();
        // SAFETY: live blur proxy and surface on SDL's display.
        unsafe {
            destroy_blur_proxy(client, existing, surface, kwin_mgr, true);
        }
        commit(surface);
        return true;
    }

    let backend = if ext_mgr != 0 {
        BlurBackend::ExtBackgroundEffect
    } else if kwin_mgr != 0 {
        BlurBackend::KwinBlur
    } else {
        return false;
    };
    if compositor == 0 {
        return false;
    }

    let _commits = crate::compositor::guard();
    // SAFETY: live compositor, blur manager, and surface on SDL's display.
    unsafe {
        let proxy = match existing {
            Some(old) if old.backend == backend => old.proxy as Proxy,
            Some(old) => {
                destroy_blur_proxy(client, old, surface, kwin_mgr, true);
                with_state(|state| {
                    state.blur_surfaces.remove(&key);
                });
                let created = create_blur_proxy(client, backend, ext_mgr, kwin_mgr, surface);
                if created.is_null() {
                    return false;
                }
                with_state(|state| {
                    state.blur_surfaces.insert(
                        key,
                        BlurSurface {
                            backend,
                            proxy: created as usize,
                        },
                    );
                });
                created
            }
            None => {
                let created = create_blur_proxy(client, backend, ext_mgr, kwin_mgr, surface);
                if created.is_null() {
                    return false;
                }
                with_state(|state| {
                    state.blur_surfaces.insert(
                        key,
                        BlurSurface {
                            backend,
                            proxy: created as usize,
                        },
                    );
                });
                created
            }
        };

        let compositor = compositor as Proxy;
        let region = (client.wl_proxy_marshal_flags)(
            compositor,
            WL_COMPOSITOR_CREATE_REGION,
            client.wl_region_interface,
            (client.wl_proxy_get_version)(compositor),
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if region.is_null() {
            return false;
        }
        let region_version = (client.wl_proxy_get_version)(region);
        for (x, y, w, h) in valid {
            (client.wl_proxy_marshal_flags)(
                region,
                WL_REGION_ADD,
                std::ptr::null(),
                region_version,
                0,
                x,
                y,
                w,
                h,
            );
        }

        let proxy_version = (client.wl_proxy_get_version)(proxy);
        match backend {
            BlurBackend::ExtBackgroundEffect => {
                (client.wl_proxy_marshal_flags)(
                    proxy,
                    EXT_BACKGROUND_EFFECT_SURFACE_V1_SET_BLUR_REGION,
                    std::ptr::null(),
                    proxy_version,
                    0,
                    region,
                );
            }
            BlurBackend::KwinBlur => {
                (client.wl_proxy_marshal_flags)(
                    proxy,
                    ORG_KDE_KWIN_BLUR_SET_REGION,
                    std::ptr::null(),
                    proxy_version,
                    0,
                    region,
                );
            }
        }
        // Both protocols copy the wl_region immediately.
        (client.wl_proxy_marshal_flags)(
            region,
            WL_REGION_DESTROY,
            std::ptr::null(),
            region_version,
            WL_MARSHAL_FLAG_DESTROY,
        );
        if backend == BlurBackend::KwinBlur {
            (client.wl_proxy_marshal_flags)(
                proxy,
                ORG_KDE_KWIN_BLUR_COMMIT,
                std::ptr::null(),
                proxy_version,
                0,
            );
        }
    }
    commit(surface);
    true
}

/// Destroy any cached per-surface Wayland extension proxies before SDL destroys
/// `surface`.
pub(crate) fn forget_surface(surface: *mut c_void) {
    if surface.is_null() {
        return;
    }
    let Some(client) = client() else {
        return;
    };
    let (existing, kwin_mgr) = with_state(|state| {
        (
            state.blur_surfaces.remove(&(surface as usize)),
            state.kwin_blur_manager,
        )
    });
    let Some(existing) = existing else {
        return;
    };
    let _commits = crate::compositor::guard();
    // SAFETY: called before SDL destroys `surface`.
    unsafe {
        destroy_blur_proxy(client, existing, surface, kwin_mgr, false);
    }
}

unsafe fn create_blur_proxy(
    client: &Client,
    backend: BlurBackend,
    ext_mgr: usize,
    kwin_mgr: usize,
    surface: Proxy,
) -> Proxy {
    match backend {
        BlurBackend::ExtBackgroundEffect => {
            let manager = ext_mgr as Proxy;
            unsafe {
                (client.wl_proxy_marshal_flags)(
                    manager,
                    EXT_BACKGROUND_EFFECT_MANAGER_V1_GET_BACKGROUND_EFFECT,
                    (&raw const EXT_BACKGROUND_EFFECT_SURFACE_V1_INTERFACE).cast(),
                    (client.wl_proxy_get_version)(manager),
                    0,
                    std::ptr::null_mut::<c_void>(),
                    surface,
                )
            }
        }
        BlurBackend::KwinBlur => {
            let manager = kwin_mgr as Proxy;
            unsafe {
                (client.wl_proxy_marshal_flags)(
                    manager,
                    ORG_KDE_KWIN_BLUR_MANAGER_CREATE,
                    (&raw const KWIN_BLUR_INTERFACE).cast(),
                    (client.wl_proxy_get_version)(manager),
                    0,
                    std::ptr::null_mut::<c_void>(),
                    surface,
                )
            }
        }
    }
}

unsafe fn destroy_blur_proxy(
    client: &Client,
    existing: BlurSurface,
    surface: Proxy,
    kwin_mgr: usize,
    clear_surface: bool,
) {
    let proxy = existing.proxy as Proxy;
    unsafe {
        let version = (client.wl_proxy_get_version)(proxy);
        match existing.backend {
            BlurBackend::ExtBackgroundEffect => {
                if clear_surface {
                    (client.wl_proxy_marshal_flags)(
                        proxy,
                        EXT_BACKGROUND_EFFECT_SURFACE_V1_SET_BLUR_REGION,
                        std::ptr::null(),
                        version,
                        0,
                        std::ptr::null_mut::<c_void>(),
                    );
                }
                (client.wl_proxy_marshal_flags)(
                    proxy,
                    EXT_BACKGROUND_EFFECT_SURFACE_V1_DESTROY,
                    std::ptr::null(),
                    version,
                    WL_MARSHAL_FLAG_DESTROY,
                );
            }
            BlurBackend::KwinBlur => {
                (client.wl_proxy_marshal_flags)(
                    proxy,
                    ORG_KDE_KWIN_BLUR_RELEASE,
                    std::ptr::null(),
                    version,
                    WL_MARSHAL_FLAG_DESTROY,
                );
                if clear_surface && kwin_mgr != 0 {
                    let manager = kwin_mgr as Proxy;
                    (client.wl_proxy_marshal_flags)(
                        manager,
                        ORG_KDE_KWIN_BLUR_MANAGER_UNSET,
                        std::ptr::null(),
                        (client.wl_proxy_get_version)(manager),
                        0,
                        surface,
                    );
                }
            }
        }
    }
}

/// Commit pending state on a live SDL surface, ordered against presentation.
pub(crate) fn commit(surface: *mut c_void) {
    let Some(client) = client() else {
        return;
    };
    let _commits = crate::compositor::guard();
    // SAFETY: the caller owns the live surface and this is wl_surface.commit.
    unsafe {
        (client.wl_proxy_marshal_flags)(
            surface,
            WL_SURFACE_COMMIT,
            std::ptr::null(),
            (client.wl_proxy_get_version)(surface),
            0,
        );
    }
}

/// Mark `rect` (surface-local) as opaque on `surface`, or clear the opaque
/// region when `None`. Takes effect at once rather than waiting for a new
/// buffer commit.
///
/// False when libwayland is unavailable or when setting a non-empty region
/// before the display's `wl_compositor` is bound.
pub(crate) fn set_opaque_region(surface: *mut c_void, rect: Option<crate::Rect>) -> bool {
    let Some(client) = client() else {
        return false;
    };
    let rect = rect.filter(|rect| rect.w > 0 && rect.h > 0);
    let compositor = if rect.is_some() {
        let compositor = with_state(|state| state.compositor) as *mut c_void;
        if compositor.is_null() {
            return false;
        }
        compositor
    } else {
        std::ptr::null_mut()
    };
    let _commits = crate::compositor::guard();
    // SAFETY: the caller's live surface and (when non-null) this module's live
    // compositor; each request matches the wayland-client.h inline wrapper.
    unsafe {
        let region = match rect {
            Some(rect) => {
                let region = (client.wl_proxy_marshal_flags)(
                    compositor,
                    WL_COMPOSITOR_CREATE_REGION,
                    client.wl_region_interface,
                    (client.wl_proxy_get_version)(compositor),
                    0,
                    std::ptr::null_mut::<c_void>(),
                );
                if region.is_null() {
                    return false;
                }
                let version = (client.wl_proxy_get_version)(region);
                (client.wl_proxy_marshal_flags)(
                    region,
                    WL_REGION_ADD,
                    std::ptr::null(),
                    version,
                    0,
                    rect.x,
                    rect.y,
                    rect.w,
                    rect.h,
                );
                region
            }
            None => std::ptr::null_mut(),
        };
        (client.wl_proxy_marshal_flags)(
            surface,
            WL_SURFACE_SET_OPAQUE_REGION,
            std::ptr::null(),
            (client.wl_proxy_get_version)(surface),
            0,
            region,
        );
        if !region.is_null() {
            // The surface keeps a copy.
            let version = (client.wl_proxy_get_version)(region);
            (client.wl_proxy_marshal_flags)(
                region,
                WL_REGION_DESTROY,
                std::ptr::null(),
                version,
                WL_MARSHAL_FLAG_DESTROY,
            );
        }
    }
    commit(surface);
    true
}

/// Take pointer input on `surface` only inside `rects`, surface-local: what
/// lands anywhere else goes to whatever the compositor has under it. Takes
/// effect at once rather than with the surface's next frame.
///
/// False until the display's `wl_compositor` is known, a turn of SDL's event
/// pump after the first window is made.
pub(crate) fn set_input_region(surface: *mut c_void, rects: &[crate::Rect]) -> bool {
    let Some(client) = client() else {
        return false;
    };
    let compositor = with_state(|state| state.compositor) as *mut c_void;
    if compositor.is_null() {
        return false;
    }
    let _commits = crate::compositor::guard();
    // SAFETY: the caller's live surface and this module's live compositor;
    // each request is spelled as the header's inline wrapper spells it.
    unsafe {
        let region = (client.wl_proxy_marshal_flags)(
            compositor,
            WL_COMPOSITOR_CREATE_REGION,
            client.wl_region_interface,
            (client.wl_proxy_get_version)(compositor),
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if region.is_null() {
            return false;
        }
        let version = (client.wl_proxy_get_version)(region);
        for rect in rects {
            (client.wl_proxy_marshal_flags)(
                region,
                WL_REGION_ADD,
                std::ptr::null(),
                version,
                0,
                rect.x,
                rect.y,
                rect.w,
                rect.h,
            );
        }
        (client.wl_proxy_marshal_flags)(
            surface,
            WL_SURFACE_SET_INPUT_REGION,
            std::ptr::null(),
            (client.wl_proxy_get_version)(surface),
            0,
            region,
        );
        // The surface keeps a copy.
        (client.wl_proxy_marshal_flags)(
            region,
            WL_REGION_DESTROY,
            std::ptr::null(),
            version,
            WL_MARSHAL_FLAG_DESTROY,
        );
    }
    commit(surface);
    true
}

/// Put the pointer at `(x, y)` on `surface`, surface-local, by locking it
/// with that position as the hint and unlocking it at once.
///
/// A compositor applies a lock's hint when an active lock goes, without the
/// policy it may hold `wp_pointer_warp_v1` to: mutter warps through that only
/// for a client clicked since the pointer entered it. SDL warps this way too,
/// but only when the compositor lacks `wp_pointer_warp_v1`.
///
/// The caller must have lifted every constraint SDL holds on `surface`: a
/// second one for the seat is a protocol error, which ends the connection.
/// False when none of this crate's pointers is over `surface` or the
/// compositor has no pointer constraints.
pub fn warp_through_lock(surface: *mut c_void, x: f32, y: f32) -> bool {
    let Some(client) = client() else {
        return false;
    };
    let (constraints, pointer) = with_state(|state| {
        let pointer = state
            .focus
            .iter()
            .find(|focus| focus.1 == surface as usize)
            .map(|focus| focus.0);
        (state.constraints, pointer)
    });
    let (Some(pointer), false) = (pointer, constraints == 0) else {
        return false;
    };
    let (constraints, pointer) = (constraints as Proxy, pointer as Proxy);
    // The hint is double-buffered surface state, applied by a commit.
    let _commits = crate::compositor::guard();
    // SAFETY: live proxies on SDL's display, with each request spelled as the
    // protocol's generated inline wrapper spells it.
    unsafe {
        let lock = (client.wl_proxy_marshal_flags)(
            constraints,
            ZWP_POINTER_CONSTRAINTS_V1_LOCK_POINTER,
            (&raw const LOCKED_POINTER_INTERFACE).cast(),
            (client.wl_proxy_get_version)(constraints),
            0,
            std::ptr::null_mut::<c_void>(),
            surface,
            pointer,
            std::ptr::null_mut::<c_void>(),
            ZWP_POINTER_CONSTRAINTS_V1_LIFETIME_ONESHOT,
        );
        if lock.is_null() {
            return false;
        }
        (client.wl_proxy_marshal_flags)(
            lock,
            ZWP_LOCKED_POINTER_V1_SET_CURSOR_POSITION_HINT,
            std::ptr::null(),
            (client.wl_proxy_get_version)(lock),
            0,
            to_fixed(x),
            to_fixed(y),
        );
        commit(surface);
        (client.wl_proxy_marshal_flags)(
            lock,
            ZWP_LOCKED_POINTER_V1_DESTROY,
            std::ptr::null(),
            (client.wl_proxy_get_version)(lock),
            WL_MARSHAL_FLAG_DESTROY,
        );
        // KWin applies the unlock, and with it the hint, on the next commit.
        // Without this one, that is the commit after the caller locks again
        // for SDL, and the hint is lost to the new lock.
        commit(surface);
    }
    // The compositor need not report the move, and a caller comparing
    // against the old position would warp again every time it asked.
    with_state(|state| {
        if let Some(focus) = state.focus.iter_mut().find(|f| f.0 == pointer as usize) {
            (focus.2, focus.3) = (x, y);
        }
    });
    true
}

/// The events seen since the last call, oldest first.
pub fn take_events() -> Vec<PointerEvent> {
    with_state(|state| std::mem::take(&mut state.events))
}

fn record(state: &mut State, event: PointerEvent) {
    // Only the latest few matter: a double click and what follows it.
    if state.events.len() >= 16 {
        state.events.remove(0);
    }
    state.events.push(event);
}

type Proxy = *mut c_void;

/// `wl_registry_listener`.
#[repr(C)]
struct RegistryListener {
    global: unsafe extern "C" fn(*mut c_void, Proxy, u32, *const c_char, u32),
    global_remove: unsafe extern "C" fn(*mut c_void, Proxy, u32),
}

/// `wl_seat_listener`, as far as version 5.
#[repr(C)]
struct SeatListener {
    capabilities: unsafe extern "C" fn(*mut c_void, Proxy, u32),
    name: unsafe extern "C" fn(*mut c_void, Proxy, *const c_char),
}

/// `wl_pointer_listener`, as far as version 5.
#[repr(C)]
struct PointerListener {
    enter: unsafe extern "C" fn(*mut c_void, Proxy, u32, Proxy, i32, i32),
    leave: unsafe extern "C" fn(*mut c_void, Proxy, u32, Proxy),
    motion: unsafe extern "C" fn(*mut c_void, Proxy, u32, i32, i32),
    button: unsafe extern "C" fn(*mut c_void, Proxy, u32, u32, u32, u32),
    axis: unsafe extern "C" fn(*mut c_void, Proxy, u32, u32, i32),
    frame: unsafe extern "C" fn(*mut c_void, Proxy),
    axis_source: unsafe extern "C" fn(*mut c_void, Proxy, u32),
    axis_stop: unsafe extern "C" fn(*mut c_void, Proxy, u32, u32),
    axis_discrete: unsafe extern "C" fn(*mut c_void, Proxy, u32, i32),
}

/// `ext_background_effect_manager_v1_listener`.
#[repr(C)]
struct BackgroundEffectManagerListener {
    capabilities: unsafe extern "C" fn(*mut c_void, Proxy, u32),
}

static BACKGROUND_EFFECT_MANAGER_LISTENER: BackgroundEffectManagerListener =
    BackgroundEffectManagerListener {
        capabilities: background_effect_capabilities,
    };

unsafe extern "C" fn background_effect_capabilities(
    _data: *mut c_void,
    _manager: Proxy,
    flags: u32,
) {
    with_state(|state| {
        state.background_effect_caps = flags;
        state.background_effect_caps_known = true;
    });
}

static REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global,
    global_remove,
};
static SEAT_LISTENER: SeatListener = SeatListener {
    capabilities,
    name: seat_name,
};
static POINTER_LISTENER: PointerListener = PointerListener {
    enter,
    leave,
    motion,
    button,
    axis,
    frame,
    axis_source,
    axis_stop,
    axis_discrete,
};

unsafe extern "C" fn global(
    _data: *mut c_void,
    registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    let Some(client) = client() else {
        return;
    };
    if interface.is_null() {
        return;
    }
    // SAFETY: libwayland passes the interface's NUL-terminated name.
    let interface = unsafe { CStr::from_ptr(interface) };
    if interface == c"zwp_pointer_constraints_v1" {
        bind_pointer_constraints(client, registry, name);
        return;
    }
    if interface == c"wl_compositor" {
        bind_compositor(client, registry, name);
        return;
    }
    if interface == c"ext_background_effect_manager_v1" {
        bind_background_effect_manager(client, registry, name, version);
        return;
    }
    if interface == c"org_kde_kwin_blur_manager" {
        bind_kwin_blur_manager(client, registry, name, version);
        return;
    }
    if interface != c"wl_seat" {
        return;
    }
    let version = version.min(WL_SEAT_AXIS_SOURCE_VERSION);
    // SAFETY: `wl_registry_bind` as the header's inline wrapper spells it;
    // the interface's first field is its name.
    unsafe {
        let interface_name = *(client.wl_seat_interface as *const *const c_char);
        let seat = (client.wl_proxy_marshal_flags)(
            registry,
            WL_REGISTRY_BIND,
            client.wl_seat_interface,
            version,
            0,
            name,
            interface_name,
            version,
            std::ptr::null_mut::<c_void>(),
        );
        if !seat.is_null() {
            (client.wl_proxy_add_listener)(
                seat,
                (&raw const SEAT_LISTENER).cast(),
                std::ptr::null_mut(),
            );
        }
    }
}

fn bind_pointer_constraints(client: &Client, registry: Proxy, name: u32) {
    let version = 1u32;
    // SAFETY: `wl_registry_bind` as the header's inline wrapper spells it.
    let constraints = unsafe {
        (client.wl_proxy_marshal_flags)(
            registry,
            WL_REGISTRY_BIND,
            (&raw const POINTER_CONSTRAINTS_INTERFACE).cast(),
            version,
            0,
            name,
            POINTER_CONSTRAINTS_INTERFACE.name,
            version,
            std::ptr::null_mut::<c_void>(),
        )
    };
    if !constraints.is_null() {
        with_state(|state| state.constraints = constraints as usize);
    }
}

fn bind_compositor(client: &Client, registry: Proxy, name: u32) {
    // Regions are all this asks of it, and version 1 makes them.
    let version = 1u32;
    // SAFETY: `wl_registry_bind` as the header's inline wrapper spells it;
    // the interface's first field is its name.
    let compositor = unsafe {
        (client.wl_proxy_marshal_flags)(
            registry,
            WL_REGISTRY_BIND,
            client.wl_compositor_interface,
            version,
            0,
            name,
            *(client.wl_compositor_interface as *const *const c_char),
            version,
            std::ptr::null_mut::<c_void>(),
        )
    };
    if !compositor.is_null() {
        with_state(|state| state.compositor = compositor as usize);
    }
}

fn bind_background_effect_manager(client: &Client, registry: Proxy, name: u32, advertised: u32) {
    let version = advertised.min(EXT_BACKGROUND_EFFECT_MANAGER_V1_INTERFACE.version as u32);
    // SAFETY: `wl_registry_bind` as the header's inline wrapper spells it.
    let manager = unsafe {
        (client.wl_proxy_marshal_flags)(
            registry,
            WL_REGISTRY_BIND,
            (&raw const EXT_BACKGROUND_EFFECT_MANAGER_V1_INTERFACE).cast(),
            version,
            0,
            name,
            EXT_BACKGROUND_EFFECT_MANAGER_V1_INTERFACE.name,
            version,
            std::ptr::null_mut::<c_void>(),
        )
    };
    if !manager.is_null() {
        // SAFETY: live proxy implementing `ext_background_effect_manager_v1`.
        unsafe {
            (client.wl_proxy_add_listener)(
                manager,
                (&raw const BACKGROUND_EFFECT_MANAGER_LISTENER).cast(),
                std::ptr::null_mut(),
            );
        }
        with_state(|state| state.background_effect_manager = manager as usize);
    }
}

fn bind_kwin_blur_manager(client: &Client, registry: Proxy, name: u32, advertised: u32) {
    let version = advertised.min(KWIN_BLUR_MANAGER_INTERFACE.version as u32);
    // SAFETY: `wl_registry_bind` as the header's inline wrapper spells it.
    let manager = unsafe {
        (client.wl_proxy_marshal_flags)(
            registry,
            WL_REGISTRY_BIND,
            (&raw const KWIN_BLUR_MANAGER_INTERFACE).cast(),
            version,
            0,
            name,
            KWIN_BLUR_MANAGER_INTERFACE.name,
            version,
            std::ptr::null_mut::<c_void>(),
        )
    };
    if !manager.is_null() {
        with_state(|state| state.kwin_blur_manager = manager as usize);
    }
}

unsafe extern "C" fn global_remove(_data: *mut c_void, _registry: *mut c_void, _name: u32) {}

unsafe extern "C" fn capabilities(_data: *mut c_void, seat: *mut c_void, capabilities: u32) {
    let Some(client) = client() else {
        return;
    };
    let has_pointer = capabilities & WL_SEAT_CAPABILITY_POINTER != 0;
    let known = with_state(|state| {
        let mine = |pointer: &Pointer| pointer.seat == seat as usize;
        let known = state.pointers.iter().find(|pointer| mine(pointer));
        let proxy = known.map(|pointer| pointer.proxy);
        if !has_pointer {
            // A seat which gains a pointer back sends nothing to its old one.
            // That is dropped but not destroyed: another thread may be warping
            // through it.
            state.pointers.retain(|pointer| !mine(pointer));
            state.focus.retain(|focus| Some(focus.0) != proxy);
        }
        proxy.is_some()
    });
    if known || !has_pointer {
        return;
    }
    // SAFETY: `wl_seat_get_pointer` as the header's inline wrapper spells it.
    unsafe {
        let pointer = (client.wl_proxy_marshal_flags)(
            seat,
            WL_SEAT_GET_POINTER,
            client.wl_pointer_interface,
            (client.wl_proxy_get_version)(seat),
            0,
            std::ptr::null_mut::<c_void>(),
        );
        if !pointer.is_null() {
            (client.wl_proxy_add_listener)(
                pointer,
                (&raw const POINTER_LISTENER).cast(),
                std::ptr::null_mut(),
            );
            with_state(|state| {
                state.pointers.push(Pointer {
                    seat: seat as usize,
                    proxy: pointer as usize,
                    scroll: ScrollGroup::default(),
                    active_axes: 0,
                })
            });
        }
    }
}

unsafe extern "C" fn seat_name(_data: *mut c_void, _seat: *mut c_void, _name: *const c_char) {}

fn fixed(value: i32) -> f32 {
    value as f32 / 256.0
}

/// `wl_fixed_from_double`.
fn to_fixed(value: f32) -> i32 {
    (f64::from(value) * 256.0).round() as i32
}

fn set_focus(pointer: *mut c_void, surface: usize, x: f32, y: f32) {
    with_state(|state| {
        state.focus.retain(|(p, ..)| *p != pointer as usize);
        if surface != 0 {
            state.focus.push((pointer as usize, surface, x, y));
        }
    });
}

unsafe extern "C" fn enter(
    _data: *mut c_void,
    pointer: *mut c_void,
    _serial: u32,
    surface: *mut c_void,
    x: i32,
    y: i32,
) {
    set_focus(pointer, surface as usize, fixed(x), fixed(y));
    with_state(|state| {
        if !state.entered.contains(&(surface as usize)) {
            state.entered.push(surface as usize);
        }
        record(
            state,
            PointerEvent::Enter {
                surface: surface as usize,
            },
        )
    });
}

unsafe extern "C" fn leave(
    _data: *mut c_void,
    pointer: *mut c_void,
    _serial: u32,
    _surface: *mut c_void,
) {
    set_focus(pointer, 0, 0.0, 0.0);
    with_state(|state| {
        if let Some(known) = state
            .pointers
            .iter_mut()
            .find(|known| known.proxy == pointer as usize)
        {
            known.scroll = ScrollGroup::default();
            if known.active_axes != 0 {
                known.active_axes = 0;
                state.scroll_ended = true;
            }
        }
    });
}

unsafe extern "C" fn motion(_data: *mut c_void, pointer: *mut c_void, _time: u32, x: i32, y: i32) {
    with_state(|state| {
        if let Some(focus) = state.focus.iter_mut().find(|f| f.0 == pointer as usize) {
            (focus.2, focus.3) = (fixed(x), fixed(y));
        }
    });
}

unsafe extern "C" fn button(
    _data: *mut c_void,
    pointer: *mut c_void,
    _serial: u32,
    time: u32,
    button: u32,
    state: u32,
) {
    if button != BTN_LEFT {
        return;
    }
    let pressed = state == PRESSED;
    with_state(|state| {
        if !pressed {
            record(state, PointerEvent::Release);
            return;
        }
        if let Some(&(_, surface, x, y)) = state.focus.iter().find(|f| f.0 == pointer as usize) {
            record(
                state,
                PointerEvent::Press {
                    surface,
                    x,
                    y,
                    time,
                },
            );
        }
    });
}

fn push_scroll_frame(state: &mut State, meta: Option<ScrollMeta>, ended: bool) {
    if let Some(meta) = meta {
        if state.scrolls.len() >= MAX_QUEUED_SCROLLS {
            state.scrolls.pop_front();
        }
        state.scrolls.push_back(meta);
        state.last_scroll = ScrollMeta {
            precise: meta.precise,
            phase: match meta.precise {
                true => ScrollPhase::Changed,
                false => ScrollPhase::None,
            },
        };
        state.scroll_ended = ended;
    } else if ended {
        state.scroll_ended = true;
    }
}

/// Update the scroll state for `pointer`.
fn with_pointer(pointer: *mut c_void, f: impl FnOnce(&mut Pointer, &mut State)) {
    with_state(|state| {
        let Some(index) = state
            .pointers
            .iter()
            .position(|known| known.proxy == pointer as usize)
        else {
            return;
        };
        let mut known = state.pointers.swap_remove(index);
        f(&mut known, state);
        state.pointers.push(known);
        let last = state.pointers.len() - 1;
        state.pointers.swap(index, last);
    });
}

unsafe extern "C" fn axis(
    _data: *mut c_void,
    pointer: *mut c_void,
    _time: u32,
    axis: u32,
    value: i32,
) {
    with_pointer(pointer, |known, _| known.scroll.note_axis(axis, value));
}

unsafe extern "C" fn frame(_data: *mut c_void, pointer: *mut c_void) {
    with_pointer(pointer, |known, state| {
        let (meta, ended) = known.scroll.finish(&mut known.active_axes);
        push_scroll_frame(state, meta, ended);
    });
}

unsafe extern "C" fn axis_source(_data: *mut c_void, pointer: *mut c_void, source: u32) {
    with_pointer(pointer, |known, _| known.scroll.note_source(source));
}

unsafe extern "C" fn axis_stop(_data: *mut c_void, pointer: *mut c_void, _time: u32, axis: u32) {
    with_pointer(pointer, |known, _| known.scroll.note_stop(axis));
}

unsafe extern "C" fn axis_discrete(
    _data: *mut c_void,
    _pointer: *mut c_void,
    _axis: u32,
    _steps: i32,
) {
}

/// The display's `org_kde_kwin_appmenu_manager`, bound on first use; `None`
/// when the compositor has none.
///
/// Bound through a queue of its own and a roundtrip on it, so the answer is
/// known at once and SDL's queue is left alone. Neither the manager nor the
/// objects it makes have events, so that queue is never dispatched again.
pub fn appmenu_manager(display: *mut c_void) -> Option<usize> {
    static MANAGER: OnceLock<usize> = OnceLock::new();
    let manager = *MANAGER.get_or_init(|| {
        let Some(client) = client() else {
            return 0;
        };
        if display.is_null() {
            return 0;
        }
        let mut found: usize = 0;
        // SAFETY: SDL's live display. Each request is spelled as the
        // header's inline wrapper spells it, and the registry's listener
        // only runs inside the roundtrip, while `found` is alive.
        unsafe {
            let queue = (client.wl_display_create_queue)(display);
            if queue.is_null() {
                return 0;
            }
            let wrapper = (client.wl_proxy_create_wrapper)(display);
            if wrapper.is_null() {
                return 0;
            }
            (client.wl_proxy_set_queue)(wrapper, queue);
            let registry = (client.wl_proxy_marshal_flags)(
                wrapper,
                WL_DISPLAY_GET_REGISTRY,
                client.wl_registry_interface,
                (client.wl_proxy_get_version)(wrapper),
                0,
                std::ptr::null_mut::<c_void>(),
            );
            (client.wl_proxy_wrapper_destroy)(wrapper);
            if registry.is_null() {
                return 0;
            }
            (client.wl_proxy_add_listener)(
                registry,
                (&raw const APPMENU_REGISTRY_LISTENER).cast(),
                (&raw mut found).cast(),
            );
            (client.wl_display_roundtrip_queue)(display, queue);
            // wl_registry has no destructor request; this forgets it here.
            (client.wl_proxy_destroy)(registry);
        }
        found
    });
    (manager != 0).then_some(manager)
}

static APPMENU_REGISTRY_LISTENER: RegistryListener = RegistryListener {
    global: appmenu_global,
    global_remove,
};

unsafe extern "C" fn appmenu_global(
    data: *mut c_void,
    registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    let Some(client) = client() else {
        return;
    };
    // SAFETY: libwayland passes the interface's NUL-terminated name.
    if interface.is_null()
        || unsafe { CStr::from_ptr(interface) } != c"org_kde_kwin_appmenu_manager"
    {
        return;
    }
    let version = version.min(APPMENU_MANAGER_INTERFACE.version as u32);
    // SAFETY: `wl_registry_bind` as the header's inline wrapper spells it;
    // `data` is the `usize` `appmenu_manager` waits on.
    unsafe {
        let manager = (client.wl_proxy_marshal_flags)(
            registry,
            WL_REGISTRY_BIND,
            (&raw const APPMENU_MANAGER_INTERFACE).cast(),
            version,
            0,
            name,
            APPMENU_MANAGER_INTERFACE.name,
            version,
            std::ptr::null_mut::<c_void>(),
        );
        *data.cast::<usize>() = manager as usize;
    }
}

/// Tell the compositor that `surface`'s menus are the dbusmenu object at
/// `path` of the bus connection `service`. The answer is the object to
/// [`release_appmenu`] before the surface goes.
pub fn set_appmenu(manager: usize, surface: *mut c_void, service: &CStr, path: &CStr) -> usize {
    let Some(client) = client() else {
        return 0;
    };
    let manager = manager as Proxy;
    // SAFETY: the bound manager and the caller's live surface, with each
    // request spelled as the protocol's generated inline wrapper spells it.
    unsafe {
        let appmenu = (client.wl_proxy_marshal_flags)(
            manager,
            ORG_KDE_KWIN_APPMENU_MANAGER_CREATE,
            (&raw const APPMENU_INTERFACE).cast(),
            (client.wl_proxy_get_version)(manager),
            0,
            std::ptr::null_mut::<c_void>(),
            surface,
        );
        if appmenu.is_null() {
            return 0;
        }
        (client.wl_proxy_marshal_flags)(
            appmenu,
            ORG_KDE_KWIN_APPMENU_SET_ADDRESS,
            std::ptr::null(),
            (client.wl_proxy_get_version)(appmenu),
            0,
            service.as_ptr(),
            path.as_ptr(),
        );
        appmenu as usize
    }
}

/// Destroy an object [`set_appmenu`] made.
pub fn release_appmenu(appmenu: usize) {
    let Some(client) = client() else {
        return;
    };
    if appmenu == 0 {
        return;
    }
    let appmenu = appmenu as Proxy;
    // SAFETY: a live appmenu object of this module's.
    unsafe {
        (client.wl_proxy_marshal_flags)(
            appmenu,
            ORG_KDE_KWIN_APPMENU_RELEASE,
            std::ptr::null(),
            (client.wl_proxy_get_version)(appmenu),
            WL_MARSHAL_FLAG_DESTROY,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_hint_is_in_wl_fixed() {
        assert_eq!(to_fixed(1024.0), 1024 * 256);
        assert_eq!(to_fixed(531.2), 135_987);
        assert_eq!(fixed(to_fixed(-3.5)), -3.5);
    }

    #[test]
    fn a_scroll_is_precise_when_its_own_group_names_fingers() {
        const WHEEL: u32 = 0;
        const FINGER: u32 = WL_POINTER_AXIS_SOURCE_FINGER;
        const CONTINUOUS: u32 = WL_POINTER_AXIS_SOURCE_CONTINUOUS;

        let mut active = 0u8;
        let mut group = ScrollGroup::default();
        group.note_source(FINGER);
        group.note_axis(0, -256);
        assert_eq!(
            group.finish(&mut active),
            (
                Some(ScrollMeta {
                    precise: true,
                    phase: ScrollPhase::Began,
                }),
                false
            )
        );

        group.note_axis(0, -256);
        group.note_source(CONTINUOUS);
        assert_eq!(
            group.finish(&mut active),
            (
                Some(ScrollMeta {
                    precise: true,
                    phase: ScrollPhase::Changed,
                }),
                false
            )
        );

        // Zero-distance axis + stop emits no scroll metadata, only the gesture end.
        group.note_source(FINGER);
        group.note_axis(0, 0);
        group.note_stop(0);
        assert_eq!(group.finish(&mut active), (None, true));
        assert_eq!(active, 0);

        // A wheel frame has no precision or phase.
        group.note_source(WHEEL);
        group.note_axis(0, 2560);
        assert_eq!(
            group.finish(&mut active),
            (
                Some(ScrollMeta {
                    precise: false,
                    phase: ScrollPhase::None,
                }),
                false
            )
        );

        // No source named defaults to non-precise wheel.
        group.note_axis(0, 2560);
        assert_eq!(
            group.finish(&mut active),
            (
                Some(ScrollMeta {
                    precise: false,
                    phase: ScrollPhase::None,
                }),
                false
            )
        );
    }

    #[test]
    fn diagonal_scroll_only_ends_once_every_active_axis_stops() {
        let mut active = 0u8;
        let mut group = ScrollGroup::default();
        group.note_source(WL_POINTER_AXIS_SOURCE_FINGER);
        group.note_axis(0, -256);
        group.note_axis(1, 128);
        assert_eq!(
            group.finish(&mut active),
            (
                Some(ScrollMeta {
                    precise: true,
                    phase: ScrollPhase::Began,
                }),
                false
            )
        );

        // Horizontal axis stops while vertical continues: still active.
        group.note_source(WL_POINTER_AXIS_SOURCE_FINGER);
        group.note_axis(0, -256);
        group.note_stop(1);
        assert_eq!(
            group.finish(&mut active),
            (
                Some(ScrollMeta {
                    precise: true,
                    phase: ScrollPhase::Changed,
                }),
                false
            )
        );

        // Now vertical stops too: gesture ends.
        group.note_source(WL_POINTER_AXIS_SOURCE_FINGER);
        group.note_stop(0);
        assert_eq!(group.finish(&mut active), (None, true));

        // Next touch starts a fresh Began phase.
        group.note_source(WL_POINTER_AXIS_SOURCE_FINGER);
        group.note_axis(0, 256);
        assert_eq!(
            group.finish(&mut active),
            (
                Some(ScrollMeta {
                    precise: true,
                    phase: ScrollPhase::Began,
                }),
                false
            )
        );
    }

    #[test]
    fn queued_scrolls_keep_per_event_precision_and_end_after_drain() {
        let mut state = State::default();
        let mut active = 0u8;
        let mut group = ScrollGroup::default();

        group.note_source(0);
        group.note_axis(0, 2560);
        let (meta, ended) = group.finish(&mut active);
        push_scroll_frame(&mut state, meta, ended);

        group.note_source(WL_POINTER_AXIS_SOURCE_FINGER);
        group.note_axis(0, -256);
        let (meta, ended) = group.finish(&mut active);
        push_scroll_frame(&mut state, meta, ended);

        group.note_source(WL_POINTER_AXIS_SOURCE_FINGER);
        group.note_stop(0);
        let (meta, ended) = group.finish(&mut active);
        push_scroll_frame(&mut state, meta, ended);

        assert_eq!(
            state.scrolls.pop_front(),
            Some(ScrollMeta {
                precise: false,
                phase: ScrollPhase::None,
            })
        );
        assert!(
            !state.scrolls.is_empty(),
            "gesture end waits until queued scrolls are consumed"
        );
        assert_eq!(
            state.scrolls.pop_front(),
            Some(ScrollMeta {
                precise: true,
                phase: ScrollPhase::Began,
            })
        );
        assert!(state.scrolls.is_empty());
        assert!(state.scroll_ended);
    }

    #[test]
    fn set_opaque_region_sets_and_clears_on_wayland() {
        if !crate::isolated::run_here() {
            return;
        }
        let Some(window) = crate::video::create_window(
            c"rosemary opaque region",
            320,
            240,
            crate::video::flags::TRANSPARENT,
        ) else {
            return;
        };
        if !crate::video::is_wayland() {
            crate::video::destroy_window(window);
            return;
        }
        crate::video::show_window(window);
        let rect = crate::Rect {
            x: 0,
            y: 0,
            w: 320,
            h: 240,
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut applied = false;
        while std::time::Instant::now() < deadline {
            crate::pump();
            if crate::video::set_window_opaque_region(window, Some(rect)) {
                applied = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(applied, "expected wl_surface.set_opaque_region to succeed");
        assert!(
            crate::video::set_window_opaque_region(window, None),
            "expected clearing wl_surface opaque region to succeed"
        );
        crate::pump();
        crate::video::destroy_window(window);
    }

    #[test]
    fn wayland_blur_interface_descriptors_match_protocol_wire_layouts() {
        // SAFETY: static protocol interface tables populated with NUL-terminated C strings.
        unsafe {
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_MANAGER_V1_INTERFACE.name),
                c"ext_background_effect_manager_v1"
            );
            assert_eq!(EXT_BACKGROUND_EFFECT_MANAGER_V1_INTERFACE.version, 1);
            assert_eq!(EXT_BACKGROUND_EFFECT_MANAGER_V1_INTERFACE.method_count, 2);
            assert_eq!(EXT_BACKGROUND_EFFECT_MANAGER_V1_INTERFACE.event_count, 1);
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_MANAGER_V1_REQUESTS[0].name),
                c"destroy"
            );
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_MANAGER_V1_REQUESTS[0].signature),
                c""
            );
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_MANAGER_V1_REQUESTS[1].name),
                c"get_background_effect"
            );
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_MANAGER_V1_REQUESTS[1].signature),
                c"no"
            );
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_MANAGER_V1_EVENTS[0].name),
                c"capabilities"
            );
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_MANAGER_V1_EVENTS[0].signature),
                c"u"
            );

            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_SURFACE_V1_INTERFACE.name),
                c"ext_background_effect_surface_v1"
            );
            assert_eq!(EXT_BACKGROUND_EFFECT_SURFACE_V1_INTERFACE.version, 1);
            assert_eq!(EXT_BACKGROUND_EFFECT_SURFACE_V1_INTERFACE.method_count, 2);
            assert_eq!(EXT_BACKGROUND_EFFECT_SURFACE_V1_INTERFACE.event_count, 0);
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_SURFACE_V1_REQUESTS[0].name),
                c"destroy"
            );
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_SURFACE_V1_REQUESTS[1].name),
                c"set_blur_region"
            );
            assert_eq!(
                CStr::from_ptr(EXT_BACKGROUND_EFFECT_SURFACE_V1_REQUESTS[1].signature),
                c"?o"
            );

            assert_eq!(
                CStr::from_ptr(KWIN_BLUR_MANAGER_INTERFACE.name),
                c"org_kde_kwin_blur_manager"
            );
            assert_eq!(KWIN_BLUR_MANAGER_INTERFACE.version, 1);
            assert_eq!(KWIN_BLUR_MANAGER_INTERFACE.method_count, 2);
            assert_eq!(KWIN_BLUR_MANAGER_INTERFACE.event_count, 0);
            assert_eq!(
                CStr::from_ptr(KWIN_BLUR_MANAGER_REQUESTS[0].name),
                c"create"
            );
            assert_eq!(
                CStr::from_ptr(KWIN_BLUR_MANAGER_REQUESTS[0].signature),
                c"no"
            );
            assert_eq!(
                CStr::from_ptr(KWIN_BLUR_MANAGER_REQUESTS[1].name),
                c"unset"
            );
            assert_eq!(
                CStr::from_ptr(KWIN_BLUR_MANAGER_REQUESTS[1].signature),
                c"o"
            );

            assert_eq!(
                CStr::from_ptr(KWIN_BLUR_INTERFACE.name),
                c"org_kde_kwin_blur"
            );
            assert_eq!(KWIN_BLUR_INTERFACE.version, 1);
            assert_eq!(KWIN_BLUR_INTERFACE.method_count, 3);
            assert_eq!(KWIN_BLUR_INTERFACE.event_count, 0);
            assert_eq!(CStr::from_ptr(KWIN_BLUR_REQUESTS[0].name), c"commit");
            assert_eq!(CStr::from_ptr(KWIN_BLUR_REQUESTS[1].name), c"set_region");
            assert_eq!(CStr::from_ptr(KWIN_BLUR_REQUESTS[1].signature), c"?o");
            assert_eq!(CStr::from_ptr(KWIN_BLUR_REQUESTS[2].name), c"release");
        }
    }

    #[test]
    fn set_blur_regions_is_a_safe_noop_for_null_and_non_wayland_windows() {
        assert!(!set_blur_regions(std::ptr::null_mut(), &[(0, 0, 100, 100)]));
        assert!(!set_blur_regions(std::ptr::null_mut(), &[]));
        assert!(!crate::video::set_window_blur_regions(
            std::ptr::null_mut(),
            &[(0, 0, 100, 100)],
        ));
        assert!(!crate::video::set_window_blur_regions(
            std::ptr::null_mut(),
            &[],
        ));
        if !crate::isolated::run_here() {
            return;
        }
        let Some(window) = crate::video::create_window(
            c"rosemary blur noop",
            160,
            120,
            crate::video::flags::TRANSPARENT,
        ) else {
            return;
        };
        if !crate::video::is_wayland() {
            assert!(!crate::video::set_window_blur_regions(
                window,
                &[(10, 10, 80, 60)],
            ));
            assert!(!crate::video::set_window_blur_regions(window, &[]));
        }
        crate::video::destroy_window(window);
    }
}
