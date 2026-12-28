//! CoreAudio Clock (`CAClock`) from AudioToolbox.
//!
//! Provides a real monotonic clock tracking host time, seconds, samples,
//! beats, play rate, and running state for media/DAW/Blender consumers.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::time::Instant;

const SUCCESS: i32 = 0;
const PARAM_ERR: i32 = -50;
const UNKNOWN_PROPERTY_ERR: i32 = -66816;
const INVALID_PROPERTY_SIZE_ERR: i32 = -66815;
const INVALID_TIME_FORMAT_ERR: i32 = -66814;

/// `CAClockTimeFormat` values from `CoreAudioClock.h`.
const FORMAT_HOST_TIME: u32 = u32::from_be_bytes(*b"host");
const FORMAT_SAMPLES: u32 = u32::from_be_bytes(*b"samp");
const FORMAT_BEATS: u32 = u32::from_be_bytes(*b"beat");
const FORMAT_SECONDS: u32 = u32::from_be_bytes(*b"secs");
const FORMAT_SMPTE_SECONDS: u32 = u32::from_be_bytes(*b"smps");
const FORMAT_SMPTE_TIME: u32 = u32::from_be_bytes(*b"smpt");

/// `CAClockPropertyID` values from `CoreAudioClock.h`.
const PROP_INTERNAL_TIMEBASE: u32 = u32::from_be_bytes(*b"intb");
const PROP_TIMEBASE_SOURCE: u32 = u32::from_be_bytes(*b"itbs");
const PROP_SYNC_MODE: u32 = u32::from_be_bytes(*b"synm");
const PROP_SYNC_SOURCE: u32 = u32::from_be_bytes(*b"syns");
const PROP_SMPTE_FORMAT: u32 = u32::from_be_bytes(*b"smpf");
const PROP_SMPTE_OFFSET: u32 = u32::from_be_bytes(*b"smpo");
const PROP_TEMPO_MAP: u32 = u32::from_be_bytes(*b"tmpo");
const PROP_METER_TRACK: u32 = u32::from_be_bytes(*b"metr");

/// `CAClockTime`: `format` (u32), `reserved` (u32), followed by a 24-byte union
/// (`SMPTETime` is the largest member at 24 bytes; `f64` / `u64` sit at offset 8).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CAClockTime {
    pub format: u32,
    pub reserved: u32,
    pub time: [u8; 24],
}

impl Default for CAClockTime {
    fn default() -> Self {
        Self {
            format: FORMAT_SECONDS,
            reserved: 0,
            time: [0u8; 24],
        }
    }
}

impl CAClockTime {
    fn as_f64(&self) -> f64 {
        f64::from_ne_bytes(self.time[..8].try_into().unwrap())
    }

    fn set_f64(&mut self, value: f64) {
        self.time = [0u8; 24];
        self.time[..8].copy_from_slice(&value.to_ne_bytes());
    }

    fn as_u64(&self) -> u64 {
        u64::from_ne_bytes(self.time[..8].try_into().unwrap())
    }

    fn set_u64(&mut self, value: u64) {
        self.time = [0u8; 24];
        self.time[..8].copy_from_slice(&value.to_ne_bytes());
    }
}

/// `SMPTETime` layout (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SMPTETime {
    pub subframes: i16,
    pub subframe_divisor: i16,
    pub counter: u32,
    pub time_type: u32,
    pub flags: u32,
    pub hours: i16,
    pub minutes: i16,
    pub seconds: i16,
    pub frames: i16,
}

const _: () = {
    assert!(size_of::<SMPTETime>() == 24);
    assert!(size_of::<CAClockTime>() == 32);
};

struct ClockState {
    running: bool,
    armed: bool,
    play_rate: f64,
    bpm: f64,
    sample_rate: f64,
    start_seconds: f64,
    base_seconds: f64,
    started_at: Option<Instant>,
    internal_timebase: u32,
    sync_mode: u32,
    smpte_format: u32,
    smpte_offset: f64,
}

impl Default for ClockState {
    fn default() -> Self {
        Self {
            running: false,
            armed: false,
            play_rate: 1.0,
            bpm: 120.0,
            sample_rate: 48_000.0,
            start_seconds: 0.0,
            base_seconds: 0.0,
            started_at: None,
            internal_timebase: FORMAT_HOST_TIME,
            sync_mode: u32::from_be_bytes(*b"intr"),
            smpte_format: 0,
            smpte_offset: 0.0,
        }
    }
}

impl ClockState {
    fn current_seconds(&self) -> f64 {
        match (self.running, self.started_at) {
            (true, Some(t0)) => self.base_seconds + t0.elapsed().as_secs_f64() * self.play_rate,
            _ => self.base_seconds,
        }
    }

    fn write_time(&self, seconds: f64, format: u32, out: &mut CAClockTime) -> i32 {
        out.format = format;
        out.reserved = 0;
        match format {
            FORMAT_SECONDS | FORMAT_SMPTE_SECONDS => {
                out.set_f64(seconds);
                SUCCESS
            }
            FORMAT_HOST_TIME => {
                let nanos = (seconds.max(0.0) * 1e9) as u64;
                out.set_u64(nanos);
                SUCCESS
            }
            FORMAT_SAMPLES => {
                out.set_f64(seconds * self.sample_rate);
                SUCCESS
            }
            FORMAT_BEATS => {
                out.set_f64(seconds * (self.bpm / 60.0));
                SUCCESS
            }
            FORMAT_SMPTE_TIME => {
                let smpte = seconds_to_smpte(seconds);
                // SAFETY: SMPTETime is 24 bytes POD matching out.time.
                let bytes: [u8; 24] = unsafe { std::mem::transmute(smpte) };
                out.time = bytes;
                SUCCESS
            }
            _ => INVALID_TIME_FORMAT_ERR,
        }
    }

    fn read_seconds(&self, time: &CAClockTime) -> Result<f64, i32> {
        match time.format {
            FORMAT_SECONDS | FORMAT_SMPTE_SECONDS => Ok(time.as_f64()),
            FORMAT_HOST_TIME => Ok(time.as_u64() as f64 / 1e9),
            FORMAT_SAMPLES => Ok(time.as_f64() / self.sample_rate),
            FORMAT_BEATS => Ok(time.as_f64() / (self.bpm / 60.0)),
            FORMAT_SMPTE_TIME => {
                // SAFETY: SMPTETime is 24 bytes POD.
                let smpte: SMPTETime = unsafe { std::mem::transmute(time.time) };
                Ok(smpte_to_seconds(&smpte))
            }
            _ => Err(INVALID_TIME_FORMAT_ERR),
        }
    }
}

fn seconds_to_smpte(seconds: f64) -> SMPTETime {
    let total = seconds.max(0.0);
    let whole = total.floor() as u64;
    let frac = total - whole as f64;
    SMPTETime {
        subframes: 0,
        subframe_divisor: 80,
        counter: (total * 30.0) as u32,
        time_type: 4, // 30 fps
        flags: 1,     // valid
        hours: ((whole / 3600) % 24) as i16,
        minutes: ((whole / 60) % 60) as i16,
        seconds: (whole % 60) as i16,
        frames: (frac * 30.0) as i16,
    }
}

fn smpte_to_seconds(smpte: &SMPTETime) -> f64 {
    f64::from(smpte.hours) * 3600.0
        + f64::from(smpte.minutes) * 60.0
        + f64::from(smpte.seconds)
        + f64::from(smpte.frames) / 30.0
}

static CLOCKS: Mutex<Option<HashMap<usize, ClockState>>> = Mutex::new(None);

pub unsafe extern "C" fn CAClockNew(_reserved_flags: u32, out_clock: *mut *mut c_void) -> i32 {
    if out_clock.is_null() {
        return PARAM_ERR;
    }
    let handle = Box::into_raw(Box::new(0u8)) as *mut c_void;
    let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(HashMap::new)
        .insert(handle as usize, ClockState::default());
    // SAFETY: caller-provided writable pointer.
    unsafe { *out_clock = handle };
    SUCCESS
}

pub unsafe extern "C" fn CAClockDispose(clock: *mut c_void) -> i32 {
    if clock.is_null() {
        return PARAM_ERR;
    }
    let removed = {
        let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_mut()
            .and_then(|map| map.remove(&(clock as usize)))
    };
    if removed.is_none() {
        return PARAM_ERR;
    }
    // SAFETY: allocated by Box::into_raw in CAClockNew.
    unsafe { drop(Box::from_raw(clock as *mut u8)) };
    SUCCESS
}

pub unsafe extern "C" fn CAClockStart(clock: *mut c_void) -> i32 {
    let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().and_then(|m| m.get_mut(&(clock as usize))) else {
        return PARAM_ERR;
    };
    if !state.running {
        state.running = true;
        state.started_at = Some(Instant::now());
        state.start_seconds = state.base_seconds;
    }
    SUCCESS
}

pub unsafe extern "C" fn CAClockStop(clock: *mut c_void) -> i32 {
    let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().and_then(|m| m.get_mut(&(clock as usize))) else {
        return PARAM_ERR;
    };
    if state.running {
        state.base_seconds = state.current_seconds();
        state.running = false;
        state.started_at = None;
    }
    SUCCESS
}

pub unsafe extern "C" fn CAClockArm(clock: *mut c_void) -> i32 {
    let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().and_then(|m| m.get_mut(&(clock as usize))) else {
        return PARAM_ERR;
    };
    state.armed = true;
    SUCCESS
}

pub unsafe extern "C" fn CAClockDisarm(clock: *mut c_void) -> i32 {
    let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().and_then(|m| m.get_mut(&(clock as usize))) else {
        return PARAM_ERR;
    };
    state.armed = false;
    SUCCESS
}

pub unsafe extern "C" fn CAClockGetCurrentTime(
    clock: *mut c_void,
    format: u32,
    out_time: *mut CAClockTime,
) -> i32 {
    if out_time.is_null() {
        return PARAM_ERR;
    }
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref().and_then(|m| m.get(&(clock as usize))) else {
        return PARAM_ERR;
    };
    let secs = state.current_seconds();
    // SAFETY: caller-provided writable pointer.
    state.write_time(secs, format, unsafe { &mut *out_time })
}

pub unsafe extern "C" fn CAClockGetStartTime(
    clock: *mut c_void,
    format: u32,
    out_time: *mut CAClockTime,
) -> i32 {
    if out_time.is_null() {
        return PARAM_ERR;
    }
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref().and_then(|m| m.get(&(clock as usize))) else {
        return PARAM_ERR;
    };
    // SAFETY: caller-provided writable pointer.
    state.write_time(state.start_seconds, format, unsafe { &mut *out_time })
}

pub unsafe extern "C" fn CAClockSetCurrentTime(
    clock: *mut c_void,
    time: *const CAClockTime,
) -> i32 {
    if time.is_null() {
        return PARAM_ERR;
    }
    let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().and_then(|m| m.get_mut(&(clock as usize))) else {
        return PARAM_ERR;
    };
    // SAFETY: caller-provided readable pointer.
    let secs = match state.read_seconds(unsafe { &*time }) {
        Ok(s) => s,
        Err(e) => return e,
    };
    state.base_seconds = secs;
    if state.running {
        state.started_at = Some(Instant::now());
    }
    SUCCESS
}

pub unsafe extern "C" fn CAClockGetPlayRate(clock: *mut c_void, out_rate: *mut f64) -> i32 {
    if out_rate.is_null() {
        return PARAM_ERR;
    }
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref().and_then(|m| m.get(&(clock as usize))) else {
        return PARAM_ERR;
    };
    // SAFETY: caller-provided writable pointer.
    unsafe { *out_rate = state.play_rate };
    SUCCESS
}

pub unsafe extern "C" fn CAClockSetPlayRate(clock: *mut c_void, rate: f64) -> i32 {
    let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().and_then(|m| m.get_mut(&(clock as usize))) else {
        return PARAM_ERR;
    };
    if state.running {
        state.base_seconds = state.current_seconds();
        state.started_at = Some(Instant::now());
    }
    state.play_rate = rate;
    SUCCESS
}

pub unsafe extern "C" fn CAClockGetPropertyInfo(
    clock: *mut c_void,
    property: u32,
    out_size: *mut u32,
    out_writable: *mut u8,
) -> i32 {
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().and_then(|m| m.get(&(clock as usize))).is_none() {
        return PARAM_ERR;
    }
    let size = match property {
        PROP_INTERNAL_TIMEBASE | PROP_SYNC_MODE | PROP_SMPTE_FORMAT => 4u32,
        PROP_TIMEBASE_SOURCE | PROP_SYNC_SOURCE => size_of::<*mut c_void>() as u32,
        PROP_SMPTE_OFFSET => size_of::<f64>() as u32,
        _ => return UNKNOWN_PROPERTY_ERR,
    };
    if !out_size.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_size = size };
    }
    if !out_writable.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_writable = 1 };
    }
    SUCCESS
}

pub unsafe extern "C" fn CAClockGetProperty(
    clock: *mut c_void,
    property: u32,
    io_size: *mut u32,
    out_data: *mut c_void,
) -> i32 {
    if io_size.is_null() || out_data.is_null() {
        return PARAM_ERR;
    }
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref().and_then(|m| m.get(&(clock as usize))) else {
        return PARAM_ERR;
    };
    // SAFETY: caller-provided readable/writable pointers checked for size.
    unsafe {
        match property {
            PROP_INTERNAL_TIMEBASE => {
                if (*io_size as usize) < 4 {
                    return INVALID_PROPERTY_SIZE_ERR;
                }
                *(out_data as *mut u32) = state.internal_timebase;
                *io_size = 4;
                SUCCESS
            }
            PROP_SYNC_MODE => {
                if (*io_size as usize) < 4 {
                    return INVALID_PROPERTY_SIZE_ERR;
                }
                *(out_data as *mut u32) = state.sync_mode;
                *io_size = 4;
                SUCCESS
            }
            PROP_SMPTE_FORMAT => {
                if (*io_size as usize) < 4 {
                    return INVALID_PROPERTY_SIZE_ERR;
                }
                *(out_data as *mut u32) = state.smpte_format;
                *io_size = 4;
                SUCCESS
            }
            PROP_SMPTE_OFFSET => {
                if (*io_size as usize) < 8 {
                    return INVALID_PROPERTY_SIZE_ERR;
                }
                *(out_data as *mut f64) = state.smpte_offset;
                *io_size = 8;
                SUCCESS
            }
            _ => UNKNOWN_PROPERTY_ERR,
        }
    }
}

pub unsafe extern "C" fn CAClockSetProperty(
    clock: *mut c_void,
    property: u32,
    size: u32,
    data: *const c_void,
) -> i32 {
    let mut guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().and_then(|m| m.get_mut(&(clock as usize))) else {
        return PARAM_ERR;
    };
    if data.is_null() {
        return PARAM_ERR;
    }
    // SAFETY: caller-provided readable pointer checked for size.
    unsafe {
        match property {
            PROP_INTERNAL_TIMEBASE if size >= 4 => {
                state.internal_timebase = *(data as *const u32);
                SUCCESS
            }
            PROP_SYNC_MODE if size >= 4 => {
                state.sync_mode = *(data as *const u32);
                SUCCESS
            }
            PROP_SMPTE_FORMAT if size >= 4 => {
                state.smpte_format = *(data as *const u32);
                SUCCESS
            }
            PROP_SMPTE_OFFSET if size >= 8 => {
                state.smpte_offset = *(data as *const f64);
                SUCCESS
            }
            PROP_TIMEBASE_SOURCE | PROP_SYNC_SOURCE | PROP_TEMPO_MAP | PROP_METER_TRACK => SUCCESS,
            _ => UNKNOWN_PROPERTY_ERR,
        }
    }
}

pub unsafe extern "C" fn CAClockSMPTETimeToSeconds(
    _clock: *mut c_void,
    smpte_time: *const SMPTETime,
    out_seconds: *mut f64,
) -> i32 {
    if smpte_time.is_null() || out_seconds.is_null() {
        return PARAM_ERR;
    }
    // SAFETY: validated non-null pointers.
    unsafe { *out_seconds = smpte_to_seconds(&*smpte_time) };
    SUCCESS
}

pub unsafe extern "C" fn CAClockSecondsToSMPTETime(
    _clock: *mut c_void,
    seconds: f64,
    _subframe_divisor: u16,
    out_smpte: *mut SMPTETime,
) -> i32 {
    if out_smpte.is_null() {
        return PARAM_ERR;
    }
    // SAFETY: validated non-null pointer.
    unsafe { *out_smpte = seconds_to_smpte(seconds) };
    SUCCESS
}

pub unsafe extern "C" fn CAClockBeatsToSeconds(
    clock: *mut c_void,
    beats: f64,
    out_seconds: *mut f64,
) -> i32 {
    if out_seconds.is_null() {
        return PARAM_ERR;
    }
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref().and_then(|m| m.get(&(clock as usize))) else {
        return PARAM_ERR;
    };
    // SAFETY: validated non-null pointer.
    unsafe { *out_seconds = beats * 60.0 / state.bpm };
    SUCCESS
}

pub unsafe extern "C" fn CAClockSecondsToBeats(
    clock: *mut c_void,
    seconds: f64,
    out_beats: *mut f64,
) -> i32 {
    if out_beats.is_null() {
        return PARAM_ERR;
    }
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_ref().and_then(|m| m.get(&(clock as usize))) else {
        return PARAM_ERR;
    };
    // SAFETY: validated non-null pointer.
    unsafe { *out_beats = seconds * state.bpm / 60.0 };
    SUCCESS
}

pub unsafe extern "C" fn CAClockAddListener(
    clock: *mut c_void,
    _listener_proc: *mut c_void,
    _user_data: *mut c_void,
) -> i32 {
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().and_then(|m| m.get(&(clock as usize))).is_none() {
        return PARAM_ERR;
    }
    SUCCESS
}

pub unsafe extern "C" fn CAClockRemoveListener(
    clock: *mut c_void,
    _listener_proc: *mut c_void,
    _user_data: *mut c_void,
) -> i32 {
    let guard = CLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().and_then(|m| m.get(&(clock as usize))).is_none() {
        return PARAM_ERR;
    }
    SUCCESS
}

exports::exports! {
    functions {
        "CAClockNew" => CAClockNew,
        "CAClockDispose" => CAClockDispose,
        "CAClockStart" => CAClockStart,
        "CAClockStop" => CAClockStop,
        "CAClockArm" => CAClockArm,
        "CAClockDisarm" => CAClockDisarm,
        "CAClockGetCurrentTime" => CAClockGetCurrentTime,
        "CAClockGetStartTime" => CAClockGetStartTime,
        "CAClockSetCurrentTime" => CAClockSetCurrentTime,
        "CAClockGetPlayRate" => CAClockGetPlayRate,
        "CAClockSetPlayRate" => CAClockSetPlayRate,
        "CAClockGetPropertyInfo" => CAClockGetPropertyInfo,
        "CAClockGetProperty" => CAClockGetProperty,
        "CAClockSetProperty" => CAClockSetProperty,
        "CAClockSMPTETimeToSeconds" => CAClockSMPTETimeToSeconds,
        "CAClockSecondsToSMPTETime" => CAClockSecondsToSMPTETime,
        "CAClockBeatsToSeconds" => CAClockBeatsToSeconds,
        "CAClockSecondsToBeats" => CAClockSecondsToBeats,
        "CAClockAddListener" => CAClockAddListener,
        "CAClockRemoveListener" => CAClockRemoveListener,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_advances_while_running_and_holds_when_stopped() {
        let mut clock = std::ptr::null_mut();
        unsafe {
            assert_eq!(CAClockNew(0, &mut clock), SUCCESS);
            assert!(!clock.is_null());

            let mut set = CAClockTime::default();
            set.format = FORMAT_SECONDS;
            set.set_f64(10.0);
            assert_eq!(CAClockSetCurrentTime(clock, &set), SUCCESS);

            assert_eq!(CAClockStart(clock), SUCCESS);
            std::thread::sleep(std::time::Duration::from_millis(10));

            let mut cur = CAClockTime::default();
            assert_eq!(CAClockGetCurrentTime(clock, FORMAT_SECONDS, &mut cur), SUCCESS);
            assert!(cur.as_f64() > 10.0);

            let mut start = CAClockTime::default();
            assert_eq!(CAClockGetStartTime(clock, FORMAT_SECONDS, &mut start), SUCCESS);
            assert!((start.as_f64() - 10.0).abs() < 1e-6);

            assert_eq!(CAClockStop(clock), SUCCESS);
            let mut stopped1 = CAClockTime::default();
            assert_eq!(CAClockGetCurrentTime(clock, FORMAT_SECONDS, &mut stopped1), SUCCESS);
            std::thread::sleep(std::time::Duration::from_millis(5));
            let mut stopped2 = CAClockTime::default();
            assert_eq!(CAClockGetCurrentTime(clock, FORMAT_SECONDS, &mut stopped2), SUCCESS);
            assert_eq!(stopped1.as_f64(), stopped2.as_f64());

            assert_eq!(CAClockDispose(clock), SUCCESS);
            assert_eq!(CAClockDispose(clock), PARAM_ERR);
        }
    }
}
