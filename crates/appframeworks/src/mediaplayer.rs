use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

use objc::class::Class;
use objc::object::Id;
use objc::sel::Sel;

const CLASSES: &[&CStr] = &[
    c"MPNowPlayingInfoCenter",
    c"MPRemoteCommandCenter",
    c"MPRemoteCommand",
    c"MPFeedbackCommand",
    c"MPSkipIntervalCommand",
    c"MPChangePlaybackRateCommand",
    c"MPChangePlaybackPositionCommand",
    c"MPChangeRepeatModeCommand",
    c"MPChangeShuffleModeCommand",
    c"MPRatingCommand",
    c"MPMediaItemArtwork",
    c"MPRemoteCommandEvent",
    c"MPChangePlaybackPositionCommandEvent",
    c"MPChangePlaybackRateCommandEvent",
    c"MPSkipIntervalCommandEvent",
    c"MPSeekCommandEvent",
    c"MPFeedbackCommandEvent",
];

const STRINGS: &[(&str, &str)] = &[
    ("_MPMediaItemPropertyTitle", "title"),
    ("_MPMediaItemPropertyAlbumTitle", "albumTitle"),
    ("_MPMediaItemPropertyArtist", "artist"),
    ("_MPMediaItemPropertyAlbumArtist", "albumArtist"),
    ("_MPMediaItemPropertyArtwork", "artwork"),
    ("_MPMediaItemPropertyPlaybackDuration", "playbackDuration"),
    ("_MPMediaItemPropertyGenre", "genre"),
    ("_MPMediaItemPropertyComposer", "composer"),
    ("_MPMediaItemPropertyAlbumTrackNumber", "albumTrackNumber"),
    ("_MPMediaItemPropertyAlbumTrackCount", "albumTrackCount"),
    ("_MPNowPlayingInfoPropertyElapsedPlaybackTime", "MPNowPlayingInfoPropertyElapsedPlaybackTime"),
    ("_MPNowPlayingInfoPropertyPlaybackRate", "MPNowPlayingInfoPropertyPlaybackRate"),
    ("_MPNowPlayingInfoPropertyDefaultPlaybackRate", "MPNowPlayingInfoPropertyDefaultPlaybackRate"),
    ("_MPNowPlayingInfoPropertyPlaybackQueueIndex", "MPNowPlayingInfoPropertyPlaybackQueueIndex"),
    ("_MPNowPlayingInfoPropertyPlaybackQueueCount", "MPNowPlayingInfoPropertyPlaybackQueueCount"),
    ("_MPNowPlayingInfoPropertyChapterNumber", "MPNowPlayingInfoPropertyChapterNumber"),
    ("_MPNowPlayingInfoPropertyChapterCount", "MPNowPlayingInfoPropertyChapterCount"),
    ("_MPNowPlayingInfoPropertyMediaType", "MPNowPlayingInfoPropertyMediaType"),
    ("_MPNowPlayingInfoPropertyAssetURL", "MPNowPlayingInfoPropertyAssetURL"),
    ("_MPNowPlayingInfoPropertyIsLiveStream", "MPNowPlayingInfoPropertyIsLiveStream"),
    ("_MPNowPlayingInfoPropertyPlaybackProgress", "MPNowPlayingInfoPropertyPlaybackProgress"),
];

static NOW_PLAYING_INFO: AtomicUsize = AtomicUsize::new(0);
static PLAYBACK_STATE: AtomicIsize = AtomicIsize::new(0);

unsafe extern "C" fn default_center(class: Id, _sel: Sel) -> Id {
    static CENTER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CENTER.get_or_init(|| {
        let cls = unsafe { objc::class::from_ptr(class as *const Class) }
            .expect("MPNowPlayingInfoCenter");
        let obj = objc::object::create_instance(cls, 0);
        objc::arc::retain(obj);
        obj as usize
    }) as Id
}

unsafe extern "C" fn now_playing_info(_receiver: Id, _sel: Sel) -> Id {
    NOW_PLAYING_INFO.load(Ordering::Acquire) as Id
}

unsafe extern "C" fn set_now_playing_info(_receiver: Id, _sel: Sel, info: Id) {
    let retained = if info.is_null() {
        0
    } else {
        objc::arc::retain(info) as usize
    };
    let prev = NOW_PLAYING_INFO.swap(retained, Ordering::AcqRel);
    if prev != 0 {
        objc::arc::release(prev as Id);
    }
}

unsafe extern "C" fn playback_state(_receiver: Id, _sel: Sel) -> isize {
    PLAYBACK_STATE.load(Ordering::Acquire)
}

unsafe extern "C" fn set_playback_state(_receiver: Id, _sel: Sel, state: isize) {
    PLAYBACK_STATE.store(state, Ordering::Release);
}

unsafe extern "C" fn shared_command_center(class: Id, _sel: Sel) -> Id {
    static CENTER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CENTER.get_or_init(|| {
        let cls = unsafe { objc::class::from_ptr(class as *const Class) }
            .expect("MPRemoteCommandCenter");
        let obj = objc::object::create_instance(cls, 0);
        objc::arc::retain(obj);
        obj as usize
    }) as Id
}

unsafe extern "C" fn shared_command(_receiver: Id, _sel: Sel) -> Id {
    static CMD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CMD.get_or_init(|| {
        let cls = objc::class::lookup(c"MPRemoteCommand").expect("MPRemoteCommand");
        let obj = objc::object::create_instance(cls, 0);
        objc::arc::retain(obj);
        obj as usize
    }) as Id
}

unsafe extern "C" fn cmd_is_enabled(_receiver: Id, _sel: Sel) -> u8 {
    1
}
unsafe extern "C" fn cmd_set_enabled(_receiver: Id, _sel: Sel, _enabled: u8) {}
unsafe extern "C" fn cmd_add_target_handler(receiver: Id, _sel: Sel, _handler: Id) -> Id {
    receiver
}
unsafe extern "C" fn cmd_noop_2(_receiver: Id, _sel: Sel, _a: Id, _b: Id) {}
unsafe extern "C" fn cmd_noop_1(_receiver: Id, _sel: Sel, _a: Id) {}

pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        for &name in CLASSES {
            corefoundation::base::abstract_class(name, None);
        }

        if let Some(center) = objc::class::lookup(c"MPNowPlayingInfoCenter") {
            center.metaclass().replace_method(
                objc::sel::get("defaultCenter"),
                default_center as *const c_void,
                c"@16@0:8",
            );
            center.replace_method(
                objc::sel::get("nowPlayingInfo"),
                now_playing_info as *const c_void,
                c"@16@0:8",
            );
            center.replace_method(
                objc::sel::get("setNowPlayingInfo:"),
                set_now_playing_info as *const c_void,
                c"v24@0:8@16",
            );
            center.replace_method(
                objc::sel::get("playbackState"),
                playback_state as *const c_void,
                c"q16@0:8",
            );
            center.replace_method(
                objc::sel::get("setPlaybackState:"),
                set_playback_state as *const c_void,
                c"v24@0:8q16",
            );
        }

        if let Some(cmd_center) = objc::class::lookup(c"MPRemoteCommandCenter") {
            cmd_center.metaclass().replace_method(
                objc::sel::get("sharedCommandCenter"),
                shared_command_center as *const c_void,
                c"@16@0:8",
            );
            for sel in [
                "pauseCommand",
                "playCommand",
                "stopCommand",
                "togglePlayPauseCommand",
                "nextTrackCommand",
                "previousTrackCommand",
                "skipForwardCommand",
                "skipBackwardCommand",
                "seekForwardCommand",
                "seekBackwardCommand",
                "changePlaybackRateCommand",
                "changePlaybackPositionCommand",
                "changeRepeatModeCommand",
                "changeShuffleModeCommand",
                "likeCommand",
                "dislikeCommand",
                "bookmarkCommand",
                "ratingCommand",
            ] {
                cmd_center.replace_method(
                    objc::sel::get(sel),
                    shared_command as *const c_void,
                    c"@16@0:8",
                );
            }
        }

        if let Some(cmd) = objc::class::lookup(c"MPRemoteCommand") {
            cmd.replace_method(
                objc::sel::get("isEnabled"),
                cmd_is_enabled as *const c_void,
                c"B16@0:8",
            );
            cmd.replace_method(
                objc::sel::get("setEnabled:"),
                cmd_set_enabled as *const c_void,
                c"v20@0:8B16",
            );
            cmd.replace_method(
                objc::sel::get("addTargetWithHandler:"),
                cmd_add_target_handler as *const c_void,
                c"@24@0:8@?16",
            );
            cmd.replace_method(
                objc::sel::get("addTarget:action:"),
                cmd_noop_2 as *const c_void,
                c"v32@0:8@16:24",
            );
            cmd.replace_method(
                objc::sel::get("removeTarget:"),
                cmd_noop_1 as *const c_void,
                c"v24@0:8@16",
            );
            cmd.replace_method(
                objc::sel::get("removeTarget:action:"),
                cmd_noop_2 as *const c_void,
                c"v32@0:8@16:24",
            );
        }
    });
}

pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    let mut out = corefoundation::base::string_globals(STRINGS);
    out.extend(crate::export_classes(CLASSES));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn now_playing_center_and_remote_commands() {
        bootstrap();
        let center_cls = objc::class::lookup(c"MPNowPlayingInfoCenter").unwrap();
        let center: Id = unsafe {
            objc::msg_send!(
                objc::class::ptr(center_cls) as Id,
                objc::sel::get("defaultCenter");
                Id
            )
        };
        assert!(!center.is_null());
        unsafe {
            objc::msg_send!(center, objc::sel::get("setPlaybackState:"), 1isize => isize; ());
            let st: isize = objc::msg_send!(center, objc::sel::get("playbackState"); isize);
            assert_eq!(st, 1);
        }
    }
}
