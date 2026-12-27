use std::process::{Command, Stdio};

/// `rosemary prefix info <prefix> | head -1`: the reader is gone before the
/// report is written.
#[test]
fn prefix_info_outlives_a_reader_that_leaves_early() {
    let directory =
        std::env::temp_dir().join(format!("rosemary-prefix-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    let rosemary = |action: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rosemary"));
        command.arg("prefix").args(action).arg(&directory);
        command
    };
    let created = rosemary(&["create", "--no-base"]).output().unwrap();
    assert!(created.status.success(), "{created:?}");

    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let told = rosemary(&["info"])
        .stdout(writer)
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    std::fs::remove_dir_all(&directory).unwrap();
    assert!(told.status.success(), "{told:?}");
    assert!(told.stderr.is_empty(), "{told:?}");
}
