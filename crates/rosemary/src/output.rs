//! Standard output for what the driver itself reports.

use std::fmt::Arguments;
use std::io::{ErrorKind, Write};

/// `println!` for a reader that may leave early, as `head -1` does. std's
/// panics on the closed pipe, which `panic = "abort"` makes a crash.
macro_rules! println {
    ($($arg:tt)*) => { $crate::output::line(format_args!($($arg)*)) };
}

/// Write one line. With nobody left to read it the command still carries on:
/// one that changes a prefix must not stop half way.
pub(crate) fn line(text: Arguments<'_>) {
    match writeln!(std::io::stdout(), "{text}") {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => {
            panic!("failed printing to stdout: {e}")
        }
        _ => {}
    }
}
