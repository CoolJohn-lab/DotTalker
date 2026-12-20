//! The `--profile-out` profiler: a SIGPROF sampler written in C, linked in by `build.rs` when
//! the `sigprof` feature is on. SIGURG writes the samples early; shutdown writes them again.

use std::ffi::c_char;
use std::os::raw::c_int;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

unsafe extern "C" {
    /// Spawn the dedicated sampler thread, which installs the gated SIGPROF
    /// handler + SIGURG flush handler on itself and arms ITIMER_PROF (README
    /// steps 1-2). Returns 0 when the thread was spawned; failures of the
    /// install/arm steps themselves are reported on stderr by the bridge and
    /// leave serving untouched (a diagnostic never takes down the server).
    fn ptts_sigprof_sampler_start(path: *const c_char) -> c_int;
    /// Ask the sampler thread to disarm, write the final dump and exit; joins
    /// it. No-op when the sampler was never started.
    fn ptts_sigprof_sampler_stop();
}

/// Arm the sampler for the serving phase: the dedicated thread installs the
/// gated handler and arms the gated timer at `PTTS_PROFILE_HZ` (default 250,
/// clamped to the board's 250 Hz tick by the gated sampler). The profile is
/// written to `profile_out` on SIGURG (operator flush) and at shutdown.
pub fn arm_for_serving(profile_out: &Path) {
    match std::ffi::CString::new(profile_out.as_os_str().as_bytes()) {
        Ok(path) => {
            // SAFETY: `path` is a valid NUL-terminated C string for the call;
            // the bridge copies it (strdup) and keeps it for the thread.
            let rc = unsafe { ptts_sigprof_sampler_start(path.as_ptr()) };
            if rc == 0 {
                tracing::info!(
                    path = %profile_out.display(),
                    "sigprof sampler armed for the serving phase (SIGURG flushes early; final dump at shutdown)"
                );
            } else {
                tracing::warn!(
                    path = %profile_out.display(),
                    "sigprof sampler could not start; serving continues without a profile (see stderr)"
                );
            }
        }
        Err(_) => tracing::warn!(
            path = %profile_out.display(),
            "sigprof sampler: profile path contains a NUL; serving continues without a profile"
        ),
    }
}

/// Write the final dump at shutdown (README step 3: "Dump on SIGURG ... and at
/// shutdown"). A no-op when the sampler was never armed.
pub fn shutdown_dump() {
    // SAFETY: the bridge's stop is a no-op unless start succeeded, and joins
    // the sampler thread so the dump completes before returning.
    unsafe { ptts_sigprof_sampler_stop() };
}
