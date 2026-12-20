//! Stands in for the profiler in builds without the `sigprof` feature.

use std::path::Path;

pub fn arm_for_serving(_profile_out: &Path) {
    tracing::warn!("--profile-out is ignored: this build has no `sigprof` feature");
}

pub fn shutdown_dump() {}
