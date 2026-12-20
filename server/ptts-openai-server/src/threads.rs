//! How wide to make the worker pools, decided once at process start.
//!
//! The xn pool and the tokio runtime both fix their width when first created, and both default
//! to the number of cores online at that moment. On the Echo Dot the kernel takes cores offline
//! at idle and brings them back under load, so a process started while idle would stay narrow for
//! its whole life. The width therefore comes from `/sys/devices/system/cpu/possible`, then the
//! online map, then `available_parallelism`.
//!
//! `RAYON_NUM_THREADS`, when 1 or more, sets the pool width instead. The tokio width always
//! comes from the census. Both are logged once at start.

/// One process start's re-evaluated widths, with the census context that
/// decided them. Built once in [`census`] and logged by `main`.
#[derive(Debug)]
pub struct WidthCensus {
    /// Participants the xn pool will freeze at (the pool is `workers + 1`
    /// wide; `xn-worker-<ith>` threads = `pool - 1`).
    pub pool: usize,
    /// Worker threads the tokio runtime is built with.
    pub io: usize,
    /// Which census signal decided the IO width: `possible`, `online`,
    /// `parallelism`, or `fallback` (nothing readable at all).
    pub source: &'static str,
    /// Raw `/sys/devices/system/cpu/possible` content, if readable.
    pub possible: Option<String>,
    /// Raw `/sys/devices/system/cpu/online` content, if readable.
    pub online: Option<String>,
}

/// Read the core population once and decide both widths.
pub fn census() -> WidthCensus {
    let possible_raw = read_cpu_map("possible");
    let online_raw = read_cpu_map("online");
    let possible = possible_raw.as_deref().and_then(count_cpu_list);
    let online = online_raw.as_deref().and_then(count_cpu_list);
    let parallelism = std::thread::available_parallelism().ok().map(usize::from);
    let env = env_threads();
    let io = decide_width(None, possible, online, parallelism);
    WidthCensus {
        // The pool honors an explicit RAYON_NUM_THREADS pin; everything else
        // (production, the census) takes the same census width as the IO layer.
        pool: decide_width(env, possible, online, parallelism),
        io,
        source: if possible.is_some() {
            "possible"
        } else if online.is_some() {
            "online"
        } else if parallelism.is_some() {
            "parallelism"
        } else {
            "fallback"
        },
        possible: possible_raw,
        online: online_raw,
    }
}

/// The width precedence as one pure decision, so the rule is unit-testable
/// without touching the process environment: an explicit override wins; else
/// the stable `possible` population; else the (lottery-prone) `online` map;
/// else `available_parallelism`; else 1. Never returns 0 — a pool or runtime
/// of width 0 is not a thing, and `get_num_threads`' own floor is `.max(1)`.
fn decide_width(
    env: Option<usize>,
    possible: Option<usize>,
    online: Option<usize>,
    parallelism: Option<usize>,
) -> usize {
    env.filter(|&n| n >= 1)
        .or(possible.filter(|&n| n >= 1))
        .or(online.filter(|&n| n >= 1))
        .or(parallelism.filter(|&n| n >= 1))
        .unwrap_or(1)
}

/// `RAYON_NUM_THREADS` when it carries a usable width (≥1). The same
/// `> 0` filter [`xn::get_num_threads`] applies, so an override here and the
/// pool's own fallback can never disagree; `0`/garbage falls through to the
/// census exactly as it falls through to `num_cpus::get()` today.
fn env_threads() -> Option<usize> {
    std::env::var("RAYON_NUM_THREADS").ok().and_then(|s| s.trim().parse().ok()).filter(|&n| n >= 1)
}

/// One kernel CPU list (`/sys/devices/system/cpu/possible` is `0-3` on the
/// Dot), as a count. `None` on anything malformed — the caller falls through
/// to the next signal rather than guessing.
fn count_cpu_list(list: &str) -> Option<usize> {
    let mut total = 0usize;
    for part in list.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return None;
        }
        match part.split_once('-') {
            Some((lo, hi)) => {
                let lo: usize = lo.trim().parse().ok()?;
                let hi: usize = hi.trim().parse().ok()?;
                if hi < lo {
                    return None;
                }
                total += hi - lo + 1;
            }
            None => {
                part.parse::<usize>().ok()?;
                total += 1;
            }
        }
    }
    if total == 0 { None } else { Some(total) }
}

/// One `/sys/devices/system/cpu/<which>` map, trimmed; `None` when the node
/// is missing or unreadable (non-Linux hosts, exotic kernels), which is the
/// fall-through, not a failure.
fn read_cpu_map(which: &str) -> Option<String> {
    std::fs::read_to_string(format!("/sys/devices/system/cpu/{which}"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_cpu_list_formats_parse_to_counts() {
        // The formats this board's sysfs actually emits, plus the degenerate ones.
        assert_eq!(count_cpu_list("0-3"), Some(4));
        assert_eq!(count_cpu_list("0-3\n"), Some(4)); // read_cpu_map trims; be safe anyway
        assert_eq!(count_cpu_list("0"), Some(1));
        assert_eq!(count_cpu_list("0-1,3"), Some(3));
        assert_eq!(count_cpu_list("0,2"), Some(2));
        assert_eq!(count_cpu_list("0-3,5-6"), Some(6));
        assert_eq!(count_cpu_list(" 0 - 3 "), Some(4));
        // Malformed: fall through, never guess.
        assert_eq!(count_cpu_list(""), None);
        assert_eq!(count_cpu_list("   "), None);
        assert_eq!(count_cpu_list("0-"), None);
        assert_eq!(count_cpu_list("-3"), None);
        assert_eq!(count_cpu_list("3-0"), None);
        assert_eq!(count_cpu_list("x-3"), None);
        assert_eq!(count_cpu_list("0-3,x"), None);
        assert_eq!(count_cpu_list("0,,3"), None);
    }

    #[test]
    fn an_explicit_env_pin_wins_for_the_pool_only() {
        // Pool path (census() feeds the env value through): env wins ...
        assert_eq!(decide_width(Some(2), Some(4), Some(4), Some(4)), 2);
        // ... then the stable population beats the idle lottery: possible=4
        // with online=1 (the restart-hazard instant) still widths to 4.
        assert_eq!(decide_width(None, Some(4), Some(1), Some(4)), 4);
        // No possible map: the online map is the next signal.
        assert_eq!(decide_width(None, None, Some(2), Some(4)), 2);
        // Neither map (non-Linux): available_parallelism decides.
        assert_eq!(decide_width(None, None, None, Some(8)), 8);
        // Nothing readable at all: width 1, never 0.
        assert_eq!(decide_width(None, None, None, None), 1);
        // A 0 env value falls through exactly like today's pool (xn's own
        // `Some(x) if x > 0` filter).
        assert_eq!(decide_width(Some(0), Some(4), None, None), 4);
    }

    #[test]
    fn the_io_width_never_follows_the_env_knob() {
        // census() decides the IO width with the env slot empty — the
        // single-variable contract that lets a RAYON_NUM_THREADS width sweep
        // move the pool alone. Pin it against whatever the ambient env says.
        let c = census();
        let possible = c.possible.as_deref().and_then(count_cpu_list);
        let online = c.online.as_deref().and_then(count_cpu_list);
        let parallelism = std::thread::available_parallelism().ok().map(usize::from);
        assert_eq!(c.io, decide_width(None, possible, online, parallelism));
        // And the pool side is the same decision WITH the env slot filled.
        assert_eq!(c.pool, decide_width(env_threads(), possible, online, parallelism));
    }

    #[test]
    fn the_census_never_yields_zero_and_reads_a_real_machine() {
        let c = census();
        assert!(c.pool >= 1);
        assert!(c.io >= 1);
        // On this build host (and on the Dot) Linux exposes the maps; on other
        // platforms the fallback chain decides and `source` names it.
        if std::path::Path::new("/sys/devices/system/cpu/possible").exists() {
            assert_eq!(c.source, "possible");
            assert_eq!(c.possible.as_deref().and_then(count_cpu_list), Some(c.io));
        }
        // Production parity (v4 amendment 1): the Dot's census is 4 — asserted
        // on-device by the restart drill, not here.
    }

    #[test]
    fn the_env_read_matches_xn_get_num_threads_filter() {
        // Whatever the process env says, env_threads() must agree with the
        // >0 filter xn's get_num_threads applies, or the pool freeze and this
        // census would disagree about an override.
        match std::env::var("RAYON_NUM_THREADS") {
            Ok(v) => {
                let parsed = v.trim().parse::<usize>().ok();
                assert_eq!(
                    env_threads(),
                    parsed.filter(|&n| n >= 1),
                    "env_threads must mirror xn::get_num_threads' filter"
                );
            }
            Err(_) => assert_eq!(env_threads(), None),
        }
    }
}
