//! Thread-local scratch-buffer registry (P3 3d).
//!
//! The decode loop allocates and frees the same handful of buffers over and over:
//! the quantized lhs blocks of every matmul, the `QLinear` output vector, and the
//! outputs of the elementwise tensor ops that sit between them. Measured against
//! fresh allocation, a pooled buffer costs 0.70 µs of CPU and zero page faults
//! where a fresh one costs 19.7 µs and 1.6 minor faults (w04, p04) -- 28x, and the
//! faults are what the Dot feels as tail latency.
//!
//! The registry is deliberately dumb:
//!
//! * **Thread-local.** No locks, no cross-thread handoff. A buffer allocated on
//!   one thread and dropped on another simply joins the dropping thread's pool;
//!   `Vec<T>` moves are sound because `WithDType` implies `Send + Sync`.
//! * **Truncate-only.** A pooled buffer is handed out only when its *length*
//!   already covers the request, then truncated. Growing a length would need
//!   `set_len` and an uninitialized-memory contract this module does not ask any
//!   caller to honor; shrinking is plain safe Rust.
//! * **Stale contents are the caller's problem.** What comes out may hold the
//!   previous tenant's bytes, exactly like fresh `malloc` memory. Callers that
//!   read before writing must initialize or fill -- which is what every tenant
//!   here already does (`from_float` overwrites every block, `QLinear::forward`
//!   zeroes its dst).
//! * **Capped.** At most [`MAX_PER_CLASS`] buffers per (type, size class) and
//!   [`MAX_BYTES`] pooled bytes per thread; beyond that, buffers are freed
//!   normally. musl does not return freed pages to the OS, so the ratchet on
//!   peak RSS is bounded here rather than left to the allocator.
//! * **Tear-down safe.** Access goes through `try_with`: while a thread-local is
//!   being destroyed, a take falls back to fresh allocation and a recycle falls
//!   back to a normal free. No panics, no leaks, no `unsafe`.

use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::collections::HashMap;

/// Pooled buffers kept per (type, size class).
const MAX_PER_CLASS: usize = 3;
/// Total pooled bytes kept per thread, buffers' capacities included.
const MAX_BYTES: usize = 4 * 1024 * 1024;
/// How far above the request's own size class a take keeps looking before
/// settling for fresh allocation. Bounded so a miss stays cheap.
const MAX_CLASS_PROBE: usize = 64;

struct Pool {
    bufs: Vec<Box<dyn Any>>,
    /// Sum of the pooled buffers' capacities, for [`MAX_BYTES`].
    bytes: usize,
}

struct Registry {
    pools: HashMap<(TypeId, usize), Pool>,
    total: usize,
}

thread_local! {
    static REGISTRY: RefCell<Registry> =
        RefCell::new(Registry { pools: HashMap::new(), total: 0 });
}

/// The size class a length falls into: the smallest power of two that covers it.
/// Buffers are filed by *capacity* class, which truncation never shrinks, so a
/// buffer stays in its true class for its whole life.
fn size_class(len: usize) -> usize {
    len.next_power_of_two().max(1)
}

/// Hand back a `Vec<T>` of at least `len` elements from this thread's pool, or
/// build one with `fresh`.
///
/// On a hit the buffer is truncated to `len` and its stale contents are kept --
/// see the module docs. On a miss `fresh` runs and its result is returned
/// unmodified; recycle it later with [`recycle_vec`] to make the next take of a
/// compatible length a hit.
pub(crate) fn take_vec<T: Any>(len: usize, fresh: impl FnOnce() -> Vec<T>) -> Vec<T> {
    if len == 0 {
        return fresh();
    }
    let type_id = TypeId::of::<Vec<T>>();
    let taken = REGISTRY.try_with(|registry| {
        let mut registry = registry.borrow_mut();
        let mut class = size_class(len);
        let top = size_class(len).saturating_mul(MAX_CLASS_PROBE);
        while class <= top {
            // The pool borrow ends with this block, so the entry can be removed
            // below while nothing borrows the map.
            let found = {
                let Some(pool) = registry.pools.get_mut(&(type_id, class)) else {
                    class *= 2;
                    continue;
                };
                // A buffer qualifies when its length already covers the request;
                // prefer the back of the pool.
                let pos = (0..pool.bufs.len()).rev().find(|&pos| {
                    pool.bufs[pos].downcast_ref::<Vec<T>>().is_some_and(|v| v.len() >= len)
                });
                let Some(pos) = pos else {
                    class *= 2;
                    continue;
                };
                // The type id keys the pool, so this downcast cannot fail; were it
                // ever to, the stray buffer is freed and the search goes on.
                let Ok(mut v) = pool.bufs.swap_remove(pos).downcast::<Vec<T>>() else {
                    class *= 2;
                    continue;
                };
                let cap = v.capacity();
                v.truncate(len);
                pool.bytes -= cap;
                (*v, cap, pool.bufs.is_empty())
            };
            registry.total -= found.1;
            if found.2 {
                registry.pools.remove(&(type_id, class));
            }
            return Some(found.0);
        }
        None
    });
    match taken {
        Ok(Some(v)) => v,
        // No compatible buffer, or the thread's locals are already going away:
        // fresh allocation, which every caller's contract already covers.
        _ => fresh(),
    }
}

/// Return a `Vec<T>` to this thread's pool for reuse. Buffers that are empty,
/// over the per-class or per-thread caps, or unreachable because the thread's
/// locals are already being destroyed are freed normally instead.
pub(crate) fn recycle_vec<T: Any>(mut v: Vec<T>) {
    if v.capacity() == 0 {
        return;
    }
    let cap = v.capacity();
    REGISTRY
        .try_with(|registry| {
            let mut registry = registry.borrow_mut();
            let key = (TypeId::of::<Vec<T>>(), size_class(cap));
            let room = match registry.pools.get(&key) {
                Some(pool) => pool.bufs.len() < MAX_PER_CLASS && registry.total + cap <= MAX_BYTES,
                None => registry.total + cap <= MAX_BYTES,
            };
            if !room {
                return;
            }
            let pool =
                registry.pools.entry(key).or_insert_with(|| Pool { bufs: Vec::new(), bytes: 0 });
            pool.bufs.push(Box::new(std::mem::replace(&mut v, Vec::new())));
            pool.bytes += cap;
            registry.total += cap;
        })
        .ok();
    // If `try_with` failed, the closure (and `v`) is dropped here: a normal free.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_hits_a_recycled_buffer_and_keeps_its_stale_contents() {
        let v: Vec<u32> = take_vec(10, || vec![7u32; 10]);
        assert_eq!(v.len(), 10);
        assert!(v.iter().all(|&x| x == 7));
        let cap = v.capacity();
        recycle_vec(v);

        let w: Vec<u32> = take_vec(6, || vec![0u32; 6]);
        assert_eq!(w.len(), 6);
        assert!(
            w.iter().all(|&x| x == 7),
            "the pooled buffer must come back as-is; take never clears"
        );
        assert!(w.capacity() >= cap, "truncate-only take keeps the capacity");
    }

    #[test]
    fn takes_never_grow_a_buffer() {
        let v: Vec<u8> = take_vec(4, || vec![0u8; 4]);
        recycle_vec(v);
        let w: Vec<u8> = take_vec(8, || vec![9u8; 8]);
        assert_eq!(w.len(), 8);
        assert!(w.iter().all(|&x| x == 9), "a longer request must miss");
    }

    #[test]
    fn classes_hold_at_most_max_per_class() {
        for _ in 0..(MAX_PER_CLASS + 2) {
            recycle_vec(vec![1u16; 8]);
        }
        // Each take consumes one pooled buffer and this loop does not put it
        // back, so exactly the capped number can hit.
        let mut hits = 0;
        for _ in 0..(MAX_PER_CLASS + 2) {
            let v: Vec<u16> = take_vec(8, || vec![0u16; 8]);
            if v.iter().any(|&x| x == 1) {
                hits += 1;
            }
        }
        assert_eq!(hits, MAX_PER_CLASS, "only the capped number recycles");
    }

    #[test]
    fn type_ids_do_not_mix() {
        recycle_vec(vec![1u32; 8]);
        let v: Vec<u64> = take_vec(8, || vec![0u64; 8]);
        assert!(v.iter().all(|&x| x == 0), "a u32 buffer must not serve u64");
    }

    #[test]
    fn the_thread_byte_cap_bounds_the_ratchet() {
        let big = MAX_BYTES / 2 + 1;
        let first: Vec<u8> = take_vec(big, || vec![0u8; big]);
        let second: Vec<u8> = take_vec(big, || vec![0u8; big]);
        recycle_vec(first);
        recycle_vec(second); // over the cap: freed, not pooled
        let hit: Vec<u8> = take_vec(big, || vec![0u8; big]);
        assert_eq!(hit.len(), big);
        let miss: Vec<u8> = take_vec(big, || vec![0u8; big]);
        assert!(miss.iter().all(|&x| x == 0), "the second buffer was over cap");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn pools_are_thread_local() {
        std::thread::spawn(|| recycle_vec(vec![5u8; 16])).join().unwrap();
        let v: Vec<u8> = take_vec(16, || vec![0u8; 16]);
        assert!(v.iter().all(|&x| x == 0), "another thread's pool is invisible");
    }

    #[test]
    fn zero_length_takes_go_straight_to_fresh() {
        let v: Vec<u8> = take_vec(0, || Vec::new());
        assert!(v.is_empty());
    }

    /// P3 3d end to end: a CPU tensor that dies with no other owners hands its
    /// buffer to the pool, stale contents and all.
    #[test]
    fn dropped_tensors_reclaim_their_buffers() {
        let t = crate::Tensor::from_vec(vec![42f32; 16], (4, 4), &crate::CPU).unwrap();
        drop(t);
        let w: Vec<f32> = take_vec(16, || vec![0f32; 16]);
        assert!(
            w.iter().all(|&x| x == 42.0),
            "the dropped tensor's buffer must come back with its contents"
        );
    }

    /// ...but a buffer a live view still points at stays out of the pool.
    #[test]
    fn a_live_view_blocks_recycling() {
        let t = crate::Tensor::from_vec(vec![42f32; 16], (4, 4), &crate::CPU).unwrap();
        let v = crate::TensorView::from(&t);
        drop(t);
        let w: Vec<f32> = take_vec(16, || vec![0f32; 16]);
        assert!(w.iter().all(|&x| x == 0.0), "a buffer a view still references must not be pooled");
        drop(v);
    }
}
