//! A global allocator that keeps freed large blocks for reuse.
//!
//! musl serves every allocation above about 128 KiB with its own `mmap` and returns it with
//! `munmap` when freed. Decoding allocates and frees tensors of the same few sizes for every
//! batch, so each one came back as fresh pages: measured on the Dot, one 9.6 s request took
//! 460,000 page faults and 4.6 s of kernel CPU, 16% of the server's CPU time.
//!
//! Blocks of at least [`MIN`] bytes are kept on free, evicting the oldest kept blocks past
//! [`SLOTS`] blocks or [`CAP`] bytes, and an allocation of the same alignment takes back the
//! smallest kept block that fits and is at most a quarter larger. The
//! slots are a fixed array behind a spin lock, so the allocator never allocates itself.
//! Everything else goes straight to the system allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Smallest block kept: below this, musl's own heap groups serve it well.
const MIN: usize = 4 * 1024;
/// Most bytes kept at once.
const CAP: usize = 64 * 1024 * 1024;
const SLOTS: usize = 512;

#[derive(Clone, Copy)]
struct Slot {
    ptr: usize,
    size: usize,
    align: usize,
}

struct Cache {
    slots: [Slot; SLOTS],
    used: usize,
    bytes: usize,
}

pub struct KeepAlloc {
    lock: AtomicBool,
    cache: UnsafeCell<Cache>,
}

// SAFETY: `cache` is only touched while `lock` is held.
unsafe impl Sync for KeepAlloc {}

impl KeepAlloc {
    pub const fn new() -> Self {
        Self {
            lock: AtomicBool::new(false),
            cache: UnsafeCell::new(Cache {
                slots: [Slot { ptr: 0, size: 0, align: 0 }; SLOTS],
                used: 0,
                bytes: 0,
            }),
        }
    }

    fn with<R>(&self, f: impl FnOnce(&mut Cache) -> R) -> R {
        while self
            .lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
        // Released on drop, so a panic inside `f` cannot leave every other thread spinning.
        struct Unlock<'a>(&'a AtomicBool);
        impl Drop for Unlock<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _unlock = Unlock(&self.lock);
        // SAFETY: the lock is held until `_unlock` drops.
        f(unsafe { &mut *self.cache.get() })
    }

    /// The smallest kept block of `layout`'s alignment that holds `layout.size()` bytes and is
    /// at most a quarter larger. A larger block is safe to hand out: musl's `free` ignores the
    /// size `dealloc` passes, and the cache then records the smaller size it is freed with.
    fn take(&self, layout: Layout) -> *mut u8 {
        let (size, align) = (layout.size(), layout.align());
        let most = size + size / 4;
        self.with(|c| {
            let mut best = usize::MAX;
            for i in 0..c.used {
                let s = c.slots[i];
                if s.align == align
                    && s.size >= size
                    && s.size <= most
                    && (best == usize::MAX || s.size < c.slots[best].size)
                {
                    best = i;
                    if s.size == size {
                        break;
                    }
                }
            }
            if best == usize::MAX {
                return std::ptr::null_mut();
            }
            let s = c.slots[best];
            // Keep the slots oldest first: close the gap.
            c.slots.copy_within(best + 1..c.used, best);
            c.used -= 1;
            c.bytes -= s.size;
            s.ptr as *mut u8
        })
    }
}

impl Default for KeepAlloc {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: every block handed out comes from `System` with the same layout it is later freed or
// reused with; a kept block is owned by the cache alone until it is handed out again.
unsafe impl GlobalAlloc for KeepAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= MIN {
            let p = self.take(layout);
            if !p.is_null() {
                return p;
            }
        }
        // SAFETY: forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= MIN {
            let p = self.take(layout);
            if !p.is_null() {
                // SAFETY: `p` holds `layout.size()` bytes.
                unsafe { std::ptr::write_bytes(p, 0, layout.size()) };
                return p;
            }
        }
        // SAFETY: forwarded unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() >= MIN {
            if layout.size() > CAP {
                // SAFETY: forwarded unchanged.
                return unsafe { System.dealloc(ptr, layout) };
            }
            // Keep the new block; make room by evicting the oldest, which are freed after the
            // lock is dropped. Sizes drift as the attention cache grows, so old ones go stale.
            // At most EVICT oldest blocks, plus the new one when they did not make room.
            const EVICT: usize = 8;
            let mut evict = [Slot { ptr: 0, size: 0, align: 0 }; EVICT + 1];
            let mut n_evict = 0;
            self.with(|c| {
                let mut drop_n = 0;
                while drop_n < c.used
                    && n_evict < EVICT
                    && (c.used - drop_n >= SLOTS || c.bytes + layout.size() > CAP)
                {
                    evict[n_evict] = c.slots[drop_n];
                    c.bytes -= c.slots[drop_n].size;
                    n_evict += 1;
                    drop_n += 1;
                }
                c.slots.copy_within(drop_n..c.used, 0);
                c.used -= drop_n;
                if c.used < SLOTS && c.bytes + layout.size() <= CAP {
                    c.slots[c.used] =
                        Slot { ptr: ptr as usize, size: layout.size(), align: layout.align() };
                    c.used += 1;
                    c.bytes += layout.size();
                } else {
                    evict[n_evict] =
                        Slot { ptr: ptr as usize, size: layout.size(), align: layout.align() };
                    n_evict += 1;
                }
            });
            for s in &evict[..n_evict] {
                // SAFETY: each evicted block came from `System` with this size and alignment
                // (or a larger size, which musl's `free` ignores).
                unsafe {
                    System.dealloc(
                        s.ptr as *mut u8,
                        Layout::from_size_align_unchecked(s.size, s.align),
                    )
                };
            }
            return;
        }
        // SAFETY: forwarded unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_freed_large_block_is_handed_back_for_the_same_layout() {
        let a = KeepAlloc::new();
        let l = Layout::from_size_align(MIN * 2, 16).unwrap();
        // SAFETY: each block is freed once, with the layout it was allocated with.
        unsafe {
            let p = a.alloc(l);
            a.dealloc(p, l);
            let q = a.alloc_zeroed(l);
            assert_eq!(p, q);
            assert!(std::slice::from_raw_parts(q, l.size()).iter().all(|&b| b == 0));
            let other = Layout::from_size_align(MIN * 3, 16).unwrap();
            let r = a.alloc(other);
            assert_ne!(r, q);
            a.dealloc(q, l);
            a.dealloc(r, other);
        }
    }

    #[test]
    fn a_full_cache_evicts_its_oldest_block() {
        let a = KeepAlloc::new();
        let l = Layout::from_size_align(CAP / 2, 16).unwrap();
        // SAFETY: each block is freed once, with the layout it was allocated with.
        unsafe {
            let (p, q, r) = (a.alloc(l), a.alloc(l), a.alloc(l));
            a.dealloc(p, l);
            a.dealloc(q, l);
            a.dealloc(r, l);
            a.with(|c| {
                assert_eq!(c.used, 2);
                assert_eq!((c.slots[0].ptr, c.slots[1].ptr), (q as usize, r as usize));
            });
            let bigger = Layout::from_size_align(CAP / 2 - 100, 16).unwrap();
            assert_eq!(a.alloc(bigger), q, "a block up to a quarter larger fits");
        }
    }

    #[test]
    fn a_block_too_big_for_eight_evictions_goes_back_to_the_system() {
        // The case that hung the server: the cache is full of small blocks, eight evictions do
        // not make room, and the new block itself must be freed too.
        let a = KeepAlloc::new();
        let small = Layout::from_size_align(CAP / 16, 16).unwrap();
        let big = Layout::from_size_align(CAP / 16 * 12, 16).unwrap();
        // SAFETY: each block is freed once, with the layout it was allocated with.
        unsafe {
            let ps: Vec<_> = (0..16).map(|_| a.alloc(small)).collect();
            for &p in &ps {
                a.dealloc(p, small);
            }
            let b = a.alloc(big);
            a.dealloc(b, big);
            a.with(|c| assert_eq!((c.used, c.bytes), (8, CAP / 2)));
            // The lock was released: another call gets through.
            let q = a.alloc(small);
            a.dealloc(q, small);
        }
    }

    #[test]
    fn small_blocks_and_blocks_past_the_cap_go_back_to_the_system() {
        let a = KeepAlloc::new();
        let small = Layout::from_size_align(64, 8).unwrap();
        let huge = Layout::from_size_align(CAP + 1, 16).unwrap();
        // SAFETY: as above.
        unsafe {
            let p = a.alloc(small);
            a.dealloc(p, small);
            let h = a.alloc(huge);
            a.dealloc(h, huge);
        }
        a.with(|c| assert_eq!((c.used, c.bytes), (0, 0)));
    }
}
