//! A direct `x @ W^T` kernel for aarch64.
//!
//! xn-gemm packs its operands into panels before it multiplies, which pays off when both sides
//! have many rows. A linear layer applied to a few positions multiplies a handful of rows by a
//! weight it reads once, and there the packing and blocking cost about as much as the multiply.
//! This kernel reads the operands where they are: both are contiguous along `k`, so every output
//! is a dot product. A tile of `R` rows by `C` columns keeps one vector accumulator per output
//! and reduces across lanes once, at the end.
//!
//! The weight's columns are the outer loop and the rows of `x` the inner one, so each weight row
//! is read from memory once and then reused from L1 for every row of `x`.

use crate::neon_compat::*;
use std::array::from_fn;

/// `k` is taken in pieces of this many, and the rows in blocks whose pieces fit in
/// `BLOCK_BYTES`: the block stays in L1 while the weight's columns sweep over it, and each piece
/// of a weight row is read from memory once for the whole block.
const KC: usize = 512;
const BLOCK_BYTES: usize = 32 * 1024;

/// Below this many multiply-adds a matmul runs on the calling thread: handing it to the pool
/// costs more than it saves.
const PAR_WORK: usize = 1 << 16;

/// `R` lhs rows against `C` rhs rows, `k` deep; writes `out[r][0..C]`, or adds to it when
/// `add`.
///
/// # Safety
/// Every `lhs` and `rhs` pointer addresses `k` floats; each `out[r]` addresses `C` floats.
#[inline(always)]
unsafe fn dot_tile<const R: usize, const C: usize>(
    lhs: [*const f32; R],
    rhs: [*const f32; C],
    k: usize,
    out: [*mut f32; R],
    add: bool,
) {
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); C]; R];
        let k4 = k / 4 * 4;
        let mut t = 0;
        while t < k4 {
            let a: [float32x4_t; R] = from_fn(|r| vld1q_f32(lhs[r].add(t)));
            for c in 0..C {
                let b = vld1q_f32(rhs[c].add(t));
                for r in 0..R {
                    acc[r][c] = vfmaq_f32(acc[r][c], a[r], b);
                }
            }
            t += 4;
        }
        let tail = |r: usize, c: usize| -> f32 {
            let mut s = 0f32;
            for t in k4..k {
                s += *lhs[r].add(t) * *rhs[c].add(t);
            }
            s
        };
        for r in 0..R {
            let mut c = 0;
            // Four columns at a time: two rounds of pairwise adds leave their four sums in one
            // vector, in column order.
            while c + 4 <= C {
                let lo = vpaddq_f32(acc[r][c], acc[r][c + 1]);
                let hi = vpaddq_f32(acc[r][c + 2], acc[r][c + 3]);
                let mut s = vpaddq_f32(lo, hi);
                if k4 < k {
                    let t: [f32; 4] = from_fn(|cc| tail(r, c + cc));
                    s = vaddq_f32(s, vld1q_f32(t.as_ptr()));
                }
                if add {
                    s = vaddq_f32(s, vld1q_f32(out[r].add(c)));
                }
                vst1q_f32(out[r].add(c), s);
                c += 4;
            }
            for (c, &v) in acc[r].iter().enumerate().skip(c) {
                let s = vaddvq_f32(v) + tail(r, c);
                *out[r].add(c) = if add { *out[r].add(c) + s } else { s };
            }
        }
    }
}

/// Rows `i0..i0 + R` against columns `j..j + w`, `w <= 8`, written or added to as `add` says.
///
/// # Safety
/// The rows and columns are in bounds for the pointers' strides, as [`gemm_dot`] asserts.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn row_tile<const R: usize>(
    out: *mut f32,
    out_rs: usize,
    lhs: *const f32,
    lhs_rs: usize,
    rhs: *const f32,
    rhs_cs: usize,
    k: usize,
    i0: usize,
    j: usize,
    w: usize,
    add: bool,
) {
    unsafe {
        let lp: [*const f32; R] = from_fn(|r| lhs.add((i0 + r) * lhs_rs));
        let op = |c: usize| -> [*mut f32; R] { from_fn(|r| out.add((i0 + r) * out_rs + j + c)) };
        let rp = |c: usize| rhs.add((j + c) * rhs_cs);
        // One or two rows give too few independent accumulators across four columns to keep
        // the multiply-add pipes busy, so they take eight at once.
        if R <= 2 && w == 8 {
            dot_tile::<R, 8>(lp, from_fn(rp), k, op(0), add);
            return;
        }
        let mut c = 0;
        while c + 4 <= w {
            dot_tile::<R, 4>(lp, from_fn(|cc| rp(c + cc)), k, op(c), add);
            c += 4;
        }
        for c in c..w {
            dot_tile::<R, 1>(lp, [rp(c)], k, op(c), add);
        }
    }
}

/// How much of `k` one piece takes, for `m` rows: all of it when every row fits in the budget,
/// as one or a few rows do, so that each weight row is one long sequential read; otherwise `KC`.
///
/// Where the pieces fall decides the order of each dot product's sum, so it depends on the
/// whole matmul and not on the part a thread gets: any split gives the same bits.
fn piece(m: usize, k: usize) -> usize {
    if m * k * 4 <= BLOCK_BYTES { k.max(1) } else { KC.min(k) }
}

/// Columns `[j_lo, j_hi)` of [`gemm_dot`] for `m` rows, `k` in pieces of `kc`, on the calling
/// thread.
///
/// # Safety
/// The bounds [`gemm_dot`] asserts, with `j_hi <= n`.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_dot_cols(
    out: *mut f32,
    out_rs: usize,
    lhs: *const f32,
    lhs_rs: usize,
    rhs: *const f32,
    rhs_cs: usize,
    m: usize,
    k: usize,
    kc: usize,
    j_lo: usize,
    j_hi: usize,
) {
    let block = (BLOCK_BYTES / (4 * kc)).max(4) / 4 * 4;
    for i_lo in (0..m).step_by(block) {
        let i_hi = (i_lo + block).min(m);
        // At least one piece, so that `k == 0` still writes its zeros.
        for p in 0..k.div_ceil(kc).max(1) {
            let (k0, add) = (p * kc, p > 0);
            let kb = kc.min(k - k0);
            // SAFETY: `k0 + kb <= k`.
            let (l, r) = unsafe { (lhs.add(k0), rhs.add(k0)) };
            for j in (j_lo..j_hi).step_by(8) {
                let w = (j_hi - j).min(8);
                for i0 in (i_lo..i_hi).step_by(4) {
                    let o = out;
                    // SAFETY: rows `i0..i0 + 4` (or to `m`) and columns `j..j + w` are in bounds.
                    unsafe {
                        match (i_hi - i0).min(4) {
                            4 => row_tile::<4>(o, out_rs, l, lhs_rs, r, rhs_cs, kb, i0, j, w, add),
                            3 => row_tile::<3>(o, out_rs, l, lhs_rs, r, rhs_cs, kb, i0, j, w, add),
                            2 => row_tile::<2>(o, out_rs, l, lhs_rs, r, rhs_cs, kb, i0, j, w, add),
                            _ => row_tile::<1>(o, out_rs, l, lhs_rs, r, rhs_cs, kb, i0, j, w, add),
                        }
                    }
                }
            }
        }
    }
}

/// `out[i, j] = sum_kk lhs[i * lhs_rs + kk] * rhs[j * rhs_cs + kk]`, `out[i, j]` at
/// `out[i * out_rs + j]`: both operands contiguous along `k`, as `x @ W^T` on a row-major
/// weight is. Large enough matmuls split over the thread pool.
#[allow(clippy::too_many_arguments)]
pub fn gemm_dot(
    out: &mut [f32],
    out_rs: usize,
    lhs: &[f32],
    lhs_rs: usize,
    rhs: &[f32],
    rhs_cs: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(out_rs >= n && out.len() >= (m - 1) * out_rs + n);
    assert!(lhs.len() >= (m - 1) * lhs_rs + k);
    assert!(rhs.len() >= (n - 1) * rhs_cs + k);
    let (o, l, r) = (out.as_mut_ptr() as usize, lhs.as_ptr() as usize, rhs.as_ptr() as usize);
    let kc = piece(m, k);
    // Rows `[i_lo, i_hi)` by columns `[j_lo, j_hi)`.
    let job = move |i_lo: usize, i_hi: usize, j_lo: usize, j_hi: usize| {
        // SAFETY: the bounds asserted above, and units write disjoint parts of `out`.
        unsafe {
            let out = (o as *mut f32).add(i_lo * out_rs);
            let (lhs, rhs) = ((l as *const f32).add(i_lo * lhs_rs), r as *const f32);
            gemm_dot_cols(out, out_rs, lhs, lhs_rs, rhs, rhs_cs, i_hi - i_lo, k, kc, j_lo, j_hi)
        }
    };
    // Split the longer side in pieces of 16: the columns of a wide weight, or the rows when the
    // weight is narrow and there are more of them.
    let work = m * n * k;
    if work < PAR_WORK {
        job(0, m, 0, n);
    } else if n >= m {
        // P1d item 1 (v4 build list): on arm32 the attention QK product — an undeclared
        // (activation-by-cache-view) matmul of 2 to 16 rows whose whole `k` fits one block —
        // runs on the m=16 tile with gemm_'s stripe geometry instead of the 4-by-4 direct
        // kernel below, whose 16 accumulators plus operands spill on A53's 16 q-registers.
        // The geometry is the locked one: one stripe per participant with
        // `per = n.div_ceil(nth)` and a static participant map (n=265 splits 67/67/67/64 at
        // pool width 4 and 89/89/87 at width 3), and the tile's backed remainder group keeps
        // every stripe width vectorized — the binding remainder-NEON path. A declared
        // parameter (a Linear weight or a conv kernel) keeps the direct-kernel band the
        // `max_rows` gate and v5 leave it in; rows outside [2,16], a multi-piece `k`, a
        // narrow `n` and pool-1 all keep the split below unchanged. The tile sums each
        // output in the dot_tile epilogue's order (4-lane chains, two rounds of pairwise
        // adds), so every column except a width-1 tail column — which the split below
        // reduces with vaddvq — is bit-identical to it; the tail column's reassociation is
        // the same ULP-order class rt2_p03b ruled an artifact, anchored at 1e-3.
        #[cfg(all(target_arch = "arm", target_feature = "neon"))]
        {
            let nth = crate::threadpool::threads_for(work);
            if nth > 1
                && m >= 2
                && m <= 16
                && n >= nth * 4
                && piece(m, k) == k
                && gemm::packed_cache::constant().is_empty()
            {
                let (o, l, r) =
                    (out.as_mut_ptr() as usize, lhs.as_ptr() as usize, rhs.as_ptr() as usize);
                crate::threadpool::dispatch(|s, n_part| {
                    let per = n.div_ceil(n_part);
                    let j0 = (s * per).min(n);
                    let j1 = (j0 + per).min(n);
                    if j0 == j1 {
                        return;
                    }
                    // SAFETY: `out`, `lhs` and `rhs` address the products asserted above;
                    // stripes own disjoint output columns (the tile writes `out[i * out_rs +
                    // j]` for the `j` of its stripe only, and the backed remainder group
                    // stores inside the stripe's own columns), `lhs` is row-offset zero for a
                    // column split, and `rhs` shifts by the stripe's first column.
                    unsafe {
                        gemm_m16_tile(
                            (o as *mut f32).add(j0),
                            out_rs,
                            l as *const f32,
                            lhs_rs,
                            (r as *const f32).add(j0 * rhs_cs),
                            rhs_cs,
                            m,
                            j1 - j0,
                            k,
                        );
                    }
                });
                return;
            }
        }
        crate::threadpool::par_units_by(work, n, 16, |j_lo, j_hi| job(0, m, j_lo, j_hi));
    } else {
        crate::threadpool::par_units_by(work, m, 16, |i_lo, i_hi| job(i_lo, i_hi, 0, n));
    }
}

/// The batch of a batched [`gemm_dot`]: `n` entries, entry `b` reading `lhs[b * self.lhs..]`
/// and `rhs[b * self.rhs..]` and writing the `m * n` floats of output from `b * m * n` on.
#[derive(Clone, Copy)]
pub struct Batch {
    pub n: usize,
    pub lhs: usize,
    pub rhs: usize,
}

/// [`gemm_dot`] over a batch, such as one product per attention head. Entries too small to be
/// split themselves go to the pool whole, so a batch of small products still uses the threads;
/// each entry is computed the same way either way, so the bits do not depend on the split.
#[allow(clippy::too_many_arguments)]
pub fn gemm_dot_batched(
    out: &mut [f32],
    out_rs: usize,
    lhs: &[f32],
    lhs_rs: usize,
    rhs: &[f32],
    rhs_cs: usize,
    m: usize,
    n: usize,
    k: usize,
    batch: Batch,
) {
    let entry = m * n * k;
    let one = |out: &mut [f32], b: usize| {
        let (lhs, rhs) = (&lhs[b * batch.lhs..], &rhs[b * batch.rhs..]);
        gemm_dot(out, out_rs, lhs, lhs_rs, rhs, rhs_cs, m, n, k)
    };
    if batch.n <= 1 || entry >= PAR_WORK || entry * batch.n < PAR_WORK {
        for b in 0..batch.n {
            one(&mut out[b * m * n..(b + 1) * m * n], b);
        }
        return;
    }
    assert!(out.len() >= batch.n * m * n);
    let o = out.as_mut_ptr() as usize;
    crate::threadpool::par_units_by(entry * batch.n, batch.n, 1, |b_lo, b_hi| {
        for b in b_lo..b_hi {
            // SAFETY: inside `out`, as asserted above, and entries write disjoint blocks.
            let out =
                unsafe { std::slice::from_raw_parts_mut((o as *mut f32).add(b * m * n), m * n) };
            one(out, b);
        }
    });
}

/// The arm32 member of the direct-kernel family: `out[i, j] = sum_kk lhs[i * lhs_rs + kk] *
/// rhs[j * rhs_cs + kk]`, written to `out[i * out_rs + j]`, over a stripe of `cols` columns.
///
/// [`dot_tile`] takes 4 rows by 4 columns at a time: 16 accumulators plus operands, which fits
/// aarch64's 32 q-registers but spills on A53's 16. This tile takes at most 2 rows by 4 columns
/// (8 accumulators + 2 a-registers + 1 b-register = 11 q-registers) and walks the rows in
/// passes of two, which is what Mimi's 16-row transformer frames need once the `max_rows` gate
/// pushes them past the direct kernel and into the gemm crate's scalar microkernel.
///
/// A width that is not a multiple of 4 takes one final NEON group backed into the last full
/// group's columns (`cols - 4`), instead of falling off a scalar dot product: the recomputed
/// columns sum in the same order, so overwriting them is bit-identical, and at most
/// `4 - cols % 4` columns of work are wasted per stripe. That path is load-bearing, not
/// hygiene: the production pool-3 stripes of the n=128 shapes are 43/43/42 wide, and the
/// scalar fallback measured at exactly those widths ran ~4x slower than the vectorized
/// stripes (rt2_p03b: 0.86-0.93 GF/s against 3.16-3.62). Widths below 4 are the caller's to
/// decline — the C=4 grouping needs at least 4 columns.
///
/// # Safety
///
/// As [`gemm_dot`]: `lhs` and `rhs` must address `k` floats at every row and column the
/// product reads, and `out` must accept every `out[i * out_rs + j]` the product writes, for
/// all `i < rows`, `j < cols`. `cols >= 4`.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_m16_tile(
    out: *mut f32,
    out_rs: usize,
    lhs: *const f32,
    lhs_rs: usize,
    rhs: *const f32,
    rhs_cs: usize,
    rows: usize,
    cols: usize,
    k: usize,
) {
    debug_assert!(cols >= 4);
    unsafe {
        let k4 = k / 4 * 4;
        let mut i0 = 0;
        while i0 < rows {
            let r = (rows - i0).min(2);
            // An odd last row duplicates the one before it rather than branching inside
            // the k loop; only `r` rows are stored.
            let l0 = lhs.add(i0 * lhs_rs);
            let l1 = if r == 2 { l0.add(lhs_rs) } else { l0 };
            let o0 = out.add(i0 * out_rs);
            let o1 = if r == 2 { o0.add(out_rs) } else { o0 };
            let mut j = 0;
            while j < cols {
                let rem = cols - j;
                // Full groups of four columns, then one backed group for the remainder:
                // it starts at `cols - 4`, so its stores stay inside the stripe.
                let c0 = if rem >= 4 { j } else { cols - 4 };
                let mut acc = [[vdupq_n_f32(0.0); 4]; 2];
                {
                    let mut t = 0;
                    while t < k4 {
                        let a0 = vld1q_f32(l0.add(t));
                        let a1 = vld1q_f32(l1.add(t));
                        for c in 0..4 {
                            let b = vld1q_f32(rhs.add((c0 + c) * rhs_cs + t));
                            acc[0][c] = vfmaq_f32(acc[0][c], a0, b);
                            acc[1][c] = vfmaq_f32(acc[1][c], a1, b);
                        }
                        t += 4;
                    }
                }
                for rr in 0..r {
                    // Two rounds of pairwise adds leave the four column sums in one
                    // vector, in column order — the dot_tile epilogue's order.
                    let lo = vpaddq_f32(acc[rr][0], acc[rr][1]);
                    let hi = vpaddq_f32(acc[rr][2], acc[rr][3]);
                    let mut s = vpaddq_f32(lo, hi);
                    if k4 < k {
                        let lp = if rr == 0 { l0 } else { l1 };
                        let tail: [f32; 4] = from_fn(|c| {
                            let mut s = 0f32;
                            for t in k4..k {
                                s += *lp.add(t) * *rhs.add((c0 + c) * rhs_cs + t);
                            }
                            s
                        });
                        s = vaddq_f32(s, vld1q_f32(tail.as_ptr()));
                    }
                    vst1q_f32((if rr == 0 { o0 } else { o1 }).add(c0), s);
                }
                j += rem.min(4);
            }
            i0 += r;
        }
    }
}

/// P1d items 4/5 (v4 build list): does the conv-transpose col gemm take the arm32 tile
/// route? `gemm_`'s own worth threshold and pool gate per batch entry, then the two stripe
/// classes the build list names: the by_rows mirror (stage 3: `m > n && m >= nth * 16`,
/// gemm_'s own by_rows predicate — the m=480 stage splits 160/160/160 at width 3 and
/// 120x4 at width 4) or column stripes (stage 2: `n >= nth * 4` — the n=640 stage splits
/// 160x4 at width 4 and 214/214/212 at width 3, whose remainders the tile's backed group
/// keeps vectorized: the binding n-tail). The measured NO-BUILD stage-1 class (m=16: the
/// production packed-constant gemm already runs at or above the tile's rate there —
/// W0.9 F-2/§2.2, v4 item 6) is declined by `m > 16`.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
pub fn convtr_tile_takes(m: usize, n: usize, k: usize) -> bool {
    let work = m * n * k;
    if work < 1 << 14 {
        return false;
    }
    let nth = crate::threadpool::threads_for(work);
    if nth <= 1 {
        return false;
    }
    (m > n && m >= nth * 16) || (n >= nth * 4 && m > 16)
}

/// One 4-by-4 block transpose: `dst[j * dst_rs + i] = src[i * src_rs + j]`. Two rounds of
/// VTRN.32 interleave the four source rows into the four destination columns with their
/// rows in the order 0,2,1,3; the zip-combine puts each column's rows back in order. The
/// production conv-transpose shapes have every dimension a multiple of four (the caller
/// declines any shape that is not), so no scalar edge handling is needed.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[inline(always)]
unsafe fn transpose_block_4x4(dst: *mut f32, src: *const f32, src_rs: usize, dst_rs: usize) {
    unsafe {
        let a0 = vld1q_f32(src);
        let a1 = vld1q_f32(src.add(src_rs));
        let a2 = vld1q_f32(src.add(2 * src_rs));
        let a3 = vld1q_f32(src.add(3 * src_rs));
        let t0 = vtrnq_f32(a0, a1);
        let t1 = vtrnq_f32(a2, a3);
        let u0 = vtrnq_f32(t0.0, t1.0);
        let u1 = vtrnq_f32(t0.1, t1.1);
        // After the two rounds, u0 holds source rows {0,2} (u0.0 = columns {0,2},
        // u0.1 = columns {1,3}) and u1 holds rows {1,3} the same way; low halves are
        // the even rows of each pair. Destination column c is one interleave of the two
        // matching half-pairs: c0 = zip(low(u0.0), low(u0.1)), c1 = zip(low(u1.0),
        // low(u1.1)), c2 = zip(high(u0.0), high(u0.1)), c3 = zip(high(u1.0), high(u1.1)).
        let c0 = {
            let z = vzip_f32(vget_low_f32(u0.0), vget_low_f32(u0.1));
            vcombine_f32(z.0, z.1)
        };
        let c1 = {
            let z = vzip_f32(vget_low_f32(u1.0), vget_low_f32(u1.1));
            vcombine_f32(z.0, z.1)
        };
        let c2 = {
            let z = vzip_f32(vget_high_f32(u0.0), vget_high_f32(u0.1));
            vcombine_f32(z.0, z.1)
        };
        let c3 = {
            let z = vzip_f32(vget_high_f32(u1.0), vget_high_f32(u1.1));
            vcombine_f32(z.0, z.1)
        };
        vst1q_f32(dst, c0);
        vst1q_f32(dst.add(dst_rs), c1);
        vst1q_f32(dst.add(2 * dst_rs), c2);
        vst1q_f32(dst.add(3 * dst_rs), c3);
    }
}

/// P1d items 4/5 (v4 build list): the arm32 conv-transpose tile route for the col2im gemm
/// `col[L_in, co*K] = src^T[L_in, ci] @ kernel[ci, co*K]`, as `conv_transpose1d` calls it
/// (`m` = L_in, `n` = co*K, `k` = ci, `src` stored [batch, ci, L_in], `kernel` [ci, n],
/// `col` dense). The tile reads both operands contiguously along the reduction, so the
/// route first transposes `src` into `src_t` [batch, L_in, ci] and `kernel` into `ker_t`
/// [n, ci] — exact copies, no arithmetic — then runs [`gemm_m16_tile`] on the stripe
/// geometries [`convtr_tile_takes`] admits, mirroring `gemm_`'s dispatch (static
/// participant map, one stripe per participant). Returns `false`, leaving the caller's
/// `Self::gemm` byte-unchanged, for any shape it declines or any dimension that is not a
/// multiple of four. The tile's summation order differs from the gemm crate's microkernel
/// at the ULP level (the same order-artifact class rt2_p03b ruled on), inside the 1e-3
/// anchor class the gate measures.
///
/// # Safety
/// `col` addresses `batch * m * n` floats, `src` `batch * k * m`, `kernel` `k * n`,
/// `src_t` `batch * m * k` and `ker_t` `n * k`; every element the transposes write is
/// initialized before the tile reads it, so `alloc_uninit` scratch is sound.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn convtr_tile_gemm(
    col: &mut [f32],
    src: &[f32],
    kernel: &[f32],
    src_t: &mut [f32],
    ker_t: &mut [f32],
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    if !convtr_tile_takes(m, n, k) || m % 4 != 0 || n % 4 != 0 || k % 4 != 0 {
        return false;
    }
    debug_assert!(col.len() >= batch * m * n);
    debug_assert!(src.len() >= batch * k * m);
    debug_assert!(kernel.len() >= k * n);
    debug_assert!(src_t.len() >= batch * m * k);
    debug_assert!(ker_t.len() >= n * k);
    // src [batch, k, m] -> src_t [batch, m, k]: block (i, j) of src (ci row i, position
    // column j) becomes block (j, i) of src_t.
    unsafe { transpose_src_blocks_4x4(src_t, src, batch, m, k) };
    // kernel [k, n] -> ker_t [n, k].
    for i in (0..k).step_by(4) {
        for j in (0..n).step_by(4) {
            // SAFETY: as above.
            unsafe {
                transpose_block_4x4(
                    ker_t.as_mut_ptr().add(j * k + i),
                    kernel.as_ptr().add(i * n + j),
                    n,
                    k,
                );
            }
        }
    }
    unsafe { convtr_tile_body(col, src_t, ker_t, batch, m, n, k) };
    true
}

/// The src half of the conv-transpose route: `src` [batch, k, m] into `src_t`
/// [batch, m, k], in 4x4 blocks. Shared by [`convtr_tile_gemm`] and
/// [`convtr_tile_gemm_pretransposed`] — the two routes must transpose `src` identically or
/// their `col` would differ.
///
/// # Safety
/// `src_t` addresses `batch * m * k` floats and `src` `batch * k * m`; `m` and `k` are
/// multiples of four (the callers check), so every block stays inside both slices.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[inline(always)]
unsafe fn transpose_src_blocks_4x4(
    src_t: &mut [f32],
    src: &[f32],
    batch: usize,
    m: usize,
    k: usize,
) {
    for b in 0..batch {
        for i in (0..k).step_by(4) {
            for j in (0..m).step_by(4) {
                // SAFETY: the blocks above address the slices asserted by the caller; the
                // step-by-4 loops stay inside the multiple-of-four dimensions.
                unsafe {
                    transpose_block_4x4(
                        src_t.as_mut_ptr().add(b * m * k + j * k + i),
                        src.as_ptr().add(b * k * m + i * m + j),
                        m,
                        k,
                    );
                }
            }
        }
    }
}

/// The gemm half of the conv-transpose route, on already-transposed operands: `src_t`
/// [batch, m, k] and `ker_t` [n, k] (row stride `k`), `col` [batch, m, n] dense. Shared by
/// [`convtr_tile_gemm`] and [`convtr_tile_gemm_pretransposed`] — the tile's summation order
/// must not depend on which route fed it.
///
/// # Safety
/// `col` addresses `batch * m * n` floats, `src_t` `batch * m * k`, `ker_t` `n * k`; every
/// element the transposes wrote is initialized before the tile reads it.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
unsafe fn convtr_tile_body(
    col: &mut [f32],
    src_t: &[f32],
    ker_t: &[f32],
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    let nth = crate::threadpool::threads_for(m * n * k);
    let by_rows = m > n && m >= nth * 16;
    let len = if by_rows { m } else { n };
    for b in 0..batch {
        let col_b = &mut col[b * m * n..(b + 1) * m * n];
        let src_b = &src_t[b * m * k..(b + 1) * m * k];
        let (cp, sp, kp) =
            (col_b.as_mut_ptr() as usize, src_b.as_ptr() as usize, ker_t.as_ptr() as usize);
        // A job that dispatches again would wait on workers already inside this job; the
        // batch loop mirrors `gemm_`, which dispatches once per batch entry too.
        crate::threadpool::dispatch(|s, n_part| {
            let per = len.div_ceil(n_part);
            let i0 = (s * per).min(len);
            let i1 = (i0 + per).min(len);
            if i0 == i1 {
                return;
            }
            // SAFETY: `col_b` is `m * n` dense (row stride `n`, column stride 1), `src_b`
            // is `m * k` (row stride `k`) and `ker_t` is `n * k` (row stride `k`); a row
            // stripe offsets the output by whole rows and the lhs by whole rows, a column
            // stripe offsets the output and the rhs by whole columns, and every offset
            // stays inside the slices above, which outlive the dispatch.
            unsafe {
                if by_rows {
                    tile_or_packed(
                        (cp as *mut f32).add(i0 * n),
                        n,
                        (sp as *const f32).add(i0 * k),
                        k,
                        kp as *const f32,
                        k,
                        i1 - i0,
                        n,
                        k,
                    );
                } else {
                    tile_or_packed(
                        (cp as *mut f32).add(i0),
                        n,
                        sp as *const f32,
                        k,
                        (kp as *const f32).add(i0 * k),
                        k,
                        m,
                        i1 - i0,
                        k,
                    );
                }
            }
        });
    }
}

/// P1e conv-tr probe follow-through (v7 §3 item 3): the tile route for the col gemm with the
/// kernel ALREADY transposed at setup time. `server/ptts` stores `weight_t`, the exact
/// `[n, k]` transpose the per-call kernel loop of [`convtr_tile_gemm`] produces — the
/// transpose is an exact copy with no arithmetic, so the gemm reads the same values in the
/// same layout and `col` is bit-identical. Only `src` is transposed per call; the kernel
/// transpose and its `alloc_uninit` scratch are gone from the frame path. Returns `false`
/// exactly where [`convtr_tile_gemm`] returns `false`, so every declined shape keeps the
/// caller's standard path byte-unchanged.
///
/// # Safety
/// `col` addresses `batch * m * n` floats, `src` `batch * k * m`, `ker_t` `n * k` and
/// `src_t` `batch * m * k`; `m`, `n` and `k` are multiples of four (checked below), so
/// every element the src transpose writes is initialized before the tile reads it.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn convtr_tile_gemm_pretransposed(
    col: &mut [f32],
    src: &[f32],
    ker_t: &[f32],
    src_t: &mut [f32],
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    if !convtr_tile_takes(m, n, k) || m % 4 != 0 || n % 4 != 0 || k % 4 != 0 {
        return false;
    }
    debug_assert!(col.len() >= batch * m * n);
    debug_assert!(src.len() >= batch * k * m);
    debug_assert!(ker_t.len() >= n * k);
    debug_assert!(src_t.len() >= batch * m * k);
    // src [batch, k, m] -> src_t [batch, m, k] — the same loop as `convtr_tile_gemm`.
    unsafe { transpose_src_blocks_4x4(src_t, src, batch, m, k) };
    unsafe { convtr_tile_body(col, src_t, ker_t, batch, m, n, k) };
    true
}

/// P1e item 3 (v4 build list: "attention fusion/P3d tenants 3.5-5.0 ms/frame"): the fused
/// per-head SDPA for the Mimi decode class — one pass per `(batch, head)` unit running
/// `scores = q @ k^T * scale + mask`, a row softmax, and `out = scores @ V^T`, with the score
/// table taken from the P3d thread-local scratch registry instead of allocated per call. This
/// recovers the ~1.4x/head view+batch overhead W0.9 attributed to the production batched call
/// (REPORT §1.5: "the production batched call carries ~1.4x/head view+batch overhead vs dense
/// per-head matmul ... which a fused or per-head-wheeled kernel recovers as a bonus") and the
/// 6.03 ms/frame in-block overhead (scores allocations, the separate scale/mask-add passes,
/// the softmax and AV dispatches).
///
/// Operand layouts (all strides in elements):
/// - `out`: `[b, t, h * d]` dense — head `hh` of position `ti` lands at
///   `out[bi * t * h * d + ti * h * d + hh * d + f]`, so the caller's transpose+reshape to
///   `[b, t, h * d]` is free.
/// - `q`: `[b, h, t, d]` contiguous.
/// - `k`: the full K-cache storage; head `hh` of batch `bi` reads rows `j < kv` at
///   `k[k_off + bi * k_bs + hh * k_hs + j * d + f]` (row stride `d`, reduction contiguous).
/// - `vt`: the full V^T cache storage (`[b, h, d, cap_w]`, the setup-time layout item 2 gives
///   the KvCache); head `hh` of batch `bi` reads AV rhs row `f` at
///   `vt[vt_off + bi * vt_bs + hh * vt_hs + f * vt_cs + kk]`, `kk < kv_pad` — the reduction
///   axis contiguous (stride 1), `vt_cs` the stride between feature rows. The window starts at
///   `vt_off` (the narrowed view's storage offset) and the reduction runs to `kv_pad`, the
///   window length rounded up to a multiple of four: the guard columns the rounded-up tail
///   reads are the KvCache's zeroed guard region (item 2), and the score table's own pad
///   columns are zeroed here, so the padded terms contribute exact zeros — value semantics
///   exact, the W0.9 §1.3 kpad design ("padding is value-correct: zero terms contribute
///   nothing").
/// - `mask`: `[b?, 1, t, kv]` additive terms (`0` keep, `-inf` drop), row `ti` of batch `bi`
///   at `mask[mask_off + bi * mask_bs + ti * kv + j]`; `mask_bs == 0` shares one row across
///   the batch.
///
/// Fidelity: the QK product runs on [`gemm_m16_tile`], the same kernel and summation order the
/// routed production path uses (per-column order is stripe-invariant), the scale and mask-add
/// apply in the composed path's own order (`dot * scale`, then `+ mask`), and the softmax is
/// [`crate::simd_math::softmax_row_inplace`], the function the production `Tensor::softmax`
/// reduces with — so the score table is bit-identical to the composed path's. The AV product
/// runs on the tile over the V^T layout instead of the gemm crate's scalar microkernel, the
/// summation-order class rt2_p03b ruled an artifact and W0.9 measured at 3.6e-6 against the
/// scalar reference (inside the 1e-3 anchor class the gate measures).
///
/// Parallelism: one pool unit per `(batch, head)` — the fused op issues a single dispatch for
/// the whole block (the composed path issues ~8 per layer), and within a unit nothing
/// dispatches again (the tile runs on the unit's thread), so the pool's job protocol is never
/// nested.
///
/// # Safety
/// `out` addresses `b * t * h * d` floats; `q` `b * h * t * d`; `k` addresses every
/// `k_off + bi * k_bs + hh * k_hs + j * d + f` for `j < kv`; `vt` every
/// `vt_off + bi * vt_bs + hh * vt_hs + f * vt_cs + kk` for `f < d`, `kk < kv.div_ceil(4) * 4`
/// (the guard columns the rounded-up reduction reads must be inside the storage — the KvCache
/// keeps them zeroed); `mask`, when given, every `mask_off + bi * mask_bs + ti * kv + j` for
/// `j < kv`. `q` must be contiguous `[b, h, t, d]`, `k` rows contiguous along `d`, and `vt`
/// contiguous along its reduction axis; `t >= 1`, `kv >= 1`, `d >= 1`.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn sdpa_mimi_decode(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    k_off: usize,
    k_bs: usize,
    k_hs: usize,
    vt: &[f32],
    vt_off: usize,
    vt_bs: usize,
    vt_hs: usize,
    vt_cs: usize,
    mask: Option<&[f32]>,
    mask_off: usize,
    mask_bs: usize,
    b: usize,
    h: usize,
    t: usize,
    d: usize,
    kv: usize,
    scale: f32,
) {
    let kv_pad = kv.div_ceil(4) * 4;
    let hd = h * d;
    debug_assert_eq!(out.len(), b * t * hd);
    debug_assert_eq!(q.len(), b * h * t * d);
    debug_assert!(t >= 1 && kv >= 1);
    // The P3d scratch tenant: the score table `[b * h, t, kv_pad]` comes from this thread's
    // registry instead of a per-call allocation (W0.9 §1.2: the composed path allocates the
    // scores tensor three times per layer per frame).
    let mut scores =
        crate::scratch::take_vec(b * h * t * kv_pad, || vec![0f32; b * h * t * kv_pad]);
    // SAFETY: the bounds asserted and documented above; units write disjoint score rows and
    // disjoint output slices, and the pointers address the operands' documented extents.
    unsafe {
        // The par_units closure must be `Sync`, and raw pointers are not, so the operands
        // ride in as byte addresses (`usize`). Every element offset is therefore scaled by
        // `SZ` — adding an element count to a byte address unscaled lands four bytes short
        // per element, which drops a late head's units onto an early head's score rows.
        const SZ: usize = std::mem::size_of::<f32>();
        let (op, qp, kp, vp, sp) = (
            out.as_mut_ptr() as usize,
            q.as_ptr() as usize,
            k.as_ptr() as usize,
            vt.as_ptr() as usize,
            scores.as_mut_ptr() as usize,
        );
        let mp = mask.map(|m| m.as_ptr() as usize).unwrap_or(0);
        // Mimi's decoder has 2 heads; split each head's query rows too, so every pool
        // thread has a unit. Rows are independent (each has its own mask row and softmax).
        let units_bh = b * h;
        let nth = crate::threadpool::size().max(1);
        let rc = if units_bh < nth { nth.div_ceil(units_bh).min(t.div_ceil(16)).max(1) } else { 1 };
        let per = t.div_ceil(rc);
        let t_all = t;
        crate::threadpool::par_units(units_bh * rc, move |uu| {
            let u = uu / rc;
            let r0 = ((uu % rc) * per).min(t);
            let r1 = (r0 + per).min(t);
            if r0 == r1 {
                return;
            }
            let t = r1 - r0;
            let bi = u / h;
            let hh = u % h;
            let scores_u = sp + (u * t_all + r0) * kv_pad * SZ;
            let q_u = qp + (u * t_all + r0) * d * SZ;
            let k_u = kp + (k_off + bi * k_bs + hh * k_hs) * SZ;
            let vt_u = vp + (vt_off + bi * vt_bs + hh * vt_hs) * SZ;
            let m_u =
                if mp != 0 { Some(mp + (mask_off + bi * mask_bs + r0 * kv) * SZ) } else { None };
            // Pass 1 — QK: `scores[i, j] = q[i] . k[j]`.
            tile_or_packed(
                scores_u as *mut f32,
                kv_pad,
                q_u as *const f32,
                d,
                k_u as *const f32,
                d,
                t,
                kv,
                d,
            );
            // Pass 2 — scale, mask, and the zeroed score-table pad, in the composed path's
            // own element order (`dot * scale`, then `+ mask`), so the score table is
            // bit-identical to the composed path's.
            let vscale = vdupq_n_f32(scale);
            for ti in 0..t {
                let row = (scores_u + ti * kv_pad * SZ) as *mut f32;
                let mrow = m_u.map(|m| (m + ti * kv * SZ) as *const f32);
                let mut j = 0;
                match mrow {
                    Some(m) => {
                        while j + 4 <= kv {
                            let s = vaddq_f32(
                                vmulq_f32(vld1q_f32(row.add(j)), vscale),
                                vld1q_f32(m.add(j)),
                            );
                            vst1q_f32(row.add(j), s);
                            j += 4;
                        }
                        while j < kv {
                            *row.add(j) = *row.add(j) * scale + *m.add(j);
                            j += 1;
                        }
                    }
                    None => {
                        while j + 4 <= kv {
                            vst1q_f32(row.add(j), vmulq_f32(vld1q_f32(row.add(j)), vscale));
                            j += 4;
                        }
                        while j < kv {
                            *row.add(j) *= scale;
                            j += 1;
                        }
                    }
                }
                // The AV reduction runs to `kv_pad`; the pad columns multiply the KvCache's
                // zeroed guard columns and must themselves be exact zeros.
                for j in kv..kv_pad {
                    *row.add(j) = 0.0;
                }
            }
            // Pass 3 — the production softmax, row by row over the live window only.
            for ti in 0..t {
                let row =
                    std::slice::from_raw_parts_mut((scores_u + ti * kv_pad * SZ) as *mut f32, kv);
                crate::simd_math::softmax_row_inplace(row);
            }
            // Pass 4 — AV over the V^T layout at `kv_pad`: the rhs reduction axis is
            // contiguous, the tile's clean-k form W0.9 measured at G 2.73-2.87 (width 4).
            tile_or_packed(
                (op + ((bi * t_all + r0) * hd + hh * d) * SZ) as *mut f32,
                hd,
                scores_u as *const f32,
                kv_pad,
                vt_u as *const f32,
                vt_cs,
                t,
                d,
                kv_pad,
            );
        });
    }
    crate::scratch::recycle_vec(scores);
}

/// Multi-head single-query SDPA for all `h` heads of one batch element in a single sequential
/// sweep over `k` and a single sequential sweep over `v`.
///
/// The KV cache is laid out `[kv, h, d]`: iterating one head at a time strides by `h * d`
/// (typically 2 KB) and sweeps the whole cache `h` times. Walking `j` outermost reads each
/// token's contiguous `h * d` block once, turning `2 * h` strided passes into two sequential
/// streams.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_batch_entry(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mask: Option<&[f32]>,
    h: usize,
    d: usize,
    kv: usize,
    scale: f32,
) {
    let hd = h * d;
    debug_assert_eq!(out.len(), hd);
    debug_assert_eq!(q.len(), hd);
    debug_assert!(kv > 0);
    debug_assert!(k.len() >= kv * hd);
    debug_assert!(v.len() >= kv * hd);
    if let Some(m) = mask {
        debug_assert!(m.len() >= kv);
    }

    // Score table `[h, kv]`: stack-allocated for the common `h * kv <= 4096` case (e.g. 8 heads
    // x 512 tokens = 16 KB, fits in L1d).
    let total_scores = h * kv;
    let mut stack_scores = [0f32; 4096];
    let mut heap_scores;
    let scores: &mut [f32] = if total_scores <= stack_scores.len() {
        &mut stack_scores[..total_scores]
    } else {
        heap_scores = vec![0f32; total_scores];
        &mut heap_scores[..]
    };

    // SAFETY: bounds checked above and asserted by `CpuDevice::sdpa_decode`.
    unsafe {
        let qp = q.as_ptr();
        let kp = k.as_ptr();
        let vp = v.as_ptr();
        let op = out.as_mut_ptr();
        let sp = scores.as_mut_ptr();
        let mp = mask.map(|m| m.as_ptr());
        let d4 = d / 4 * 4;

        // Pass 1: single sequential sweep over `k[0..kv]` across all `h` heads.
        for j in 0..kv {
            let kj_base = kp.add(j * hd);
            let mval = mp.map_or(0.0, |m| *m.add(j));
            for hh in 0..h {
                let qh = qp.add(hh * d);
                let kh = kj_base.add(hh * d);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut t = 0;
                while t + 8 <= d4 {
                    a0 = vfmaq_f32(a0, vld1q_f32(qh.add(t)), vld1q_f32(kh.add(t)));
                    a1 = vfmaq_f32(a1, vld1q_f32(qh.add(t + 4)), vld1q_f32(kh.add(t + 4)));
                    t += 8;
                }
                while t < d4 {
                    a0 = vfmaq_f32(a0, vld1q_f32(qh.add(t)), vld1q_f32(kh.add(t)));
                    t += 4;
                }
                let mut s = vaddvq_f32(vaddq_f32(a0, a1));
                for tt in d4..d {
                    s += *qh.add(tt) * *kh.add(tt);
                }
                s = s * scale + mval;
                *sp.add(hh * kv + j) = s;
            }
        }

        // Pass 2: vectorized softmax per head.
        for hh in 0..h {
            crate::simd_math::softmax_row_inplace(&mut scores[hh * kv..(hh + 1) * kv]);
        }

        // Pass 3: single sequential sweep over `v[0..kv]` accumulating into `out[0..hd]` (which
        // is `h * d * 4` = 2 KB, hot in L1d).
        out.fill(0.0);
        for j in 0..kv {
            let vj_base = vp.add(j * hd);
            for hh in 0..h {
                let p = *sp.add(hh * kv + j);
                let pv = vdupq_n_f32(p);
                let vh = vj_base.add(hh * d);
                let oh = op.add(hh * d);
                let mut t = 0;
                while t + 8 <= d4 {
                    let o0 = vfmaq_f32(vld1q_f32(oh.add(t)), vld1q_f32(vh.add(t)), pv);
                    let o1 = vfmaq_f32(vld1q_f32(oh.add(t + 4)), vld1q_f32(vh.add(t + 4)), pv);
                    vst1q_f32(oh.add(t), o0);
                    vst1q_f32(oh.add(t + 4), o1);
                    t += 8;
                }
                while t < d4 {
                    let o0 = vfmaq_f32(vld1q_f32(oh.add(t)), vld1q_f32(vh.add(t)), pv);
                    vst1q_f32(oh.add(t), o0);
                    t += 4;
                }
                for tt in d4..d {
                    *oh.add(tt) += p * *vh.add(tt);
                }
            }
        }
    }
}

/// One head of single-query scaled dot-product attention (`q @ k^T * scale + mask -> softmax -> @ v`)
/// using two-pass max-subtracted softmax with NEON 4-key dot products, vectorized `simd_math`
/// softmax, and NEON 4-row value accumulation.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_decode_head(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mask: Option<&[f32]>,
    hd: usize,
    kv: usize,
    scale: f32,
) {
    let d = q.len();
    debug_assert_eq!(out.len(), d);
    debug_assert!(kv > 0);
    debug_assert!(k.len() >= (kv - 1) * hd + d);
    debug_assert!(v.len() >= (kv - 1) * hd + d);
    if let Some(m) = mask {
        debug_assert!(m.len() >= kv);
    }

    let mut stack_scores = [0f32; 1024];
    let mut heap_scores;
    let scores: &mut [f32] = if kv <= stack_scores.len() {
        &mut stack_scores[..kv]
    } else {
        heap_scores = vec![0f32; kv];
        &mut heap_scores[..]
    };

    // SAFETY: bounds checked by `debug_assert!` above and asserted by `CpuDevice::sdpa_decode`.
    unsafe {
        let qp = q.as_ptr();
        let kp = k.as_ptr();
        let vp = v.as_ptr();
        let sp = scores.as_mut_ptr();
        let mp = mask.map(|m| m.as_ptr());
        let d4 = d / 4 * 4;
        let vscale = vdupq_n_f32(scale);

        // Pass 1: scores[j] = (q . k[j]) * scale + mask[j], four keys at a time.
        let mut j = 0;
        while j + 4 <= kv {
            let k0 = kp.add(j * hd);
            let k1 = k0.add(hd);
            let k2 = k1.add(hd);
            let k3 = k2.add(hd);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut t = 0;
            while t < d4 {
                let qv = vld1q_f32(qp.add(t));
                a0 = vfmaq_f32(a0, qv, vld1q_f32(k0.add(t)));
                a1 = vfmaq_f32(a1, qv, vld1q_f32(k1.add(t)));
                a2 = vfmaq_f32(a2, qv, vld1q_f32(k2.add(t)));
                a3 = vfmaq_f32(a3, qv, vld1q_f32(k3.add(t)));
                t += 4;
            }
            let lo = vpaddq_f32(a0, a1);
            let hi = vpaddq_f32(a2, a3);
            let mut s = vpaddq_f32(lo, hi);
            if d4 < d {
                let mut tail = [0f32; 4];
                for tt in d4..d {
                    let qx = *qp.add(tt);
                    tail[0] += qx * *k0.add(tt);
                    tail[1] += qx * *k1.add(tt);
                    tail[2] += qx * *k2.add(tt);
                    tail[3] += qx * *k3.add(tt);
                }
                s = vaddq_f32(s, vld1q_f32(tail.as_ptr()));
            }
            s = vmulq_f32(s, vscale);
            if let Some(mp) = mp {
                s = vaddq_f32(s, vld1q_f32(mp.add(j)));
            }
            vst1q_f32(sp.add(j), s);
            j += 4;
        }
        while j < kv {
            let kj = kp.add(j * hd);
            let mut a = vdupq_n_f32(0.0);
            let mut t = 0;
            while t < d4 {
                a = vfmaq_f32(a, vld1q_f32(qp.add(t)), vld1q_f32(kj.add(t)));
                t += 4;
            }
            let mut s = vaddvq_f32(a);
            for tt in d4..d {
                s += *qp.add(tt) * *kj.add(tt);
            }
            s *= scale;
            if let Some(mp) = mp {
                s += *mp.add(j);
            }
            *sp.add(j) = s;
            j += 1;
        }

        // Pass 2: vectorized softmax over `scores[..kv]`.
        crate::simd_math::softmax_row_inplace(scores);

        // Pass 3: out = scores @ v. Specialize the common d == 64 case so all 16 vector
        // accumulators live in NEON registers across the entire `kv` sweep.
        let op = out.as_mut_ptr();
        if d == 64 {
            let mut acc = [vdupq_n_f32(0.0); 16];
            let mut j = 0;
            while j + 4 <= kv {
                let pv = vld1q_f32(sp.add(j));
                let v0 = vp.add(j * hd);
                let v1 = v0.add(hd);
                let v2 = v1.add(hd);
                let v3 = v2.add(hd);
                for (i, a) in acc.iter_mut().enumerate() {
                    let off = 4 * i;
                    let mut x = vfmaq_laneq_f32::<0>(*a, vld1q_f32(v0.add(off)), pv);
                    x = vfmaq_laneq_f32::<1>(x, vld1q_f32(v1.add(off)), pv);
                    x = vfmaq_laneq_f32::<2>(x, vld1q_f32(v2.add(off)), pv);
                    *a = vfmaq_laneq_f32::<3>(x, vld1q_f32(v3.add(off)), pv);
                }
                j += 4;
            }
            while j < kv {
                let pv = vdupq_n_f32(*sp.add(j));
                let vj = vp.add(j * hd);
                for (i, a) in acc.iter_mut().enumerate() {
                    *a = vfmaq_f32(*a, vld1q_f32(vj.add(4 * i)), pv);
                }
                j += 1;
            }
            for (i, &a) in acc.iter().enumerate() {
                vst1q_f32(op.add(4 * i), a);
            }
        } else {
            out.fill(0.0);
            let mut j = 0;
            while j + 4 <= kv {
                let pv = vld1q_f32(sp.add(j));
                let v0 = vp.add(j * hd);
                let v1 = v0.add(hd);
                let v2 = v1.add(hd);
                let v3 = v2.add(hd);
                let mut t = 0;
                while t < d4 {
                    let mut a = vld1q_f32(op.add(t));
                    a = vfmaq_laneq_f32::<0>(a, vld1q_f32(v0.add(t)), pv);
                    a = vfmaq_laneq_f32::<1>(a, vld1q_f32(v1.add(t)), pv);
                    a = vfmaq_laneq_f32::<2>(a, vld1q_f32(v2.add(t)), pv);
                    a = vfmaq_laneq_f32::<3>(a, vld1q_f32(v3.add(t)), pv);
                    vst1q_f32(op.add(t), a);
                    t += 4;
                }
                if d4 < d {
                    let (p0, p1, p2, p3) =
                        (*sp.add(j), *sp.add(j + 1), *sp.add(j + 2), *sp.add(j + 3));
                    for tt in d4..d {
                        *op.add(tt) += p0 * *v0.add(tt)
                            + p1 * *v1.add(tt)
                            + p2 * *v2.add(tt)
                            + p3 * *v3.add(tt);
                    }
                }
                j += 4;
            }
            while j < kv {
                let p = *sp.add(j);
                let pv = vdupq_n_f32(p);
                let vj = vp.add(j * hd);
                let mut t = 0;
                while t < d4 {
                    let a = vfmaq_f32(vld1q_f32(op.add(t)), vld1q_f32(vj.add(t)), pv);
                    vst1q_f32(op.add(t), a);
                    t += 4;
                }
                for tt in d4..d {
                    *op.add(tt) += p * *vj.add(tt);
                }
                j += 1;
            }
        }
    }
}

/// [`gemm_packed_4x8`] from 16 rows up, where it beats [`gemm_m16_tile`]; the tile below.
///
/// # Safety
/// As [`gemm_m16_tile`].
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn tile_or_packed(
    out: *mut f32,
    out_rs: usize,
    lhs: *const f32,
    lhs_rs: usize,
    rhs: *const f32,
    rhs_cs: usize,
    rows: usize,
    cols: usize,
    k: usize,
) {
    // SAFETY: forwarded unchanged; both kernels share the contract.
    unsafe {
        if rows >= 16 {
            gemm_packed_4x8(out, out_rs, lhs, lhs_rs, rhs, rhs_cs, rows, cols, k)
        } else {
            gemm_m16_tile(out, out_rs, lhs, lhs_rs, rhs, rhs_cs, rows, cols, k)
        }
    }
}

/// Packs `n` vectors of `k` floats into panels of `w` vectors, `k`-major: vector `x`'s element
/// `t` lands at `dst[(x / w) * w * k + t * w + x % w]`. Element `t` of vector `x` is at
/// `src + x * xs + t * ts`; the loop runs along whichever stride is 1.
///
/// # Safety
/// `dst` holds `n.div_ceil(w) * w * k` floats; every source element addressed is valid.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[inline]
unsafe fn pack(dst: *mut f32, w: usize, src: *const f32, xs: usize, ts: usize, n: usize, k: usize) {
    // SAFETY: as documented above.
    unsafe {
        if ts == 1 || xs != 1 {
            for x in 0..n {
                let s = src.add(x * xs);
                let d = dst.add((x / w) * w * k + x % w);
                for t in 0..k {
                    *d.add(t * w) = *s.add(t * ts);
                }
            }
        } else {
            // Vectors contiguous across `x`: copy runs of `w` straight into each panel row.
            for p in 0..n.div_ceil(w) {
                let x0 = p * w;
                let nx = (n - x0).min(w);
                let d = dst.add(p * w * k);
                for t in 0..k {
                    std::ptr::copy_nonoverlapping(src.add(x0 + t * ts), d.add(t * w), nx);
                }
            }
        }
    }
}

/// The arm32 packed kernel for products with many rows (Mimi decodes 16 latent frames at once,
/// 256 positions after its upsample): `out[i, j] = sum_kk lhs[i * lhs_rs + kk] *
/// rhs[j * rhs_cs + kk]`, written to `out[i * out_rs + j]`.
///
/// [`gemm_m16_tile`] is a dot-product kernel: 6 loads per 8 multiply-adds, then a horizontal
/// sum per output. This one packs `lhs` into 4-row panels and `rhs` into 8-column panels, both
/// `k`-major, and accumulates outer products: per step of `k`, 3 loads feed 8 multiply-adds by
/// lane (`VMLA.F32 q, q, d[x]`), into 8 accumulators that never leave their registers.
/// `VMLA` rounds the product before the add (A32 has no fused form by lane), so the sums differ
/// from the fused kernels in the last bits.
///
/// # Safety
///
/// As [`gemm_m16_tile`]: `lhs` and `rhs` must address `k` floats at every row and column the
/// product reads, and `out` must accept every `out[i * out_rs + j]`, `i < rows`, `j < cols`.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_packed_4x8(
    out: *mut f32,
    out_rs: usize,
    lhs: *const f32,
    lhs_rs: usize,
    rhs: *const f32,
    rhs_cs: usize,
    rows: usize,
    cols: usize,
    k: usize,
) {
    // SAFETY: forwarded; the contiguous-`k` layout is the strided one with unit `k` strides.
    unsafe {
        gemm_packed_4x8_strided(out, (1, out_rs), lhs, (1, lhs_rs), rhs, (rhs_cs, 1), rows, cols, k)
    }
}

/// [`gemm_packed_4x8`] for any layout: `out[i, j]` at `out + i * out.1 + j * out.0`, `lhs[i, t]`
/// at `lhs + i * lhs.1 + t * lhs.0`, `rhs[t, j]` at `rhs + j * rhs.0 + t * rhs.1` — the
/// (column stride, row stride) pairs `gemm_` takes. Packing reads either operand along
/// whichever axis is contiguous.
///
/// # Safety
///
/// Every element those formulas address for `i < rows`, `j < cols`, `t < k` must be valid.
#[cfg(all(target_arch = "arm", target_feature = "neon"))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_packed_4x8_strided(
    out: *mut f32,
    (out_cs, out_rs): (usize, usize),
    lhs: *const f32,
    (lhs_cs, lhs_rs): (usize, usize),
    rhs: *const f32,
    (rhs_cs, rhs_rs): (usize, usize),
    rows: usize,
    cols: usize,
    k: usize,
) {
    use std::cell::RefCell;
    thread_local! {
        static PACK: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }
    let mp = rows.div_ceil(4);
    let np = cols.div_ceil(8);
    PACK.with(|b| {
        let (pa, pb) = &mut *b.borrow_mut();
        // SAFETY: every read is inside the operands the caller vouched for, and every write is
        // inside the packed buffers sized just below or inside `out`'s `rows x cols`.
        unsafe {
            // Panels are `[k][4]` (lhs) and `[k][8]` (rhs); only the ragged last panel needs
            // its padding zeroed.
            pa.clear();
            pa.reserve(mp * 4 * k);
            pa.set_len(mp * 4 * k);
            if rows % 4 != 0 {
                pa[(mp - 1) * 4 * k..].fill(0.0);
            }
            pack(pa.as_mut_ptr(), 4, lhs, lhs_rs, lhs_cs, rows, k);
            pb.clear();
            pb.reserve(np * 8 * k);
            pb.set_len(np * 8 * k);
            if cols % 8 != 0 {
                pb[(np - 1) * 8 * k..].fill(0.0);
            }
            pack(pb.as_mut_ptr(), 8, rhs, rhs_cs, rhs_rs, cols, k);
            for q in 0..np {
                let bp = pb.as_ptr().add(q * 8 * k);
                let j0 = q * 8;
                let nc = (cols - j0).min(8);
                for p in 0..mp {
                    let ap = pa.as_ptr().add(p * 4 * k);
                    let z = vdupq_n_f32(0.0);
                    let (mut c00, mut c01, mut c10, mut c11) = (z, z, z, z);
                    let (mut c20, mut c21, mut c30, mut c31) = (z, z, z, z);
                    for t in 0..k {
                        let a = vld1q_f32(ap.add(t * 4));
                        let b0 = vld1q_f32(bp.add(t * 8));
                        let b1 = vld1q_f32(bp.add(t * 8 + 4));
                        let lo = vget_low_f32(a);
                        let hi = vget_high_f32(a);
                        c00 = vmlaq_lane_f32::<0>(c00, b0, lo);
                        c01 = vmlaq_lane_f32::<0>(c01, b1, lo);
                        c10 = vmlaq_lane_f32::<1>(c10, b0, lo);
                        c11 = vmlaq_lane_f32::<1>(c11, b1, lo);
                        c20 = vmlaq_lane_f32::<0>(c20, b0, hi);
                        c21 = vmlaq_lane_f32::<0>(c21, b1, hi);
                        c30 = vmlaq_lane_f32::<1>(c30, b0, hi);
                        c31 = vmlaq_lane_f32::<1>(c31, b1, hi);
                    }
                    let acc = [[c00, c01], [c10, c11], [c20, c21], [c30, c31]];
                    let i0 = p * 4;
                    for (r, pair) in acc.iter().enumerate().take((rows - i0).min(4)) {
                        let o = out.add((i0 + r) * out_rs + j0 * out_cs);
                        if out_cs != 1 {
                            let mut tmp = [0f32; 8];
                            vst1q_f32(tmp.as_mut_ptr(), pair[0]);
                            vst1q_f32(tmp.as_mut_ptr().add(4), pair[1]);
                            for (c, v) in tmp.iter().enumerate().take(nc) {
                                *o.add(c * out_cs) = *v;
                            }
                        } else if nc == 8 {
                            vst1q_f32(o, pair[0]);
                            vst1q_f32(o.add(4), pair[1]);
                        } else {
                            let mut tmp = [0f32; 8];
                            vst1q_f32(tmp.as_mut_ptr(), pair[0]);
                            vst1q_f32(tmp.as_mut_ptr().add(4), pair[1]);
                            std::ptr::copy_nonoverlapping(tmp.as_ptr(), o, nc);
                        }
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn gemm_packed_4x8_strided_takes_any_layout() {
        // (rows, cols, k) with lhs row-major or column-major, rhs both ways, out both ways.
        for (rows, cols, k) in [(17usize, 9usize, 5usize), (32, 96, 16), (64, 7, 33)] {
            for lt in [false, true] {
                for rt in [false, true] {
                    for ot in [false, true] {
                        let lhs = data(rows * k, 31);
                        let rhs = data(cols * k, 32);
                        let l = if lt { (rows, 1) } else { (1, k) };
                        let r = if rt { (1, cols) } else { (k, 1) };
                        let o = if ot { (rows, 1) } else { (1, cols) };
                        let mut got = vec![f32::NAN; rows * cols];
                        // SAFETY: every layout above addresses exactly the buffers' elements.
                        unsafe {
                            gemm_packed_4x8_strided(
                                got.as_mut_ptr(),
                                o,
                                lhs.as_ptr(),
                                l,
                                rhs.as_ptr(),
                                r,
                                rows,
                                cols,
                                k,
                            )
                        };
                        for i in 0..rows {
                            for j in 0..cols {
                                let want: f32 = (0..k)
                                    .map(|t| lhs[i * l.1 + t * l.0] * rhs[j * r.0 + t * r.1])
                                    .sum();
                                let g = got[i * o.1 + j * o.0];
                                assert!(
                                    (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                                    "{rows}x{cols}x{k} {lt} {rt} {ot} [{i},{j}]: got {g}, want {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn gemm_packed_4x8_matches_the_scalar_reference() {
        for rows in [1usize, 3, 4, 5, 16, 17, 64, 256] {
            for cols in [1usize, 4, 7, 8, 9, 43, 96] {
                for k in [0usize, 1, 5, 64, 128, 505] {
                    let pad = 3;
                    let (out_rs, lhs_rs, rhs_cs) = (cols + pad, k + pad, k + 2 * pad);
                    let lhs = data(rows * lhs_rs, 21);
                    let rhs = data(cols * rhs_cs, 22);
                    let mut got = vec![f32::NAN; rows * out_rs];
                    // SAFETY: the buffers above are sized for every address the kernel touches.
                    unsafe {
                        gemm_packed_4x8(
                            got.as_mut_ptr(),
                            out_rs,
                            lhs.as_ptr(),
                            lhs_rs,
                            rhs.as_ptr(),
                            rhs_cs,
                            rows,
                            cols,
                            k,
                        )
                    };
                    let what = format!("packed {rows}x{cols}x{k}");
                    for i in 0..rows {
                        for j in 0..cols {
                            let want: f32 =
                                (0..k).map(|t| lhs[i * lhs_rs + t] * rhs[j * rhs_cs + t]).sum();
                            let g = got[i * out_rs + j];
                            assert!(
                                (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                                "{what}[{i},{j}]: got {g}, want {want}"
                            );
                        }
                        assert!(
                            got[i * out_rs + cols..(i + 1) * out_rs].iter().all(|v| v.is_nan()),
                            "{what}: padding"
                        );
                    }
                }
            }
        }
    }

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{what}[{i}]: got {g}, want {w}");
        }
    }

    /// `gemm_dot` with padded rows on every side, against a scalar reference; the padding of
    /// `out` must come back untouched.
    fn check(m: usize, n: usize, k: usize, pad: usize) {
        let (out_rs, lhs_rs, rhs_cs) = (n + pad, k + pad, k + 2 * pad);
        let lhs = data(m * lhs_rs, 5);
        let rhs = data(n * rhs_cs, 6);
        let mut got = vec![f32::NAN; m * out_rs];
        gemm_dot(&mut got, out_rs, &lhs, lhs_rs, &rhs, rhs_cs, m, n, k);
        let mut want = vec![f32::NAN; m * out_rs];
        for i in 0..m {
            for j in 0..n {
                want[i * out_rs + j] =
                    (0..k).map(|t| lhs[i * lhs_rs + t] * rhs[j * rhs_cs + t]).sum();
            }
        }
        let what = format!("dot {m}x{n}x{k} pad {pad}");
        for i in 0..m {
            let row = i * out_rs;
            assert_close(&got[row..row + n], &want[row..row + n], &what);
            assert!(got[row + n..row + out_rs].iter().all(|v| v.is_nan()), "{what}: padding");
        }
    }

    #[test]
    fn gemm_dot_matches_the_scalar_reference() {
        // Every row count from 1 to 9 reaches each row tile and the leftovers after full ones;
        // column counts around 4 and 8 reach the column tails; `k == 0` writes zeros and
        // `k % 4 != 0` the scalar tail of each dot product.
        for m in 1..=9 {
            for n in [1, 3, 4, 5, 8, 9, 13, 17] {
                for k in [0, 1, 3, 4, 7, 16, 33] {
                    check(m, n, k, 0);
                }
            }
        }
    }

    #[test]
    fn gemm_dot_with_strided_rows() {
        for (m, n, k) in [(1, 9, 5), (4, 8, 16), (5, 7, 6), (7, 20, 33), (16, 12, 7)] {
            for pad in [1, 3, 8] {
                check(m, n, k, pad);
            }
        }
    }

    /// The m=16 tile against the scalar reference at the production pool-3 stripe widths
    /// (43/43/42 of n=128) and the even and odd widths around them, with padded rows on
    /// every side and `k` off a multiple of 4 for the scalar tail. The backed remainder
    /// group overwrites its overlap with the same bits, so every output matching is the
    /// overwrite being right too.
    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn gemm_m16_tile_matches_the_scalar_reference() {
        for cols in [4usize, 5, 7, 8, 41, 42, 43, 44, 89, 128] {
            for k in [0usize, 1, 3, 4, 7, 64, 65] {
                for pad in [0usize, 3] {
                    let (out_rs, lhs_rs, rhs_cs) = (cols + pad, k + pad, k + 2 * pad);
                    let lhs = data(16 * lhs_rs, 11);
                    let rhs = data(cols * rhs_cs, 12);
                    let mut got = vec![f32::NAN; 16 * out_rs];
                    // SAFETY: the buffers above are sized for every address the tile touches.
                    unsafe {
                        gemm_m16_tile(
                            got.as_mut_ptr(),
                            out_rs,
                            lhs.as_ptr(),
                            lhs_rs,
                            rhs.as_ptr(),
                            rhs_cs,
                            16,
                            cols,
                            k,
                        )
                    };
                    let what = format!("m16 cols {cols} k {k} pad {pad}");
                    for i in 0..16 {
                        for j in 0..cols {
                            let want: f32 =
                                (0..k).map(|t| lhs[i * lhs_rs + t] * rhs[j * rhs_cs + t]).sum();
                            let g = got[i * out_rs + j];
                            assert!(
                                (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                                "{what}[{i},{j}]: got {g}, want {want}"
                            );
                        }
                        assert!(
                            got[i * out_rs + cols..i * out_rs + out_rs].iter().all(|v| v.is_nan()),
                            "{what}: padding written"
                        );
                    }
                }
            }
        }
    }

    /// A column split never changes an output's summation order: the three production
    /// pool-3 stripes of n=128 (43/43/42) come out the same bits as one 128-wide call.
    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn gemm_m16_tile_is_bit_identical_across_stripe_splits() {
        let (cols, k) = (128usize, 384usize);
        let (out_rs, lhs_rs, rhs_cs) = (cols, k, k);
        let lhs = data(16 * lhs_rs, 13);
        let rhs = data(cols * rhs_cs, 14);
        let mut whole = vec![0f32; 16 * cols];
        // SAFETY: the buffers are sized for every address the tile touches.
        unsafe {
            gemm_m16_tile(
                whole.as_mut_ptr(),
                out_rs,
                lhs.as_ptr(),
                lhs_rs,
                rhs.as_ptr(),
                rhs_cs,
                16,
                cols,
                k,
            )
        };
        let mut split = vec![0f32; 16 * cols];
        // SAFETY: each stripe call stays inside its own columns of the same buffers.
        unsafe {
            for &(j0, w) in &[(0usize, 43usize), (43, 43), (86, 42)] {
                gemm_m16_tile(
                    split.as_mut_ptr().add(j0),
                    out_rs,
                    lhs.as_ptr(),
                    lhs_rs,
                    rhs.as_ptr().add(j0 * rhs_cs),
                    rhs_cs,
                    16,
                    w,
                    k,
                );
            }
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&split), bits(&whole), "43/43/42 stripes vs one 128-wide call");
    }

    /// Row passes of two cover an odd row count without reading or writing past it.
    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn gemm_m16_tile_covers_odd_row_counts() {
        for rows in [1usize, 2, 3, 5] {
            let (cols, k, pad) = (9usize, 7usize, 2usize);
            let (out_rs, lhs_rs, rhs_cs) = (cols + pad, k + pad, k + 2 * pad);
            let lhs = data(rows * lhs_rs, 15);
            let rhs = data(cols * rhs_cs, 16);
            let mut got = vec![f32::NAN; rows * out_rs];
            // SAFETY: the buffers above are sized for every address the tile touches.
            unsafe {
                gemm_m16_tile(
                    got.as_mut_ptr(),
                    out_rs,
                    lhs.as_ptr(),
                    lhs_rs,
                    rhs.as_ptr(),
                    rhs_cs,
                    rows,
                    cols,
                    k,
                )
            };
            for i in 0..rows {
                for j in 0..cols {
                    let want: f32 = (0..k).map(|t| lhs[i * lhs_rs + t] * rhs[j * rhs_cs + t]).sum();
                    let g = got[i * out_rs + j];
                    assert!(
                        (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "m16 rows {rows} [{i},{j}]: got {g}, want {want}"
                    );
                }
            }
        }
    }

    /// P1d item 1: the arm32 QK route sums every output in the direct kernel's order. It is
    /// bit-identical to one whole `gemm_dot_cols` call for every column the split reduces
    /// with the pairwise-add epilogue, and inside the scalar anchor for a width-1 tail
    /// column, which the split reduces with vaddvq — the rt2_p03b order-artifact class. A
    /// declared parameter declines the route and keeps the direct-kernel band bit-identical.
    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn gemm_dot_routes_attention_shapes_bit_identically_to_the_direct_kernel() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for m in [2usize, 3, 5, 16] {
            // (n, the width-1 tail column of a whole-call split, if any)
            for &(n, tail) in &[
                (64usize, usize::MAX),
                (128, usize::MAX),
                (264, usize::MAX),
                (265, 264),
                (129, 128),
            ] {
                for k in [64usize, 128, 265] {
                    if piece(m, k) != k {
                        continue; // the route claims the single-piece class only
                    }
                    let lhs = data(m * k, 51);
                    let rhs = data(n * k, 52);
                    let mut routed = vec![f32::NAN; m * n];
                    gemm_dot(&mut routed, n, &lhs, k, &rhs, k, m, n, k);
                    let mut direct = vec![f32::NAN; m * n];
                    // SAFETY: the buffers above are sized for every address the kernel touches.
                    unsafe {
                        gemm_dot_cols(
                            direct.as_mut_ptr(),
                            n,
                            lhs.as_ptr(),
                            k,
                            rhs.as_ptr(),
                            k,
                            m,
                            k,
                            k,
                            0,
                            n,
                        );
                    }
                    let what = format!("route m{m} n{n} k{k}");
                    for i in 0..m {
                        for j in 0..n {
                            let want: f32 = (0..k).map(|t| lhs[i * k + t] * rhs[j * k + t]).sum();
                            let g = routed[i * n + j];
                            assert!(
                                (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                                "{what}[{i},{j}]: got {g}, want {want}"
                            );
                            if j != tail {
                                assert_eq!(
                                    g.to_bits(),
                                    direct[i * n + j].to_bits(),
                                    "{what}[{i},{j}]: route vs direct kernel"
                                );
                            }
                        }
                    }
                    // A declared parameter keeps the direct-kernel band: the route declines
                    // and the product is bit-identical to the whole-call reference.
                    let buf = [1f32; 8];
                    let constant = gemm::packed_cache::Constant::new(buf.as_ptr(), buf.len());
                    let mut declared = vec![0f32; m * n];
                    gemm::packed_cache::with_constant(constant, || {
                        gemm_dot(&mut declared, n, &lhs, k, &rhs, k, m, n, k);
                    });
                    assert_eq!(
                        bits(&declared),
                        bits(&direct),
                        "{what}: declared context must keep the direct-kernel bits"
                    );
                }
            }
        }
    }

    /// P1d items 4/5: the conv-transpose tile route against the scalar reference at the
    /// production stage shapes (stage 3 by_rows, stage 2 column stripes, a batch of two),
    /// with its transpose buffers exact; the measured NO-BUILD stage-1 class and every
    /// dimension that is not a multiple of four decline.
    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn convtr_tile_gemm_matches_the_scalar_reference() {
        for &(batch, m, n, k) in
            &[(1usize, 480usize, 256usize, 64usize), (1, 96, 640, 128), (2, 96, 640, 128)]
        {
            let src = data(batch * k * m, 61); // [batch, ci, L]
            let kernel = data(k * n, 62); // [ci, co*k]
            let mut src_t = vec![f32::NAN; batch * m * k];
            let mut ker_t = vec![f32::NAN; n * k];
            let mut col = vec![f32::NAN; batch * m * n];
            // SAFETY: the buffers above are sized for every address the route touches.
            let took = unsafe {
                convtr_tile_gemm(&mut col, &src, &kernel, &mut src_t, &mut ker_t, batch, m, n, k)
            };
            assert!(took, "stage shape {batch}x{m}x{n}x{k} must take the route");
            let what = format!("convtr {batch}x{m}x{n}x{k}");
            for b in 0..batch {
                for i in 0..m {
                    for c in 0..k {
                        assert_eq!(
                            src_t[b * m * k + i * k + c].to_bits(),
                            src[b * k * m + c * m + i].to_bits(),
                            "{what}: src transpose"
                        );
                    }
                }
            }
            for j in 0..n {
                for c in 0..k {
                    assert_eq!(
                        ker_t[j * k + c].to_bits(),
                        kernel[c * n + j].to_bits(),
                        "{what}: kernel transpose"
                    );
                }
            }
            for b in 0..batch {
                for i in 0..m {
                    for j in 0..n {
                        let want: f32 =
                            (0..k).map(|c| src[b * k * m + c * m + i] * kernel[c * n + j]).sum();
                        let got = col[b * m * n + i * n + j];
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "{what}[{b},{i},{j}]: got {got}, want {want}"
                        );
                    }
                }
            }
        }
        // The route's shape class: stage 3 and stage 2 take it, the NO-BUILD stage-1 class
        // (m=16) and odd dimensions decline.
        assert!(convtr_tile_takes(480, 256, 64));
        assert!(convtr_tile_takes(96, 640, 128));
        assert!(!convtr_tile_takes(16, 1536, 256));
        assert!(!convtr_tile_takes(16, 8, 64)); // below the worth threshold
        let (src, kernel) = (vec![0.5f32; 16 * 256], vec![0.5f32; 256 * 1536]);
        let mut col = vec![0f32; 16 * 1536];
        let mut src_t = vec![0f32; 16 * 256];
        let mut ker_t = vec![0f32; 1536 * 256];
        // SAFETY: the buffers are sized for the declined call's operands; nothing is read.
        let took = unsafe {
            convtr_tile_gemm(&mut col, &src, &kernel, &mut src_t, &mut ker_t, 1, 16, 1536, 256)
        };
        assert!(!took, "the NO-BUILD stage-1 class must decline");
        let (src, kernel) = (vec![0.5f32; 481 * 64], vec![0.5f32; 64 * 256]);
        let mut col = vec![0f32; 481 * 256];
        let mut src_t = vec![0f32; 481 * 64];
        let mut ker_t = vec![0f32; 256 * 64];
        // SAFETY: as above; m=481 passes `takes` but its dimension is not a multiple of four.
        let took = unsafe {
            convtr_tile_gemm(&mut col, &src, &kernel, &mut src_t, &mut ker_t, 1, 481, 256, 64)
        };
        assert!(!took, "odd dimensions must decline");
    }

    /// P1d regression (the round-1 gate catch): the production conv-transpose stages through
    /// the FULL Tensor API — the `conv_transpose1d` call site of the tile route
    /// (cpu_backend.rs) is part of the contract, and the direct `convtr_tile_gemm` test above
    /// does not exercise it. Every production stage shape must match the naive overlap-add
    /// reference inside the 1e-3 anchor class on every target this module compiles for
    /// (arm32 and aarch64 with neon; x86_64 has no `neon_gemm` module and the wheel's host
    /// smoke anchors its generic path): on arm32 the route fires for stages 2 and 3 and
    /// declines stage 1; on aarch64 the route is constant-false and the byte-unchanged
    /// baseline path is anchored. The argument order at the call site is the regression
    /// itself — a swapped (n, k) pair made stage 2 anchor-mismatch 31037/31040 and stage 3
    /// read out of bounds on-device.
    #[test]
    fn conv_transpose1d_production_stages_match_the_naive_overlap_add_reference() {
        // (ci, co, k, stride, l_in, label) — the three SEANet stages at steady state.
        let stages: [(usize, usize, usize, usize, usize, &str); 3] =
            [(256, 128, 12, 6, 16, "s1"), (128, 64, 10, 5, 96, "s2"), (64, 32, 8, 4, 480, "s3")];
        for &(ci, co, k, stride, l_in, label) in &stages {
            let w = data(ci * co * k, 17);
            let b = data(co, 19);
            let x = data(l_in * ci, 23);
            let wt = crate::Tensor::from_vec(w.clone(), (ci, co, k), &crate::CPU).unwrap();
            let bt = crate::Tensor::from_vec(b.clone(), (co,), &crate::CPU).unwrap();
            let xt = crate::Tensor::from_vec(x.clone(), (1, ci, l_in), &crate::CPU).unwrap();
            let l_out = (l_in - 1) * stride + k;
            // naive overlap-add + bias: out[l][o] = sum_{i*stride+j=l} sum_ci x[i][ci]*w[ci][o][j] + b[o]
            let mut want = vec![0f32; co * l_out];
            for i in 0..l_in {
                for j in 0..k {
                    let l = i * stride + j;
                    if l >= l_out {
                        continue;
                    }
                    for o in 0..co {
                        let mut acc = 0f32;
                        for c in 0..ci {
                            acc += x[c * l_in + i] * w[(c * co + o) * k + j];
                        }
                        want[o * l_out + l] += acc;
                    }
                }
            }
            for o in 0..co {
                for l in 0..l_out {
                    want[o * l_out + l] += b[o];
                }
            }
            let got =
                xt.conv_transpose1d(&wt, Some(&bt), stride, 0, 0, 1).unwrap().to_vec().unwrap();
            assert_eq!(got.len(), want.len(), "{label}: length");
            for (i, (g, wv)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - wv).abs() <= 1e-3 * wv.abs().max(1.0),
                    "{label}[{i}]: got {g}, want {wv} (tol 1e-3*max(1,|ref|))"
                );
            }
        }
    }

    /// The 4-by-4 block transpose against the scalar transpose, alone and composed to 8-by-8.
    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn transpose_block_4x4_matches_the_scalar_transpose() {
        let src = data(16, 71);
        let mut dst = vec![f32::NAN; 16];
        // SAFETY: the buffers are 4-by-4 blocks.
        unsafe { transpose_block_4x4(dst.as_mut_ptr(), src.as_ptr(), 4, 4) };
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(dst[j * 4 + i].to_bits(), src[i * 4 + j].to_bits(), "4x4 [{i},{j}]");
            }
        }
        let src8 = data(64, 72);
        let mut dst8 = vec![f32::NAN; 64];
        for bi in 0..2 {
            for bj in 0..2 {
                // SAFETY: the 8-by-8 block decomposes into four 4-by-4 blocks.
                unsafe {
                    transpose_block_4x4(
                        dst8.as_mut_ptr().add(bj * 4 * 8 + bi * 4),
                        src8.as_ptr().add(bi * 4 * 8 + bj * 4),
                        8,
                        8,
                    );
                }
            }
        }
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(dst8[j * 8 + i].to_bits(), src8[i * 8 + j].to_bits(), "8x8 [{i},{j}]");
            }
        }
    }

    /// The direct kernel against xn-gemm, without and with its packed weight cache, and with
    /// the `accelerate` feature against Accelerate's sgemm: one thread, then the pool's width
    /// (`RAYON_NUM_THREADS`) as the backend splits each. Interleaved, best of `BENCH_ROUNDS`;
    /// `BENCH_FROM` skips that many shapes.
    /// `cargo test --release -p xn --lib -- --ignored --nocapture neon_gemm::tests::bench`.
    #[test]
    #[ignore]
    fn bench_against_the_generic_gemm() {
        use std::time::Instant;
        let from = std::env::var("BENCH_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let shapes = [
            // A linear layer applied to a few positions.
            (16, 1536, 512),
            (16, 512, 512),
            (16, 2048, 512),
            (16, 512, 2048),
            // One head of attention scores.
            (16, 266, 64),
            // Convolutions through im2col.
            (16, 512, 3584),
            (96, 128, 768),
            (96, 256, 128),
            (480, 64, 384),
            (480, 128, 64),
            (1920, 64, 32),
            (1920, 32, 192),
            (1920, 1, 192),
            // A linear layer applied to one position.
            (1, 512, 512),
            (1, 1536, 512),
            (1, 512, 256),
            (1, 1024, 512),
            (1, 32, 512),
            (1, 512, 32),
            (1, 512, 768),
            (1, 768, 32),
            (1, 1, 768),
            (1, 2304, 768),
            (1, 3072, 768),
            (1, 768, 3072),
            (1, 768, 768),
            // A prompt's worth of positions.
            (25, 2304, 768),
            (25, 768, 3072),
            (125, 2304, 768),
            (125, 3072, 768),
            (125, 768, 3072),
            (125, 768, 768),
            (125, 125, 64),
            (25, 150, 64),
            (32, 768, 16),
            (64, 768, 768),
            (256, 768, 768),
            (512, 2304, 768),
            (1024, 768, 768),
            (2048, 512, 512),
        ];
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
            }
            // QOS_CLASS_USER_INTERACTIVE, so that the thread prefers a performance core.
            unsafe { pthread_set_qos_class_self_np(0x21, 0) };
        }
        let rounds = std::env::var("BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
        let nth = crate::threadpool::size();
        let names = ["direct", "gemm", "gemm+c", "accel", "direct-mt", "gemm-mt", "gemm+c-mt"];
        let shown: Vec<usize> = (0..names.len())
            .filter(|&v| (v != 3 || cfg!(feature = "accelerate")) && (v < 4 || nth > 1))
            .collect();
        print!("\n{:>14}", "m x n x k");
        shown.iter().for_each(|&v| print!(" {:>9}", names[v]));
        println!("   us per call, best of {rounds}, -mt on {nth} threads");
        for (m, n, k) in shapes.into_iter().skip(from) {
            let (lhs, rhs) = (data(m * k, 1), data(n * k, 2));
            let mut out = vec![0f32; m * n];
            let (l, r) = (lhs.as_ptr() as usize, rhs.as_ptr() as usize);
            // Columns `n0..n1` through xn-gemm, as the backend calls it.
            let generic_cols = move |o: usize, n0: usize, n1: usize| unsafe {
                let (o, l, r) =
                    ((o as *mut f32).add(n0), l as *const f32, (r as *const f32).add(n0 * k));
                let (ni, ki) = (n as isize, k as isize);
                let p = gemm::Parallelism::None;
                gemm::gemm(
                    m,
                    n1 - n0,
                    k,
                    o,
                    1,
                    ni,
                    false,
                    l,
                    1,
                    ki,
                    r,
                    ki,
                    1,
                    0f32,
                    1f32,
                    false,
                    false,
                    false,
                    p,
                )
            };
            // The backend's column stripes over the pool.
            let generic_mt = move |o: usize| {
                if n >= nth * 4 && m * n * k >= 1 << 14 {
                    let per = n.div_ceil(nth);
                    crate::threadpool::par_units(nth, |s| {
                        let (n0, n1) = ((s * per).min(n), ((s + 1) * per).min(n));
                        if n0 < n1 {
                            generic_cols(o, n0, n1)
                        }
                    });
                } else {
                    generic_cols(o, 0, n)
                }
            };
            let cached = |f: &dyn Fn()| {
                gemm::packed_cache::set_enabled(true);
                f();
                gemm::packed_cache::set_enabled(false);
            };
            let (lp, rp) = (l as *const f32, r as *const f32);
            let run = |v: usize, o: &mut [f32]| {
                let op = o.as_mut_ptr() as usize;
                match v {
                    0 => unsafe {
                        gemm_dot_cols(o.as_mut_ptr(), n, lp, k, rp, k, m, k, piece(m, k), 0, n)
                    },
                    1 => generic_cols(op, 0, n),
                    2 => cached(&|| generic_cols(op, 0, n)),
                    #[cfg(feature = "accelerate")]
                    3 => unsafe {
                        let (ni, mi, ki) = (n as i32, m as i32, k as i32);
                        crate::accelerate::sgemm(
                            b'T',
                            b'N',
                            ni,
                            mi,
                            ki,
                            1.,
                            rp,
                            ki,
                            lp,
                            ki,
                            0.,
                            o.as_mut_ptr(),
                            ni,
                        )
                    },
                    4 => gemm_dot(o, n, &lhs, k, &rhs, k, m, n, k),
                    5 => generic_mt(op),
                    6 => cached(&|| generic_mt(op)),
                    _ => {}
                }
            };
            // Calls per sample: about a millisecond's worth.
            let t = Instant::now();
            for _ in 0..10 {
                run(0, &mut out);
            }
            let iters = ((1e-3 / (t.elapsed().as_secs_f64() / 10.0)) as usize).clamp(5, 100_000);
            let mut best = [f64::INFINITY; 7];
            for _ in 0..rounds {
                for &v in &shown {
                    run(v, &mut out);
                    let t = Instant::now();
                    for _ in 0..iters {
                        run(v, &mut out);
                    }
                    best[v] = best[v].min(t.elapsed().as_secs_f64() / iters as f64 * 1e6);
                }
            }
            print!("{:>14}", format!("{m}x{n}x{k}"));
            shown.iter().for_each(|&v| print!(" {:9.2}", best[v]));
            println!();
        }
    }

    /// A split changes which thread computes an output, never the order of its sum: the pool's
    /// result, and one row or eight columns at a time, are the same bits as one call.
    #[test]
    fn gemm_dot_gives_the_same_bits_on_any_split() {
        for (m, n, k) in [(40, 8, 1000), (16, 520, 2048), (3, 700, 600)] {
            let (lhs, rhs) = (data(m * k, 7), data(n * k, 8));
            let (l, r, kc) = (lhs.as_ptr(), rhs.as_ptr(), piece(m, k));
            let mut whole = vec![0f32; m * n];
            unsafe { gemm_dot_cols(whole.as_mut_ptr(), n, l, k, r, k, m, k, kc, 0, n) };
            let mut pool = vec![0f32; m * n];
            gemm_dot(&mut pool, n, &lhs, k, &rhs, k, m, n, k);
            let mut parts = vec![0f32; m * n];
            for i in 0..m {
                for j in (0..n).step_by(8) {
                    let o = parts[i * n..].as_mut_ptr();
                    let j_hi = (j + 8).min(n);
                    unsafe { gemm_dot_cols(o, n, l.add(i * k), k, r, k, 1, k, kc, j, j_hi) };
                }
            }
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&pool), bits(&whole), "{m}x{n}x{k}: pool");
            assert_eq!(bits(&parts), bits(&whole), "{m}x{n}x{k}: parts");
        }
    }

    /// A batch of products each too small to split, like one attention head per entry, goes to
    /// the pool whole and gives the same bits as running the entries one by one; a shared
    /// weight (stride 0) too.
    #[test]
    fn gemm_dot_batched_matches_the_entries_one_by_one() {
        for (batch, m, n, k, rhs_bs) in
            [(8, 16, 37, 64, 37 * 64), (12, 25, 9, 64, 0), (3, 2, 5, 7, 35)]
        {
            let (lhs, rhs) = (data(batch * m * k, 21), data(batch * n * k + 3, 22));
            let mut got = vec![0f32; batch * m * n];
            let b = Batch { n: batch, lhs: m * k, rhs: rhs_bs };
            gemm_dot_batched(&mut got, n, &lhs, k, &rhs, k, m, n, k, b);
            let mut want = vec![0f32; batch * m * n];
            for e in 0..batch {
                let out = &mut want[e * m * n..(e + 1) * m * n];
                gemm_dot(out, n, &lhs[e * m * k..], k, &rhs[e * rhs_bs..], k, m, n, k);
            }
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "{batch} x {m}x{n}x{k}");
        }
    }

    #[test]
    fn gemm_dot_across_row_blocks_and_threads() {
        // Long rows make the row blocks short, so several of them run, and `k` is taken in
        // pieces, the last one with a scalar tail. The larger shapes are past the threshold
        // where the work splits over the pool, by columns, or by rows for the last one.
        for (m, n, k) in [
            (70, 9, 4100),
            (20, 13, 1027),
            (130, 40, 1500),
            (16, 300, 64),
            (1, 2049, 64),
            (700, 5, 30),
        ] {
            check(m, n, k, 3);
        }
    }

    #[test]
    fn sdpa_decode_head_matches_scalar_reference() {
        for (h, d, kv) in
            [(8, 64, 1), (8, 64, 3), (8, 64, 4), (8, 64, 19), (8, 64, 250), (4, 13, 17)]
        {
            let hd = h * d;
            let q = data(d, 31);
            let k = data(kv * hd, 32);
            let v = data(kv * hd, 33);
            let scale = 1.0 / (d as f32).sqrt();
            for masked in [false, true] {
                let mask: Option<Vec<f32>> = masked.then(|| {
                    (0..kv)
                        .map(|j| if j > 0 && j % 5 == 0 { f32::NEG_INFINITY } else { 0.0 })
                        .collect()
                });
                let mut got = vec![0f32; d];
                sdpa_decode_head(&mut got, &q, &k, &v, mask.as_deref(), hd, kv, scale);

                // Scalar reference
                let mut scores = vec![0f32; kv];
                let mut max = f32::NEG_INFINITY;
                for j in 0..kv {
                    let mut s = 0f32;
                    for t in 0..d {
                        s += q[t] * k[j * hd + t];
                    }
                    s *= scale;
                    if let Some(m) = &mask {
                        s += m[j];
                    }
                    scores[j] = s;
                    max = max.max(s);
                }
                let mut denom = 0f32;
                for s in &mut scores {
                    *s = (*s - max).exp();
                    denom += *s;
                }
                let mut want = vec![0f32; d];
                for j in 0..kv {
                    let p = scores[j] / denom;
                    for t in 0..d {
                        want[t] += p * v[j * hd + t];
                    }
                }
                assert_close(&got, &want, &format!("sdpa d={d} kv={kv} masked={masked}"));
            }
        }
    }

    #[test]
    fn sdpa_decode_batch_entry_matches_per_head() {
        for (h, d, kv) in [(8, 64, 1), (8, 64, 17), (8, 64, 180), (4, 13, 25)] {
            let hd = h * d;
            let q = data(hd, 41);
            let k = data(kv * hd, 42);
            let v = data(kv * hd, 43);
            let scale = 1.0 / (d as f32).sqrt();
            for masked in [false, true] {
                let mask: Option<Vec<f32>> = masked.then(|| {
                    (0..kv)
                        .map(|j| if j > 0 && j % 7 == 0 { f32::NEG_INFINITY } else { 0.0 })
                        .collect()
                });
                let mut got = vec![0f32; hd];
                sdpa_decode_batch_entry(&mut got, &q, &k, &v, mask.as_deref(), h, d, kv, scale);
                let mut want = vec![0f32; hd];
                for hh in 0..h {
                    sdpa_decode_head(
                        &mut want[hh * d..(hh + 1) * d],
                        &q[hh * d..(hh + 1) * d],
                        &k[hh * d..],
                        &v[hh * d..],
                        mask.as_deref(),
                        hd,
                        kv,
                        scale,
                    );
                }
                assert_close(&got, &want, &format!("sdpa_batch h={h} d={d} kv={kv} m={masked}"));
            }
        }
    }

    /// Scalar reference for the fused Mimi decode kernel: per head, `scores = q·k * scale +
    /// mask`, a row softmax over the live window, then `out = scores @ V^T` with the V^T
    /// operand indexed `vt[(bi * h + hh) * d * vt_cs + f * vt_cs + j]`. Sums over `j < kv`
    /// only — the kernel's pad columns multiply exact zeros, so the reference and the kernel
    /// differ by at most the padding's own (zero) contribution.
    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[allow(clippy::too_many_arguments)]
    fn sdpa_mimi_reference(
        out: &mut [f32],
        q: &[f32],
        k: &[f32],
        vt: &[f32],
        vt_cs: usize,
        mask: Option<&[f32]>,
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        kv: usize,
        scale: f32,
    ) {
        let hd = h * d;
        for bi in 0..b {
            for hh in 0..h {
                let u = bi * h + hh;
                for ti in 0..t {
                    let mut scores = vec![0f32; kv];
                    let mut max = f32::NEG_INFINITY;
                    for j in 0..kv {
                        let q_base = u * t * d + ti * d;
                        let k_base = u * kv * d + j * d;
                        let mut s = 0f32;
                        for f in 0..d {
                            s += q[q_base + f] * k[k_base + f];
                        }
                        s *= scale;
                        if let Some(m) = mask {
                            s += m[bi * t * kv + ti * kv + j];
                        }
                        scores[j] = s;
                        max = max.max(s);
                    }
                    let mut denom = 0f32;
                    for s in &mut scores {
                        *s = (*s - max).exp();
                        denom += *s;
                    }
                    for f in 0..d {
                        let vt_base = u * d * vt_cs + f * vt_cs;
                        let mut acc = 0f32;
                        for j in 0..kv {
                            acc += (scores[j] / denom) * vt[vt_base + j];
                        }
                        out[bi * t * hd + ti * hd + hh * d + f] = acc;
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn sdpa_mimi_decode_matches_the_scalar_reference() {
        // Production decode class: b=1, h=2, d=64 with t in the decode range and kv around
        // the steady-state window (265 -> kv_pad 268); plus batch, non-multiple-of-4 d, and
        // odd t/kv coverage of the tile's row passes and backed remainder column group.
        let shapes: [(usize, usize, usize, usize, usize); 9] = [
            (1, 2, 64, 1, 4),
            (1, 2, 64, 1, 265),
            (1, 2, 64, 8, 17),
            (1, 2, 64, 8, 265),
            (1, 2, 64, 16, 5),
            (1, 2, 64, 16, 265),
            (1, 2, 16, 3, 9),
            (2, 2, 8, 4, 17),
            (2, 2, 13, 1, 4),
        ];
        for (b, h, d, t, kv) in shapes {
            let hd = h * d;
            let kv_pad = kv.div_ceil(4) * 4;
            let vt_cs = kv_pad;
            let q = data(b * h * t * d, 51);
            let k = data(b * h * kv * d, 52);
            // The V^T buffer: window columns hold V, the pad columns past the window hold
            // finite stand-ins for the cache's guard region (the score pad zeroes them out).
            let vt = data(b * h * d * vt_cs, 53);
            let scale = 1.0 / (d as f32).sqrt();
            for masked in [false, true] {
                let mask: Option<Vec<f32>> = masked.then(|| {
                    (0..b * t * kv)
                        .map(|i| {
                            let j = i % kv;
                            if j > 0 && j % 7 == 3 {
                                f32::NEG_INFINITY
                            } else {
                                0.25 * (i % 5) as f32
                            }
                        })
                        .collect()
                });
                let mut got = vec![0f32; b * t * hd];
                // SAFETY: the buffers above are exactly the documented extents (q contiguous
                // [b, h, t, d], k rows contiguous along d with batch/head strides, vt
                // contiguous along its reduction axis with the pad columns inside the
                // storage, mask [b, t, kv] with batch stride t * kv).
                unsafe {
                    sdpa_mimi_decode(
                        &mut got,
                        &q,
                        &k,
                        0,
                        h * kv * d,
                        kv * d,
                        &vt,
                        0,
                        h * d * vt_cs,
                        d * vt_cs,
                        vt_cs,
                        mask.as_deref(),
                        0,
                        t * kv,
                        b,
                        h,
                        t,
                        d,
                        kv,
                        scale,
                    );
                }
                let mut want = vec![0f32; b * t * hd];
                sdpa_mimi_reference(
                    &mut want,
                    &q,
                    &k,
                    &vt,
                    vt_cs,
                    mask.as_deref(),
                    b,
                    h,
                    t,
                    d,
                    kv,
                    scale,
                );
                assert_close(
                    &got,
                    &want,
                    &format!("sdpa_mimi b={b} h={h} d={d} t={t} kv={kv} m={masked}"),
                );
            }
        }
    }

    #[cfg(all(target_arch = "arm", target_feature = "neon"))]
    #[test]
    fn sdpa_mimi_decode_guard_columns_do_not_change_the_result() {
        // The AV reduction runs to kv rounded up to a multiple of four and reads up to
        // K_GUARD columns past the window — the KvCache's guard region. The kernel zeroes
        // the score table's pad columns, so any *finite* guard content contributes exact
        // zeros: the output must be bit-identical between a zeroed and a garbage guard.
        let (b, h, t, d, kv): (usize, usize, usize, usize, usize) = (1, 2, 16, 64, 265);
        let kv_pad = kv.div_ceil(4) * 4;
        let guard = kv_pad - kv;
        assert_eq!(guard, 3);
        let hd = h * d;
        let vt_cs = kv_pad;
        let q = data(b * h * t * d, 61);
        let k = data(b * h * kv * d, 62);
        let mut vt_zero = data(b * h * d * vt_cs, 63);
        let mut vt_garbage = vt_zero.clone();
        for u in 0..b * h {
            for f in 0..d {
                let base = (u * d + f) * vt_cs;
                for j in kv..vt_cs {
                    vt_zero[base + j] = 0.0;
                }
                for (i, j) in (kv..vt_cs).enumerate() {
                    vt_garbage[base + j] = [1e30f32, -1e30f32, 1234.5f32][i];
                }
            }
        }
        let scale = 1.0 / (d as f32).sqrt();
        let mut got_zero = vec![0f32; b * t * hd];
        let mut got_garbage = vec![0f32; b * t * hd];
        // SAFETY: both buffers span the documented extents including the guard columns;
        // every guard value is finite (0 * finite = exact zero contribution).
        unsafe {
            sdpa_mimi_decode(
                &mut got_zero,
                &q,
                &k,
                0,
                h * kv * d,
                kv * d,
                &vt_zero,
                0,
                h * d * vt_cs,
                d * vt_cs,
                vt_cs,
                None,
                0,
                0,
                b,
                h,
                t,
                d,
                kv,
                scale,
            );
            sdpa_mimi_decode(
                &mut got_garbage,
                &q,
                &k,
                0,
                h * kv * d,
                kv * d,
                &vt_garbage,
                0,
                h * d * vt_cs,
                d * vt_cs,
                vt_cs,
                None,
                0,
                0,
                b,
                h,
                t,
                d,
                kv,
                scale,
            );
        }
        assert_eq!(got_zero, got_garbage, "guard content changed the fused output");
        // And the zero-guard run still matches the scalar reference.
        let mut want = vec![0f32; b * t * hd];
        sdpa_mimi_reference(&mut want, &q, &k, &vt_zero, vt_cs, None, b, h, t, d, kv, scale);
        assert_close(&got_zero, &want, "sdpa_mimi guard-zero vs reference");
    }
}
