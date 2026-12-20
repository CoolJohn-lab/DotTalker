use super::k_quants::{
    BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, BlockQ8K, QK_K, QK8_0,
};
use crate::Result;
use byteorder::{ByteOrder, LittleEndian};

#[allow(unused_imports)]
#[allow(unused_imports)]
use crate::neon_compat::*;

/// Whether the kernels here take their int8 dot products with `sdot`. A build that was given
/// the dot product extension always does. Any other asks the CPU when the program runs, so a
/// build for the baseline architecture still uses the instruction where there is one; there,
/// `XN_DOTPROD=0` keeps the kernels for the CPUs without it, which is how they are tested on a
/// CPU that has it.
#[inline]
pub fn dotprod() -> bool {
    #[cfg(target_feature = "dotprod")]
    return true;
    #[cfg(all(target_arch = "aarch64", not(target_feature = "dotprod")))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("XN_DOTPROD").as_deref() != Ok("0")
                && std::arch::is_aarch64_feature_detected!("dotprod")
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// An f16 as an f32, with the `fcvt` every aarch64 CPU has. `half` compiles to that only in a
/// build that was given `fp16`: in any other it looks the feature up and makes a call, for
/// every scale of every block.
#[inline(always)]
pub(super) fn f16_to_f32(x: half::f16) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(target_feature = "fp16")))]
    {
        let out: f32;
        // SAFETY: converting between half and single precision is part of the base
        // architecture; only arithmetic on halves needs `fp16`.
        unsafe {
            core::arch::asm!(
                "fcvt {o:s}, {i:h}",
                o = lateout(vreg) out,
                i = in(vreg) x.to_bits(),
                options(pure, nomem, nostack),
            )
        };
        out
    }
    #[cfg(not(all(target_arch = "aarch64", not(target_feature = "fp16"))))]
    x.to_f32()
}

/// P3e: one 4-lane group of [`quantize_row_q8_0_neon`]: `round_half_away(x * id)` as the
/// lane's output byte, bit-exact against the scalar `f32::round(x * id) as i8` contract the
/// generic [`BlockQ8_0::from_float`] body implements (hardware `vrinta`, ties away from
/// zero, NaN → 0, saturating clamp to `[-128, 127]`).
///
/// 32-bit Arm exposes no rounding-conversion intrinsic (`vrinta`/`vcvta` are not in
/// `core::arch::arm`), and its one vector float→int intrinsic scalarizes (LLVM lowers
/// `fptosi.sat.v4i32.v4f32` to per-lane `vcvt` + GPR shuffles — measured in the shipped
/// build's disassembly). So the whole element pass stays in the f32 domain, on the classic
/// exact-integer magic constant: with `M = 1.5 * 2^23`, `|v| < 2^22` gives
/// `RN_even(v + M) - M = RN_even(v)` as an f32, because `v + M` lands in `[2^23, 2^24)`
/// where the ulp is 1 and `M` is even, so tie-to-even picks the same integer. Write
/// `v = x * id` (bounded: `|v| <= 127.0001` for every finite input, since `id = 1/d` and
/// `d = amax/127` each carry one rounding), `r = RN_even(v)`, `ds = v - r` (exact here:
/// `|ds| <= 0.50006` and `v` is a multiple of its own ulp):
///
/// * no tie (`ds != ±0.5`): nearest-even and nearest-away agree, `q = r`;
/// * tie (`v = k + 0.5`): the even neighbour `r` is always even, and ties-away is `r + 1`
///   exactly when (`ds = +0.5` and `v > 0`) or (`ds = -0.5` and `v < 0`) — the four sign
///   cases exhaust (the other two are `r` itself);
/// * `v` NaN: the `vceqq(v, v)` keep-mask zeroes `q` before the clamp, the same `0` the
///   scalar body's `movwvs` fixup and Rust's NaN-saturating `as i8` give;
/// * `v = ±inf`: unreachable on the fast path — `d >= 2^-125` bounds `id <= 2^125` and
///   `|x| <= amax` bounds `|v| <= 127(1+2^-23)^3`; the blocks whose `id` could overflow
///   (`d < 2^-125`) take the scalar slow arm. The `[-128, 127]` clamp stays as
///   defense in depth: were it ever reached it would land on `127`/`-128`, exactly the
///   scalar body's saturating clamp.
///
/// The byte itself is extracted without any conversion: `q` is an integer in
/// `[-128, 127]`, `q + M` lies in `[2^23, 2^24)` with ulp 1, so its f32 bits are
/// `0x4B400000 + q` and the low byte is exactly `q`'s two's-complement byte.
#[cfg(target_arch = "arm")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn quantize_group(
    x: float32x4_t,
    idv: float32x4_t,
    zerov: float32x4_t,
    halfv: float32x4_t,
    neghalfv: float32x4_t,
    magicv: float32x4_t,
    pos127v: float32x4_t,
    neg128v: float32x4_t,
    plusone: uint32x4_t,
    minusone: uint32x4_t,
    bytemask: int32x4_t,
) -> int32x4_t {
    unsafe {
        let v = vmulq_f32(x, idv);
        let r = vsubq_f32(vaddq_f32(v, magicv), magicv);
        let ds = vsubq_f32(v, r);
        let tp = vandq_u32(vceqq_f32(ds, halfv), vcgtq_f32(v, zerov));
        let tn = vandq_u32(vceqq_f32(ds, neghalfv), vcgtq_f32(zerov, v));
        let cf = vorrq_u32(vandq_u32(tp, plusone), vandq_u32(tn, minusone));
        let qf = vaddq_f32(r, vreinterpretq_f32_u32(cf));
        // NaN v -> +0.0 (the keep-mask zeroes the bits; the clamp below does
        // NOT sanitize NaN — the measured VMAX/VMIN propagate a lone NaN
        // operand (micro-probe S15a-e), so a NaN reaching them would exit as
        // NaN and extract a garbage byte).
        let keep = vreinterpretq_s32_u32(vceqq_f32(v, v));
        let qf = vreinterpretq_f32_s32(vandq_s32(vreinterpretq_s32_f32(qf), keep));
        let qc = vminq_f32(vmaxq_f32(qf, neg128v), pos127v);
        // qc is an integer in [-128, 127]; the low byte of bits(qc + M) is
        // qc's two's-complement byte.
        vandq_s32(vreinterpretq_s32_f32(vaddq_f32(qc, magicv)), bytemask)
    }
}

/// P3e: the `|x|` bit patterns of one group, with every NaN lane replaced by
/// the `+0.0` pattern. The generic amax fold ignores NaN elements
/// (`f32::max` returns the non-NaN operand), every `|x|` is `>= +0.0`, and
/// the fold is seeded at `0.0` — so replacing NaN lanes with `+0.0` cannot
/// move the fold's result.
///
/// The bits are what [`quantize_row_q8_0_neon`]'s amax tree consumes: with the
/// sign cleared, an f32's bit pattern read as a signed integer orders exactly
/// like its value — subnormals, zeros and `+inf` included — so an integer
/// `vmaxq_s32` tree on these patterns reproduces the scalar fold bit-for-bit
/// **and is immune to the two floating-point quirks production silicon
/// measures** (Cortex-A53 in AArch32, `research/impl-p3e` micro-probe
/// receipts): a lone NaN operand propagates through the vector `VMAX.f32`
/// (probe S15a-e; the scan-eqv nan class failed 260/260 and rand_bits
/// 929/8192 = exactly the blocks holding >= 1 NaN, LCG-replicated host-side),
/// and the vector unit treats subnormal float operands and results as zero
/// (probe S4/S4c/S5/S8/S16/S17 — while scalar VDIV/VMUL preserve them, S6a/
/// S6c, and `VABS` itself preserves, S3). Integer ops never consult the FPCR
/// flush modes, and `VABS`/`VCEQ` here are measured safe: `VABS` preserves
/// subnormals (S3), and `VCEQ(x, x)` is true for subnormals (both sides read
/// as zero, hence equal — S17's flush makes them equal, not unequal) and
/// false for NaN (S15 pipeline, `keep` = 0).
#[cfg(target_arch = "arm")]
#[inline(always)]
unsafe fn abs_clean_bits(v: float32x4_t) -> int32x4_t {
    // SAFETY: pure lane-wise register math, no memory access.
    let keep = vreinterpretq_s32_u32(vceqq_f32(v, v));
    let a = vabsq_f32(vreinterpretq_f32_s32(vandq_s32(vreinterpretq_s32_f32(v), keep)));
    vreinterpretq_s32_f32(a)
}

/// P3e: the lhs-quantization scan on 32-bit Arm — one f32 row into `nb` [`BlockQ8_0`]s,
/// the `quantize_lhs` half of every q8_0 matmul. Bit-exact with the generic
/// [`BlockQ8_0::from_float`] body it replaces there:
///
/// * `amax` is the same NaN-ignoring max of `|x|` seeded at `0.0` that the scalar fold
///   computes, taken as an **integer** max over the [`abs_clean_bits`] patterns: with
///   the sign cleared the patterns order exactly like the values (subnormals included),
///   integer ops never consult the FPCR flush modes, and NaN lanes are pre-zeroed, so
///   the tree is immune to both floating-point quirks production silicon measures (see
///   [`abs_clean_bits`]). Max is exact, so the tree order cannot move a value;
/// * the per-block scale math stays scalar and byte-identical: `d = amax / 127.0`,
///   `id = if d != 0.0 { 1.0 / d } else { 0.0 }`, stored `d` = the same
///   `f16::from_f32(d).to_f32()` round trip (P3 3b's contract);
/// * the element pass has two arms, split on `d >= 2^-125`:
///   * **fast** (`d >= 2^-125`, every block production ever produces): [`quantize_group`]'s
///     exact ties-away rounding, four lanes at a time, instead of ~20 scalar VFP
///     instructions per element (the shipped binary's measured mix: scalar
///     `vldr`/`vabs`/`vmaxnm` chains with a `vmrs` stall per element for amax, then
///     `vldmia`/`vmul`/`vrinta`/`vcvt`/`strb` per element). The vector unit's
///     subnormal-as-zero reads are harmless here: `id <= 2^125`, so any subnormal `x`
///     gives `|x * id| < 2^-126 * 2^125 = 0.5`, which rounds to zero on both arms —
///     flushed or not, `q = 0`;
///   * **slow** (`d < 2^-125`, i.e. `amax < 127 * 2^-125 ≈ 2.95e-36`: denormal-scale
///     blocks only, where `id` overflows to `inf` and the flush would lose the `±inf`
///     products the scalar body keeps): the generic body's exact scalar element op
///     `f32::round(x * id) as i8`, bit-identical by construction.
///
/// The value contract is pinned three ways: the literal-expectation tests in
/// `k_quants.rs` (every target), the scan-equivalence wheel on the production hardware
/// (`research/impl-p3e`, NEON vs an independent transcription vs the base binary's
/// hashes), and the q8hash golden wheel (end-to-end matmul hashes).
///
/// # Safety
/// `xs` must address `nb * 32` f32s and `ys` must address `nb` [`BlockQ8_0`]s.
#[cfg(target_arch = "arm")]
pub(crate) unsafe fn quantize_row_q8_0_neon(xs: *const f32, ys: *mut BlockQ8_0, nb: usize) {
    // SAFETY: this module compiles only under `target_feature = "neon"`, and the
    // caller checked the lengths (see the safety comment on the fn).
    let zerov = vdupq_n_f32(0.0);
    let halfv = vdupq_n_f32(0.5);
    let neghalfv = vdupq_n_f32(-0.5);
    // 1.5 * 2^23: the exact-integer magic constant (see quantize_group).
    let magicv = vdupq_n_f32(12582912.0);
    let pos127v = vdupq_n_f32(127.0);
    let neg128v = vdupq_n_f32(-128.0);
    let plusone = vdupq_n_u32(1.0f32.to_bits());
    let minusone = vdupq_n_u32((-1.0f32).to_bits());
    let bytemask = vdupq_n_s32(0xFF);
    // 2^-125: the element pass's fast/slow split. For `d >= 2^-125` the
    // scalar `id = 1/d` is at most `2^125`, so a subnormal `x` (`|x| <
    // 2^-126`) gives `|x * id| < 0.5` and `q = 0` whether the vector unit
    // reads the subnormal as zero (measured: microprobe S8/S16/S17) or not;
    // for `d < 2^-125` the `id` can overflow to `inf`, where the flush would
    // turn the scalar body's `±inf` products into NaN (probe S13 vs S14).
    const D_FAST_MIN: f32 = f32::from_bits(0x0100_0000);
    for i in 0..nb {
        let x = xs.add(i * 32);
        // ---- pass 1: amax, the scalar fold's NaN-ignoring max from 0.0,
        // taken as an integer max over cleaned |x| bit patterns (see the
        // abs_clean_bits doc for the measured silicon reasons) ----
        let m = vmaxq_s32(
            vmaxq_s32(
                vmaxq_s32(abs_clean_bits(vld1q_f32(x)), abs_clean_bits(vld1q_f32(x.add(4)))),
                vmaxq_s32(
                    abs_clean_bits(vld1q_f32(x.add(8))),
                    abs_clean_bits(vld1q_f32(x.add(12))),
                ),
            ),
            vmaxq_s32(
                vmaxq_s32(
                    abs_clean_bits(vld1q_f32(x.add(16))),
                    abs_clean_bits(vld1q_f32(x.add(20))),
                ),
                vmaxq_s32(
                    abs_clean_bits(vld1q_f32(x.add(24))),
                    abs_clean_bits(vld1q_f32(x.add(28))),
                ),
            ),
        );
        let p = vpmax_s32(vget_low_s32(m), vget_high_s32(m));
        // Every cleaned pattern is >= 0 (sign cleared, NaN lanes zeroed), so
        // the signed tree max is the true max and lane 0 of the folded pair
        // is the block amax; an all-NaN block reads +0.0, like the scalar
        // fold seeded at zero.
        let amax = f32::from_bits(vget_lane_s32::<0>(vpmax_s32(p, p)) as u32);
        // ---- scalar per-block scale: the generic body's ops, unchanged ----
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let y = ys.add(i);
        (*y).d = half::f16::from_f32(d).to_f32();
        // SAFETY: the 32-byte `qs` field of one block; every store below
        // writes inside it.
        let qptr = (*y).qs.as_mut_ptr();
        if d >= D_FAST_MIN {
            // ---- pass 2 (fast): quantize, 8 bytes out per group pair ----
            let idv = vdupq_n_f32(id);
            for half in 0..4 {
                let l0 = quantize_group(
                    vld1q_f32(x.add(half * 8)),
                    idv,
                    zerov,
                    halfv,
                    neghalfv,
                    magicv,
                    pos127v,
                    neg128v,
                    plusone,
                    minusone,
                    bytemask,
                );
                let l1 = quantize_group(
                    vld1q_f32(x.add(half * 8 + 4)),
                    idv,
                    zerov,
                    halfv,
                    neghalfv,
                    magicv,
                    pos127v,
                    neg128v,
                    plusone,
                    minusone,
                    bytemask,
                );
                // The lanes are output bytes in [0, 255], so both narrowings
                // are exact and the lane order is preserved.
                let bytes =
                    vqmovn_u16(vreinterpretq_u16_s16(vcombine_s16(vqmovn_s32(l0), vqmovn_s32(l1))));
                vst1_s8(qptr.add(half * 8), vreinterpret_s8_u8(bytes));
            }
        } else {
            // ---- pass 2 (slow): d < 2^-125 — the generic body's exact
            // scalar element op, bit-identical by construction (same source
            // expression, same scalar lowering as the body this replaces). ----
            for j in 0..32 {
                *qptr.add(j) = f32::round(*x.add(j) * id) as i8;
            }
        }
    }
}

/// `acc + dot(a, b)` as one `sdot`: lane `i` of the result adds the products of bytes
/// `4i..4i + 4`. Rust's `vdotq_s32` intrinsic is nightly-only, so the instruction is written
/// out. It carries the feature itself, and so does every kernel entry point that reaches it:
/// the kernels in between are `#[inline(always)]`, which puts the instruction in a function
/// that may use it whatever features the build was given.
///
/// # Safety
/// The CPU must have the dot product extension: see [`dotprod`].
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    unsafe {
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        )
    };
    acc
}

/// 32-bit Arm has no kernel with `sdot`, and [`dotprod`] is false there.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub(super) unsafe fn sdot(_acc: int32x4_t, _a: int8x16_t, _b: int8x16_t) -> int32x4_t {
    unreachable!("sdot on a target without it")
}

/// `acc + dot(a, b)` without the dot product extension, from widening multiplies, with the
/// lanes [`sdot`] gives, at several times the work.
#[inline(always)]
pub(super) unsafe fn widening_dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        let p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
        vaddq_s32(acc, vpaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)))
    }
}

/// The int8x16 dot product, four products to a lane. Every kernel below is written once and
/// built twice, with `SDOT` saying which of the two this is.
///
/// # Safety
/// With `SDOT`, the CPU must have the dot product extension.
#[inline(always)]
unsafe fn vdotq_s32<const SDOT: bool>(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe { vdotq_acc_s32::<SDOT>(vdupq_n_s32(0), a, b) }
}

/// `acc + dot(a, b)`, as the three-argument `vdotq_s32` of the C reference.
///
/// # Safety
/// With `SDOT`, the CPU must have the dot product extension.
#[inline(always)]
unsafe fn vdotq_acc_s32<const SDOT: bool>(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe { if SDOT { sdot(acc, a, b) } else { widening_dot(acc, a, b) } }
}

/// [`widening_dot`] for `q8_0` operands only, one instruction shorter per call: the
/// sixteen 16-bit products are pairwise-added in i16 *before* widening, which saves one
/// `vpadd` per call (P3 3c). The lane mapping and every value are unchanged -- both
/// forms put products `0..4`, `4..8`, `8..12`, `12..16` in lanes 0, 1, 2, 3 -- so
/// outputs stay bit-identical, not merely close.
///
/// The i16 pair sums are safe because a `q8_0` gemm always pairs a weight block with
/// an activation block, and activations come from [`BlockQ8_0::from_float`], whose
/// quants stay within `±127` (never `-128`). The worst pair is then
/// `2 · 128 · 127 = 32512 < 32767`, even when a third-party quantizer put `-128` in
/// the weights. This is *not* safe for the k-quants: `BlockQ8K::from_float` can emit
/// `-128` on both sides (`iscale = -128 / max` rounds to it), whose pair sum reaches
/// `32768` and wraps. Hence a separate helper instead of a flag on the shared one.
///
/// # Safety
/// With `SDOT`, the CPU must have the dot product extension.
#[inline(always)]
unsafe fn widening_dot_q8_0(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        let p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
        vaddq_s32(acc, vpaddlq_s16(vpaddq_s16(p0, p1)))
    }
}

/// [`vdotq_s32`] for `q8_0` operands: see [`widening_dot_q8_0`] for why the widening
/// build is scoped to this dtype.
///
/// # Safety
/// With `SDOT`, the CPU must have the dot product extension.
#[inline(always)]
unsafe fn vdotq_s32_q8_0<const SDOT: bool>(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe { vdotq_acc_s32_q8_0::<SDOT>(vdupq_n_s32(0), a, b) }
}

/// [`vdotq_acc_s32`] for `q8_0` operands: see [`widening_dot_q8_0`].
///
/// # Safety
/// With `SDOT`, the CPU must have the dot product extension.
#[inline(always)]
unsafe fn vdotq_acc_s32_q8_0<const SDOT: bool>(
    acc: int32x4_t,
    a: int8x16_t,
    b: int8x16_t,
) -> int32x4_t {
    unsafe { if SDOT { sdot(acc, a, b) } else { widening_dot_q8_0(acc, a, b) } }
}

/// A dot product kernel under its plain name: `$with` built with `sdot` when the CPU has it,
/// and with widening multiplies when it does not.
///
/// A build that may use `sdot` everywhere inlines the kernel into its caller's loop. Any other
/// build reaches the `sdot` kernel through a call, since only a function that carries the
/// feature may hold the instruction.
///
/// The kernels are `unsafe` for one reason: with `SDOT`, the CPU must have the dot product
/// extension.
macro_rules! choose_dot {
    ($name:ident = $with:ident($x:ty, $y:ty)) => {
        #[inline(always)]
        pub(crate) fn $name(n: usize, xs: &[$x], ys: &[$y]) -> Result<f32> {
            // SAFETY: the build was given the dot product extension.
            #[cfg(target_feature = "dotprod")]
            return unsafe { $with::<true>(n, xs, ys) };
            #[cfg(not(target_feature = "dotprod"))]
            {
                #[cfg(target_arch = "aarch64")]
                {
                    #[target_feature(enable = "dotprod")]
                    unsafe fn with_sdot(n: usize, xs: &[$x], ys: &[$y]) -> Result<f32> {
                        unsafe { $with::<true>(n, xs, ys) }
                    }
                    if dotprod() {
                        // SAFETY: the CPU has the dot product extension.
                        return unsafe { with_sdot(n, xs, ys) };
                    }
                }
                // SAFETY: without `SDOT` the kernel needs nothing of the CPU.
                unsafe { $with::<false>(n, xs, ys) }
            }
        }
    };
}

choose_dot!(vec_dot_q4_0_q8_0 = vec_dot_q4_0_q8_0_with(BlockQ4_0, BlockQ8_0));
choose_dot!(vec_dot_q8_0_q8_0 = vec_dot_q8_0_q8_0_with(BlockQ8_0, BlockQ8_0));
choose_dot!(vec_dot_q8k_q8k = vec_dot_q8k_q8k_with(BlockQ8K, BlockQ8K));
choose_dot!(vec_dot_q6k_q8k = vec_dot_q6k_q8k_with(BlockQ6K, BlockQ8K));
choose_dot!(vec_dot_q5k_q8k = vec_dot_q5k_q8k_with(BlockQ5K, BlockQ8K));
choose_dot!(vec_dot_q4k_q8k = vec_dot_q4k_q8k_with(BlockQ4K, BlockQ8K));
choose_dot!(vec_dot_q3k_q8k = vec_dot_q3k_q8k_with(BlockQ3K, BlockQ8K));
choose_dot!(vec_dot_q2k_q8k = vec_dot_q2k_q8k_with(BlockQ2K, BlockQ8K));

#[inline(always)]
unsafe fn vec_dot_q4_0_q8_0_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ4_0],
    ys: &[BlockQ8_0],
) -> Result<f32> {
    let qk = QK8_0;
    let nb = n / qk;
    if !n.is_multiple_of(QK8_0) {
        crate::bail!("vec_dot_q4_0_q8_0: {n} is not divisible by {qk}")
    }

    unsafe {
        let mut sumv0 = vdupq_n_f32(0.0f32);
        for i in 0..nb {
            let x0 = &xs[i];
            let y0 = &ys[i];

            let m4b = vdupq_n_u8(0x0F);
            let s8b = vdupq_n_s8(0x8);

            let v0_0 = vld1q_u8(x0.qs.as_ptr());

            // 4-bit -> 8-bit
            let v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
            let v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));

            // sub 8
            let v0_0ls = vsubq_s8(v0_0l, s8b);
            let v0_0hs = vsubq_s8(v0_0h, s8b);

            // load y
            let v1_0l = vld1q_s8(y0.qs.as_ptr());
            let v1_0h = vld1q_s8(y0.qs.as_ptr().add(16));

            let pl0 = vdotq_s32::<SDOT>(v0_0ls, v1_0l);
            let ph0 = vdotq_s32::<SDOT>(v0_0hs, v1_0h);
            sumv0 = vfmaq_n_f32(
                sumv0,
                vcvtq_f32_s32(vaddq_s32(pl0, ph0)),
                // P3 3b: the q8_0 scale is preconverted f32; the q4_0 scale
                // is still f16 and converts as before.
                f16_to_f32(x0.d) * y0.d,
            );
        }
        Ok(vaddvq_f32(sumv0))
    }
}

#[inline(always)]
unsafe fn vec_dot_q8_0_q8_0_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ8_0],
    ys: &[BlockQ8_0],
) -> Result<f32> {
    let qk = QK8_0;
    if !n.is_multiple_of(QK8_0) {
        crate::bail!("vec_dot_q8_0_q8_0: {n} is not divisible by {qk}")
    }
    let nb = n / QK8_0;
    unsafe {
        let mut sumv0 = vdupq_n_f32(0.0f32);
        for i in 0..nb {
            let x0 = &xs[i];
            let y0 = &ys[i];

            let x0_0 = vld1q_s8(x0.qs.as_ptr());
            let x0_1 = vld1q_s8(x0.qs.as_ptr().add(16));

            // load y
            let y0_0 = vld1q_s8(y0.qs.as_ptr());
            let y0_1 = vld1q_s8(y0.qs.as_ptr().add(16));

            // P3 3c: the `q8_0`-scoped dot, one instruction shorter per call in
            // the widening build, bit-identical lanes and values (see `widening_dot_q8_0`).
            let p0 = vdotq_s32_q8_0::<SDOT>(x0_0, y0_0);
            let p1 = vdotq_s32_q8_0::<SDOT>(x0_1, y0_1);

            sumv0 = vfmaq_n_f32(
                sumv0,
                vcvtq_f32_s32(vaddq_s32(p0, p1)),
                // P3 3b: both scales are preconverted f32.
                x0.d * y0.d,
            );
        }
        Ok(vaddvq_f32(sumv0))
    }
}

// Quantized matrix multiplication, mirroring `tinyBLAS_Q0_ARM` from
// llama.cpp/ggml/src/ggml-cpu/llamafile/sgemm.cpp. Both lhs and rhs are
// `BlockQ8_0`; the rhs result is float. `lda`/`ldb` are leading dimensions
// expressed in `BlockQ8_0` units (one block covers QK8_0 = 32 elements),
// `ldc` is in f32 units. Output layout matches the C++ version: the
// element at row `i`, column `j` is stored at `c[ldc * j + i]`.
//
// `ith`/`nth` partition the work across `nth` threads (single-threaded:
// `ith = 0, nth = 1`). The inner kernel chains through the `q8_0`-scoped
// `vdotq_acc_s32` (3-arg sdot) on dotprod-capable cores and falls back to
// the pairwise-folded widening dot otherwise — see the helpers at the top
// of this file.
//
// Tile sizes go up to 4×4, one step beyond cpp's 3×3 cap; this still fits
// inside the 32 NEON Q-registers without spilling.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_q8_0_q8_0(
    m: usize,
    n: usize,
    k: usize,
    a: &[BlockQ8_0],
    lda: usize,
    b: &[BlockQ8_0],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    ith: usize,
    nth: usize,
) -> Result<()> {
    if nth == 0 {
        crate::bail!("sgemm_q8_0_q8_0: nth must be > 0")
    }
    if ith >= nth {
        crate::bail!("sgemm_q8_0_q8_0: ith {ith} >= nth {nth}")
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k > 0 {
        if a.len() < lda * (m - 1) + k {
            crate::bail!("sgemm_q8_0_q8_0: a slice too small ({} < {})", a.len(), lda * (m - 1) + k)
        }
        if b.len() < ldb * (n - 1) + k {
            crate::bail!("sgemm_q8_0_q8_0: b slice too small ({} < {})", b.len(), ldb * (n - 1) + k)
        }
    }
    if c.len() < ldc * (n - 1) + m {
        crate::bail!("sgemm_q8_0_q8_0: c slice too small ({} < {})", c.len(), ldc * (n - 1) + m)
    }
    unsafe {
        sgemm_q8_0_q8_0_raw(
            m,
            n,
            k,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            c.as_mut_ptr(),
            ldc,
            ith,
            nth,
        )
    };
    Ok(())
}

/// Raw-pointer entry point for `sgemm_q8_0_q8_0` used by the parallel
/// `BlockQ8_0::matmul` override. The caller is responsible for bounds and
/// for ensuring different `ith` values write to disjoint output tiles.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_q8_0_q8_0_raw(
    m: usize,
    n: usize,
    k: usize,
    a: *const BlockQ8_0,
    lda: usize,
    b: *const BlockQ8_0,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    ith: usize,
    nth: usize,
) {
    let blas = TinyBlasQ0Arm { k, a, lda, b, ldb, c, ldc, ith, nth };
    if dotprod() {
        unsafe { blas.mnpack::<Sdot>(0, m, 0, n) }
    } else {
        unsafe { blas.mnpack::<Widening>(0, m, 0, n) }
    }
}

/// The tiles of [`TinyBlasQ0Arm`] with one of the two dot products. Each tile shape stays a
/// function of its own.
trait Tiles {
    /// # Safety
    /// The bounds of [`sgemm_q8_0_q8_0_raw`].
    unsafe fn gemm<const RM: usize, const RN: usize>(
        blas: &TinyBlasQ0Arm,
        m0: usize,
        m: usize,
        n0: usize,
        n: usize,
    );
}

struct Sdot;
struct Widening;

impl Tiles for Sdot {
    /// # Safety
    /// As the trait's, and the CPU must have the dot product extension.
    #[inline(never)]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
    unsafe fn gemm<const RM: usize, const RN: usize>(
        blas: &TinyBlasQ0Arm,
        m0: usize,
        m: usize,
        n0: usize,
        n: usize,
    ) {
        unsafe { blas.gemm::<RM, RN, true>(m0, m, n0, n) }
    }
}

impl Tiles for Widening {
    #[inline(never)]
    unsafe fn gemm<const RM: usize, const RN: usize>(
        blas: &TinyBlasQ0Arm,
        m0: usize,
        m: usize,
        n0: usize,
        n: usize,
    ) {
        unsafe { blas.gemm::<RM, RN, false>(m0, m, n0, n) }
    }
}

struct TinyBlasQ0Arm {
    k: usize,
    a: *const BlockQ8_0,
    lda: usize,
    b: *const BlockQ8_0,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    ith: usize,
    nth: usize,
}

impl TinyBlasQ0Arm {
    #[inline(never)]
    unsafe fn mnpack<T: Tiles>(&self, m0: usize, m: usize, n0: usize, n: usize) {
        let mr = (m - m0).min(4);
        let nr = (n - n0).min(4);
        let (mc, nc) = match (mr << 4) | nr {
            0x44 => {
                T::gemm::<4, 4>(self, m0, m, n0, n);
                (4, 4)
            }
            0x43 => {
                T::gemm::<4, 3>(self, m0, m, n0, n);
                (4, 3)
            }
            0x34 => {
                T::gemm::<3, 4>(self, m0, m, n0, n);
                (3, 4)
            }
            0x42 => {
                T::gemm::<4, 2>(self, m0, m, n0, n);
                (4, 2)
            }
            0x24 => {
                T::gemm::<2, 4>(self, m0, m, n0, n);
                (2, 4)
            }
            0x41 => {
                T::gemm::<4, 1>(self, m0, m, n0, n);
                (4, 1)
            }
            0x14 => {
                T::gemm::<1, 4>(self, m0, m, n0, n);
                (1, 4)
            }
            0x33 => {
                T::gemm::<3, 3>(self, m0, m, n0, n);
                (3, 3)
            }
            0x32 => {
                T::gemm::<3, 2>(self, m0, m, n0, n);
                (3, 2)
            }
            0x23 => {
                T::gemm::<2, 3>(self, m0, m, n0, n);
                (2, 3)
            }
            0x22 => {
                T::gemm::<2, 2>(self, m0, m, n0, n);
                (2, 2)
            }
            0x31 => {
                T::gemm::<3, 1>(self, m0, m, n0, n);
                (3, 1)
            }
            0x13 => {
                T::gemm::<1, 3>(self, m0, m, n0, n);
                (1, 3)
            }
            0x21 => {
                T::gemm::<2, 1>(self, m0, m, n0, n);
                (2, 1)
            }
            0x12 => {
                T::gemm::<1, 2>(self, m0, m, n0, n);
                (1, 2)
            }
            0x11 => {
                T::gemm::<1, 1>(self, m0, m, n0, n);
                (1, 1)
            }
            _ => return,
        };
        let mp = m0 + (m - m0) / mc * mc;
        let np = n0 + (n - n0) / nc * nc;
        self.mnpack::<T>(mp, m, n0, np);
        self.mnpack::<T>(m0, m, np, n);
    }

    #[inline(always)]
    unsafe fn gemm<const RM: usize, const RN: usize, const SDOT: bool>(
        &self,
        m0: usize,
        m: usize,
        n0: usize,
        n: usize,
    ) {
        let ytiles = (m - m0) / RM;
        let xtiles = (n - n0) / RN;
        let tiles = xtiles * ytiles;
        if tiles == 0 {
            return;
        }
        let duty = tiles.div_ceil(self.nth);
        let start = duty * self.ith;
        let end = (start + duty).min(tiles);
        let zero = vdupq_n_f32(0.0);
        for job in start..end {
            let ii = m0 + job / xtiles * RM;
            let jj = n0 + job % xtiles * RN;
            let mut cv = [[zero; RM]; RN];
            for l in 0..self.k {
                // Row-amortized operand handling (P3 3a): the `a` (weight)
                // blocks of one k block are loaded once per (l, i) and their
                // scales materialized once per block, then the widening dot
                // runs against all `RN` `b` rows from those slots. This is
                // the amortization the wasm tile already carries
                // (`super::simd128`'s `gemm`, which materializes the same
                // per-`l` arrays); before it, every (row, col, block) pair
                // reloaded both operand blocks and re-converted both scales —
                // ~43% of this loop's instructions were the software f16→f32
                // scale bit-twiddling, and the kernel ran flat at
                // ~0.79-0.83 ns/MAC for every m (w02 §3.1, p02 disasm).
                // The accumulation order into each `cv[j][i]` is unchanged
                // (same `l` order, same per-block fma values), so the output
                // stays bit-identical to the previous loop.
                let mut a_vs = [(vdupq_n_s8(0), vdupq_n_s8(0)); RM];
                let mut a_ds = [0f32; RM];
                for i in 0..RM {
                    let a = &*self.a.add(self.lda * (ii + i) + l);
                    a_vs[i] = (vld1q_s8(a.qs.as_ptr()), vld1q_s8(a.qs.as_ptr().add(16)));
                    // P3 3b: the scale is preconverted f32 — materialized
                    // once per (l, i) here, used by every `b` row below.
                    a_ds[i] = a.d;
                }
                for j in 0..RN {
                    let b = &*self.b.add(self.ldb * (jj + j) + l);
                    let b_lo = vld1q_s8(b.qs.as_ptr());
                    let b_hi = vld1q_s8(b.qs.as_ptr().add(16));
                    let b_d = b.d;
                    for i in 0..RM {
                        let (a_lo, a_hi) = a_vs[i];
                        // Chain 3-arg `vdotq_acc_s32`: with dotprod this is
                        // two `sdot` instructions (one zeroing, one
                        // accumulating); without it the `q8_0`-scoped helper
                        // falls back to the pairwise-folded widening dot (P3
                        // 3c, bit-identical -- see `widening_dot_q8_0`). Use
                        // `vfmaq_n_f32` (not `vmlaq_n_f32`) so the
                        // multiply-add fuses into a single `fmla` rather than
                        // separate `fmul`/`fadd`.
                        let p = vdotq_acc_s32_q8_0::<SDOT>(
                            vdotq_s32_q8_0::<SDOT>(a_lo, b_lo),
                            a_hi,
                            b_hi,
                        );
                        let scale = a_ds[i] * b_d;
                        cv[j][i] = vfmaq_n_f32(cv[j][i], vcvtq_f32_s32(p), scale);
                    }
                }
            }
            for (j, cv) in cv.iter().enumerate() {
                for (i, cv) in cv.iter().enumerate() {
                    *self.c.add(self.ldc * (jj + j) + (ii + i)) = vaddvq_f32(*cv);
                }
            }
        }
    }
}

// P2: the m=1 q8_0 GEMV route — the production backbone decode kernel.
//
// At m=1 (one decode token) every backbone linear is a GEMV: a single lhs row
// against `n` weight rows, `k_blocks` q8_0 blocks deep. The generic tile above
// solves that case through its `mnpack` job recursion and an `RM x RN` loop
// that LLVM lowers with the four accumulators spilled to stack scratch and a
// 16-byte inner subloop (disasm-audited in
// `research/impl-p2/receipts/baseline-gemm41-disasm.txt`), landing near a
// quarter of one instruction per cycle. This route replaces exactly that case
// with a kernel that keeps its accumulators in registers and steps a full
// 32-byte block at a time.
//
// Bit-identity with the tile it replaces is the contract, not a goal. Each
// output element still accumulates its `k_blocks` block dots in the same
// order, through the same `vdotq_s32_q8_0` / `vdotq_acc_s32_q8_0` int32
// helpers (same lane mapping), the same `a.d * b.d` f32 scale, the same
// per-lane `vfmaq_n_f32` chain and the same `vaddvq_f32` epilogue. Grouping
// weight rows and splitting them across participants only reorders work
// *between* outputs; no single output's accumulation sequence changes, so the
// values are bit-for-bit identical (the P3/P3e `q8hash` convention).
//
// Scoped to arm32 + neon — the Echo Dot's production target. Every other
// target keeps the tile path unchanged.

#[cfg(all(target_feature = "neon", target_arch = "arm"))]
#[inline(never)]
unsafe fn gemv_q8_0_m1_group4(
    w: *const BlockQ8_0,
    x: *const BlockQ8_0,
    dst: *mut f32,
    row: usize,
    k_blocks: usize,
) {
    // Four *named* accumulators, interleaved load -> dot -> fma one row at a
    // time. An earlier `[float32x4_t; G]` + `for r in 0..G` form was NOT
    // unrolled by LLVM on arm32, so every accumulator round-tripped through
    // stack scratch on each iteration (disasm-audited: `vld1.64 [r0]` /
    // `vfma` / `vst1.64 [r0]` per row per block — the same trap the generic
    // tile falls into). Named variables give the register allocator four
    // distinct SSA values it can keep in NEON registers, and keeping only one
    // row's operand halves live at a time lets the four accumulators plus the
    // shared lhs block fit the 16 q registers.
    let mut acc0 = unsafe { vdupq_n_f32(0.0) };
    let mut acc1 = unsafe { vdupq_n_f32(0.0) };
    let mut acc2 = unsafe { vdupq_n_f32(0.0) };
    let mut acc3 = unsafe { vdupq_n_f32(0.0) };
    // `w0` points at weight row `row`; the group reads rows `row .. row + 4`,
    // each `k_blocks` deep, inside `w`'s `n * k_blocks` blocks.
    let w0 = w.add(row * k_blocks);
    let w1 = w0.add(k_blocks);
    let w2 = w1.add(k_blocks);
    let w3 = w2.add(k_blocks);
    for l in 0..k_blocks {
        // Block `l` of the single lhs row, inside `x`'s `k_blocks` blocks; its
        // two halves and its scale are shared by all four rows.
        let b = &*x.add(l);
        let b_lo = unsafe { vld1q_s8(b.qs.as_ptr()) };
        let b_hi = unsafe { vld1q_s8(b.qs.as_ptr().add(16)) };
        let b_d = b.d;
        // The tile's exact dot chain (low half zero-accumulated, high half
        // chained onto it; `false` selects the pairwise-folded widening form,
        // arm32 has no dot-product extension) and the exact scale + fused
        // multiply-add, per row.
        let a0 = &*w0.add(l);
        let p0 = unsafe {
            vdotq_acc_s32_q8_0::<false>(
                vdotq_s32_q8_0::<false>(vld1q_s8(a0.qs.as_ptr()), b_lo),
                vld1q_s8(a0.qs.as_ptr().add(16)),
                b_hi,
            )
        };
        acc0 = unsafe { vfmaq_n_f32(acc0, vcvtq_f32_s32(p0), a0.d * b_d) };
        let a1 = &*w1.add(l);
        let p1 = unsafe {
            vdotq_acc_s32_q8_0::<false>(
                vdotq_s32_q8_0::<false>(vld1q_s8(a1.qs.as_ptr()), b_lo),
                vld1q_s8(a1.qs.as_ptr().add(16)),
                b_hi,
            )
        };
        acc1 = unsafe { vfmaq_n_f32(acc1, vcvtq_f32_s32(p1), a1.d * b_d) };
        let a2 = &*w2.add(l);
        let p2 = unsafe {
            vdotq_acc_s32_q8_0::<false>(
                vdotq_s32_q8_0::<false>(vld1q_s8(a2.qs.as_ptr()), b_lo),
                vld1q_s8(a2.qs.as_ptr().add(16)),
                b_hi,
            )
        };
        acc2 = unsafe { vfmaq_n_f32(acc2, vcvtq_f32_s32(p2), a2.d * b_d) };
        let a3 = &*w3.add(l);
        let p3 = unsafe {
            vdotq_acc_s32_q8_0::<false>(
                vdotq_s32_q8_0::<false>(vld1q_s8(a3.qs.as_ptr()), b_lo),
                vld1q_s8(a3.qs.as_ptr().add(16)),
                b_hi,
            )
        };
        acc3 = unsafe { vfmaq_n_f32(acc3, vcvtq_f32_s32(p3), a3.d * b_d) };
    }
    *dst.add(row) = vaddvq_f32(acc0);
    *dst.add(row + 1) = vaddvq_f32(acc1);
    *dst.add(row + 2) = vaddvq_f32(acc2);
    *dst.add(row + 3) = vaddvq_f32(acc3);
}

#[cfg(all(target_feature = "neon", target_arch = "arm"))]
#[inline(never)]
unsafe fn gemv_q8_0_m1_row1(
    w: *const BlockQ8_0,
    x: *const BlockQ8_0,
    dst: *mut f32,
    row: usize,
    k_blocks: usize,
) {
    // One row, one named accumulator: the same value contract as the group,
    // used for the 1-3 row tail so a group of four is never formed past the
    // end of the range.
    let mut acc = unsafe { vdupq_n_f32(0.0) };
    let wr = w.add(row * k_blocks);
    for l in 0..k_blocks {
        let b = &*x.add(l);
        let a = &*wr.add(l);
        let p = unsafe {
            vdotq_acc_s32_q8_0::<false>(
                vdotq_s32_q8_0::<false>(vld1q_s8(a.qs.as_ptr()), vld1q_s8(b.qs.as_ptr())),
                vld1q_s8(a.qs.as_ptr().add(16)),
                vld1q_s8(b.qs.as_ptr().add(16)),
            )
        };
        acc = unsafe { vfmaq_n_f32(acc, vcvtq_f32_s32(p), a.d * b.d) };
    }
    *dst.add(row) = vaddvq_f32(acc);
}

#[cfg(all(target_feature = "neon", target_arch = "arm"))]
#[inline(never)]
unsafe fn gemv_q8_0_m1_rows(t: &GemvQ8M1) {
    let mut row = t.row0;
    // Full groups of four (the tile's `RM`): the lhs block loads amortize
    // across the group and four independent f32 chains stay in flight.
    while row + 4 <= t.row1 {
        unsafe { gemv_q8_0_m1_group4(t.w, t.x, t.dst, row, t.k_blocks) };
        row += 4;
    }
    // The 1-3 row tail, one row at a time.
    while row < t.row1 {
        unsafe { gemv_q8_0_m1_row1(t.w, t.x, t.dst, row, t.k_blocks) };
        row += 1;
    }
}

/// The operand bundle for [`gemv_q8_0_m1_rows`], so the hot row loop takes one
/// reference instead of six scalars.
#[cfg(all(target_feature = "neon", target_arch = "arm"))]
struct GemvQ8M1 {
    w: *const BlockQ8_0,
    x: *const BlockQ8_0,
    dst: *mut f32,
    row0: usize,
    row1: usize,
    k_blocks: usize,
}

/// The `ith` of `nth` contiguous weight-row ranges — the exact entry the
/// production `m == 1` dispatch in `k_quants::matmul_q8_0_sgemm` calls. Public
/// so an embedder (and the P2 A/B probe's parallel "hand" arm) can drive the
/// same kernel the production route runs, with the same row split, rather than
/// a separate copy. Bit-identical to the tile it replaces; see the module note
/// above [`gemv_q8_0_m1_group4`].
///
/// # Safety
/// `w` must address `n * k_blocks` [`BlockQ8_0`]s (row stride `k_blocks`),
/// `x` must address `k_blocks`, `dst` must address `n` floats, and no two
/// concurrent calls may share an `ith`.
#[cfg(all(target_feature = "neon", target_arch = "arm"))]
pub unsafe fn gemv_q8_0_m1_tile(
    w: *const BlockQ8_0,
    x: *const BlockQ8_0,
    dst: *mut f32,
    n: usize,
    k_blocks: usize,
    ith: usize,
    nth: usize,
) {
    if nth == 0 || ith >= nth || n == 0 {
        return;
    }
    // Contiguous row ranges, disjoint across `ith`; equal work per row keeps
    // the load balanced.
    let duty = n.div_ceil(nth);
    let start = (duty * ith).min(n);
    let end = (start + duty).min(n);
    let t = GemvQ8M1 { w, x, dst, row0: start, row1: end, k_blocks };
    // SAFETY: `[start, end)` is inside `[0, n)` and disjoint across `ith`.
    unsafe { gemv_q8_0_m1_rows(&t) };
}

#[cfg(all(target_feature = "neon", target_arch = "arm"))]
pub fn gemv_q8_0_m1(w: &[BlockQ8_0], x: &[BlockQ8_0], dst: &mut [f32], n: usize, k_blocks: usize) {
    assert!(w.len() >= n * k_blocks, "gemv_q8_0_m1: w too small ({} < {})", w.len(), n * k_blocks);
    assert!(x.len() >= k_blocks, "gemv_q8_0_m1: x too small ({} < {})", x.len(), k_blocks);
    assert!(dst.len() >= n, "gemv_q8_0_m1: dst too small ({} < {})", dst.len(), n);
    // SAFETY: the asserts above give the row loop its full contract with a
    // single participant over all `n` rows.
    let t = GemvQ8M1 {
        w: w.as_ptr(),
        x: x.as_ptr(),
        dst: dst.as_mut_ptr(),
        row0: 0,
        row1: n,
        k_blocks,
    };
    unsafe { gemv_q8_0_m1_rows(&t) };
}

#[inline(always)]
unsafe fn vec_dot_q8k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ8K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    let qk = QK_K;
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q8k_q8k: {n} is not divisible by {qk}")
    }

    let mut sumf = 0f32;
    for (xs, ys) in xs.iter().zip(ys.iter()) {
        unsafe {
            let mut sum_i = vdupq_n_s32(0);
            let scale = xs.d * ys.d;
            let xs = xs.qs.as_ptr();
            let ys = ys.qs.as_ptr();
            for i in (0..QK_K).step_by(16) {
                let xs = vld1q_s8(xs.add(i));
                let ys = vld1q_s8(ys.add(i));
                let xy = vdotq_s32::<SDOT>(xs, ys);
                sum_i = vaddq_s32(sum_i, xy)
            }
            sumf += vaddvq_s32(sum_i) as f32 * scale
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn vec_dot_q6k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ6K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q6k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sum = 0f32;
    unsafe {
        let m4b = vdupq_n_u8(0xF);

        let mone = vdupq_n_u8(3);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d_all = f16_to_f32(x.d);

            let mut q6 = x.ql.as_ptr();
            let mut qh = x.qh.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut scale = x.scales.as_ptr();

            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let scales = vld1q_s8(scale);
            let q6scales =
                int16x8x2_t(vmovl_s8(vget_low_s8(scales)), vmovl_s8(vget_high_s8(scales)));

            let prod = vaddq_s32(
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.0), vget_low_s16(q6scales.0)),
                    vmull_s16(vget_high_s16(q8sums.0), vget_high_s16(q6scales.0)),
                ),
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.1), vget_low_s16(q6scales.1)),
                    vmull_s16(vget_high_s16(q8sums.1), vget_high_s16(q6scales.1)),
                ),
            );
            let isum_mins = vaddvq_s32(prod);

            let mut isum = 0i32;

            for _j in 0..QK_K / 128 {
                let qhbits = vld1q_u8_x2(qh);
                qh = qh.add(32);
                let q6bits = vld1q_u8_x4(q6);
                q6 = q6.add(64);
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q6h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
                let q6h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
                let shifted = vshrq_n_u8(qhbits.0, 2);
                let q6h_2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 2);
                let q6h_3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

                let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.0, m4b), q6h_0));
                let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.1, m4b), q6h_1));
                let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.2, m4b), q6h_2));
                let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.3, m4b), q6h_3));

                let p0 = vdotq_s32::<SDOT>(q6bytes_0, q8bytes.0);
                let p1 = vdotq_s32::<SDOT>(q6bytes_1, q8bytes.1);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p0) * scale0 + vaddvq_s32(p1) * scale1;
                scale = scale.add(2);

                let p2 = vdotq_s32::<SDOT>(q6bytes_2, q8bytes.2);
                let p3 = vdotq_s32::<SDOT>(q6bytes_3, q8bytes.3);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p2) * scale0 + vaddvq_s32(p3) * scale1;
                scale = scale.add(2);

                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let shifted = vshrq_n_u8(qhbits.0, 4);
                let q6h_0 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 4);
                let q6h_1 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.0, 6);
                let q6h_2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 6);
                let q6h_3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

                let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.0, 4), q6h_0));
                let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.1, 4), q6h_1));
                let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.2, 4), q6h_2));
                let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.3, 4), q6h_3));

                let p0 = vdotq_s32::<SDOT>(q6bytes_0, q8bytes.0);
                let p1 = vdotq_s32::<SDOT>(q6bytes_1, q8bytes.1);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p0) * scale0 + vaddvq_s32(p1) * scale1;
                scale = scale.add(2);

                let p2 = vdotq_s32::<SDOT>(q6bytes_2, q8bytes.2);
                let p3 = vdotq_s32::<SDOT>(q6bytes_3, q8bytes.3);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p2) * scale0 + vaddvq_s32(p3) * scale1;
                scale = scale.add(2);
            }
            sum += d_all * y.d * ((isum - 32 * isum_mins) as f32);
        }
    }
    Ok(sum)
}

#[inline(always)]
unsafe fn vec_dot_q5k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ5K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q5k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4b = vdupq_n_u8(0xF);
        let mone = vdupq_n_u8(1);
        let mtwo = vdupq_n_u8(2);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * f16_to_f32(x.d);
            let dmin = y.d * f16_to_f32(x.dmin);

            let q8sums =
                vpaddq_s16(vld1q_s16(y.bsums.as_ptr()), vld1q_s16(y.bsums.as_ptr().add(8)));

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            let mins8 = vld1_u8((utmp.as_ptr() as *const u8).add(8));
            let mins = vreinterpretq_s16_u16(vmovl_u8(mins8));
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            let sumi_mins = vaddvq_s32(prod);

            let mut scales = utmp.as_ptr() as *const u8;

            let mut q5 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut qhbits = vld1q_u8_x2(x.qh.as_ptr());

            let mut sumi = 0i32;

            for _j in 0..QK_K / 64 {
                let q5bits = vld1q_u8_x2(q5);
                q5 = q5.add(32);
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q5h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
                let q5h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
                let q5h_2 = vshlq_n_u8(vandq_u8(mtwo, qhbits.0), 3);
                let q5h_3 = vshlq_n_u8(vandq_u8(mtwo, qhbits.1), 3);
                qhbits.0 = vshrq_n_u8(qhbits.0, 2);
                qhbits.1 = vshrq_n_u8(qhbits.1, 2);

                let q5bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.0, m4b), q5h_0));
                let q5bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.1, m4b), q5h_1));
                let q5bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.0, 4), q5h_2));
                let q5bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.1, 4), q5h_3));

                let p0 = vdotq_s32::<SDOT>(q5bytes_0, q8bytes.0);
                let p1 = vdotq_s32::<SDOT>(q5bytes_1, q8bytes.1);
                sumi += vaddvq_s32(vaddq_s32(p0, p1)) * *scales as i32;
                scales = scales.add(1);

                let p2 = vdotq_s32::<SDOT>(q5bytes_2, q8bytes.2);
                let p3 = vdotq_s32::<SDOT>(q5bytes_3, q8bytes.3);
                sumi += vaddvq_s32(vaddq_s32(p2, p3)) * *scales as i32;
                scales = scales.add(1);
            }
            sumf += d * sumi as f32 - dmin * sumi_mins as f32;
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn vec_dot_q4k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ4K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q4k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    let mut scales = [0u8; 16];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4b = vdupq_n_u8(0xF);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * f16_to_f32(x.d);
            let dmin = y.d * f16_to_f32(x.dmin);

            let q8sums =
                vpaddq_s16(vld1q_s16(y.bsums.as_ptr()), vld1q_s16(y.bsums.as_ptr().add(8)));

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            let mins8 = vld1_u32(
                [utmp[1] & KMASK1, ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4)]
                    .as_ptr(),
            );
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[0] &= KMASK1;

            let mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            sumf -= dmin * vaddvq_s32(prod) as f32;

            LittleEndian::write_u32_into(&utmp, &mut scales);

            let mut q4 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;

            for j in 0..QK_K / 64 {
                let q4bits = vld1q_u8_x2(q4);
                q4 = q4.add(32);
                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let q4bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b)),
                    vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b)),
                );
                let p0 = vdotq_s32::<SDOT>(q4bytes.0, q8bytes.0);
                let p1 = vdotq_s32::<SDOT>(q4bytes.1, q8bytes.1);
                sumi1 += vaddvq_s32(vaddq_s32(p0, p1)) * scales[2 * j] as i32;

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let q4bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4)),
                    vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4)),
                );
                let p2 = vdotq_s32::<SDOT>(q4bytes.0, q8bytes.0);
                let p3 = vdotq_s32::<SDOT>(q4bytes.1, q8bytes.1);
                sumi2 += vaddvq_s32(vaddq_s32(p2, p3)) * scales[2 * j + 1] as i32;
            }
            sumf += d * (sumi1 + sumi2) as f32;
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn vec_dot_q3k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ3K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q3k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    let mut aux = [0u32; 3];
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    unsafe {
        let m3b = vdupq_n_u8(0x3);
        let m0 = vdupq_n_u8(1);
        let m1 = vshlq_n_u8(m0, 1);
        let m2 = vshlq_n_u8(m0, 2);
        let m3 = vshlq_n_u8(m0, 3);
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * f16_to_f32(x.d);
            let mut q3 = x.qs.as_ptr();
            let qh = x.hmask.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut qhbits = vld1q_u8_x2(qh);

            let mut isum = 0i32;

            // Set up scales
            LittleEndian::read_u32_into(&x.scales, &mut aux);

            utmp[3] = ((aux[1] >> 4) & KMASK2) | (((aux[2] >> 6) & KMASK1) << 4);
            utmp[2] = ((aux[0] >> 4) & KMASK2) | (((aux[2] >> 4) & KMASK1) << 4);
            utmp[1] = (aux[1] & KMASK2) | (((aux[2] >> 2) & KMASK1) << 4);
            utmp[0] = (aux[0] & KMASK2) | ((aux[2] & KMASK1) << 4);

            let mut scale = utmp.as_mut_ptr() as *mut i8;
            for j in 0..16 {
                *scale.add(j) -= 32i8
            }

            for j in 0..QK_K / 128 {
                let q3bits = vld1q_u8_x2(q3);
                q3 = q3.add(32);
                let q8bytes_1 = vld1q_s8_x4(q8);
                q8 = q8.add(64);
                let q8bytes_2 = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q3h_0 = vshlq_n_u8(vbicq_u8(m0, qhbits.0), 2);
                let q3h_1 = vshlq_n_u8(vbicq_u8(m0, qhbits.1), 2);
                let q3h_2 = vshlq_n_u8(vbicq_u8(m1, qhbits.0), 1);
                let q3h_3 = vshlq_n_u8(vbicq_u8(m1, qhbits.1), 1);

                let q3bytes_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(q3bits.0, m3b)),
                    vreinterpretq_s8_u8(q3h_0),
                );
                let q3bytes_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(q3bits.1, m3b)),
                    vreinterpretq_s8_u8(q3h_1),
                );
                let q3bytes_2 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 2), m3b)),
                    vreinterpretq_s8_u8(q3h_2),
                );
                let q3bytes_3 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 2), m3b)),
                    vreinterpretq_s8_u8(q3h_3),
                );

                let p0 = vdotq_s32::<SDOT>(q3bytes_0, q8bytes_1.0);
                let p1 = vdotq_s32::<SDOT>(q3bytes_1, q8bytes_1.1);
                let p2 = vdotq_s32::<SDOT>(q3bytes_2, q8bytes_1.2);
                let p3 = vdotq_s32::<SDOT>(q3bytes_3, q8bytes_1.3);
                isum += vaddvq_s32(p0) * *scale as i32
                    + vaddvq_s32(p1) * *scale.add(1) as i32
                    + vaddvq_s32(p2) * *scale.add(2) as i32
                    + vaddvq_s32(p3) * *scale.add(3) as i32;
                scale = scale.add(4);

                let q3h_0 = vbicq_u8(m2, qhbits.0);
                let q3h_1 = vbicq_u8(m2, qhbits.1);
                let q3h_2 = vshrq_n_u8(vbicq_u8(m3, qhbits.0), 1);
                let q3h_3 = vshrq_n_u8(vbicq_u8(m3, qhbits.1), 1);

                let q3bytes_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 4), m3b)),
                    vreinterpretq_s8_u8(q3h_0),
                );
                let q3bytes_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 4), m3b)),
                    vreinterpretq_s8_u8(q3h_1),
                );
                let q3bytes_2 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 6), m3b)),
                    vreinterpretq_s8_u8(q3h_2),
                );
                let q3bytes_3 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 6), m3b)),
                    vreinterpretq_s8_u8(q3h_3),
                );

                let p0 = vdotq_s32::<SDOT>(q3bytes_0, q8bytes_2.0);
                let p1 = vdotq_s32::<SDOT>(q3bytes_1, q8bytes_2.1);
                let p2 = vdotq_s32::<SDOT>(q3bytes_2, q8bytes_2.2);
                let p3 = vdotq_s32::<SDOT>(q3bytes_3, q8bytes_2.3);
                isum += vaddvq_s32(p0) * *scale as i32
                    + vaddvq_s32(p1) * *scale.add(1) as i32
                    + vaddvq_s32(p2) * *scale.add(2) as i32
                    + vaddvq_s32(p3) * *scale.add(3) as i32;
                scale = scale.add(4);

                if j == 0 {
                    qhbits.0 = vshrq_n_u8(qhbits.0, 4);
                    qhbits.1 = vshrq_n_u8(qhbits.1, 4);
                }
            }
            sumf += d * isum as f32;
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn vec_dot_q2k_q8k_with<const SDOT: bool>(
    n: usize,
    xs: &[BlockQ2K],
    ys: &[BlockQ8K],
) -> Result<f32> {
    if !n.is_multiple_of(QK_K) {
        crate::bail!("vec_dot_q2k_q8k: {n} is not divisible by {QK_K}")
    }
    let mut sumf = 0f32;
    let mut aux = [0u8; 16];

    unsafe {
        let m3 = vdupq_n_u8(0x3);
        let m4 = vdupq_n_u8(0xF);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * f16_to_f32(x.d);
            let dmin = -y.d * f16_to_f32(x.dmin);

            let mut q2 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();
            let sc = x.scales.as_ptr();

            let mins_and_scales = vld1q_u8(sc);
            let scales = vandq_u8(mins_and_scales, m4);
            vst1q_u8(aux.as_mut_ptr(), scales);

            let mins = vshrq_n_u8(mins_and_scales, 4);
            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let mins16 = int16x8x2_t(
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins))),
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins))),
            );
            let s0 = vaddq_s32(
                vmull_s16(vget_low_s16(mins16.0), vget_low_s16(q8sums.0)),
                vmull_s16(vget_high_s16(mins16.0), vget_high_s16(q8sums.0)),
            );
            let s1 = vaddq_s32(
                vmull_s16(vget_low_s16(mins16.1), vget_low_s16(q8sums.1)),
                vmull_s16(vget_high_s16(mins16.1), vget_high_s16(q8sums.1)),
            );
            sumf += dmin * vaddvq_s32(vaddq_s32(s0, s1)) as f32;

            let mut isum = 0i32;
            let mut is = 0usize;

            // TODO: dotprod
            for _j in 0..QK_K / 128 {
                let q2bits = vld1q_u8_x2(q2);
                q2 = q2.add(32);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let mut q2bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vandq_u8(q2bits.0, m3)),
                    vreinterpretq_s8_u8(vandq_u8(q2bits.1, m3)),
                );
                isum += multiply_accum_with_scale::<SDOT>(&aux, is, 0, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 2), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 2), m3));
                isum += multiply_accum_with_scale::<SDOT>(&aux, is, 2, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 4), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 4), m3));
                isum += multiply_accum_with_scale::<SDOT>(&aux, is, 4, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 6), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 6), m3));
                isum += multiply_accum_with_scale::<SDOT>(&aux, is, 6, q2bytes, q8bytes);

                is += 8;
            }
            sumf += d * isum as f32;
        }
    }
    Ok(sumf)
}

#[inline(always)]
unsafe fn multiply_accum_with_scale<const SDOT: bool>(
    aux: &[u8; 16],
    is: usize,
    index: usize,
    q2bytes: int8x16x2_t,
    q8bytes: int8x16x2_t,
) -> i32 {
    let p1 = vdotq_s32::<SDOT>(q2bytes.0, q8bytes.0);
    let p2 = vdotq_s32::<SDOT>(q2bytes.1, q8bytes.1);
    vaddvq_s32(p1) * aux[is + index] as i32 + vaddvq_s32(p2) * aux[is + 1 + index] as i32
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::super::k_quants::GgmlType;
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn quantized<T: GgmlType>(xs: &[f32]) -> Vec<T> {
        let mut blocks = vec![T::zeros(); xs.len() / T::BLCK_SIZE];
        T::from_float(xs, &mut blocks).unwrap();
        blocks
    }

    /// Both builds of a kernel add up the same integer products, so they agree to the bit, and
    /// with the kernel that uses no SIMD to rounding. Needs a CPU with the dot product
    /// extension, to run the build that uses it.
    #[test]
    fn both_dot_products_give_the_same_bits() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        macro_rules! check {
            ($with:ident, $x:ty, $y:ty) => {{
                #[target_feature(enable = "dotprod")]
                unsafe fn with_sdot(n: usize, xs: &[$x], ys: &[$y]) -> f32 {
                    unsafe { $with::<true>(n, xs, ys) }.unwrap()
                }
                for (n, seed) in [(256, 1), (1024, 2), (4096, 3)] {
                    let xs = quantized::<$x>(&data(n, seed));
                    let ys = quantized::<$y>(&data(n, seed + 100));
                    // SAFETY: without `SDOT` the kernel needs nothing of the CPU.
                    let widening = unsafe { $with::<false>(n, &xs, &ys) }.unwrap();
                    // SAFETY: the CPU has the dot product extension, checked above.
                    let sdot = unsafe { with_sdot(n, &xs, &ys) };
                    assert_eq!(widening.to_bits(), sdot.to_bits(), "{} n={n}", stringify!($with));
                    let plain = <$x>::vec_dot_unopt(n, &xs, &ys).unwrap();
                    assert!(
                        (sdot - plain).abs() <= 1e-4 * plain.abs().max(1.0),
                        "{} n={n}: {sdot} against {plain}",
                        stringify!($with)
                    );
                }
            }};
        }
        check!(vec_dot_q4_0_q8_0_with, BlockQ4_0, BlockQ8_0);
        check!(vec_dot_q8_0_q8_0_with, BlockQ8_0, BlockQ8_0);
        check!(vec_dot_q8k_q8k_with, BlockQ8K, BlockQ8K);
        check!(vec_dot_q6k_q8k_with, BlockQ6K, BlockQ8K);
        check!(vec_dot_q5k_q8k_with, BlockQ5K, BlockQ8K);
        check!(vec_dot_q4k_q8k_with, BlockQ4K, BlockQ8K);
        check!(vec_dot_q3k_q8k_with, BlockQ3K, BlockQ8K);
        check!(vec_dot_q2k_q8k_with, BlockQ2K, BlockQ8K);
    }

    /// The same for the sgemm tiles: every tile shape, and a split over threads.
    #[test]
    fn both_sgemm_tiles_give_the_same_bits() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        // 7 by 6 takes every tile shape from 4x4 down to 1x1.
        let (m, n, k) = (7, 6, 64);
        let kb = k / QK8_0;
        let a = quantized::<BlockQ8_0>(&data(m * k, 5));
        let b = quantized::<BlockQ8_0>(&data(n * k, 6));
        let run = |sdot: bool, nth: usize| {
            let mut c = vec![0f32; m * n];
            for ith in 0..nth {
                let (lda, ldb, ldc) = (kb, kb, m);
                let c = c.as_mut_ptr();
                let blas = TinyBlasQ0Arm {
                    k: kb,
                    a: a.as_ptr(),
                    lda,
                    b: b.as_ptr(),
                    ldb,
                    c,
                    ldc,
                    ith,
                    nth,
                };
                // SAFETY: `a` holds `m` rows and `b` `n` rows of `kb` blocks, `c` `m * n`
                // floats, and the CPU has the dot product extension, checked above.
                unsafe {
                    if sdot {
                        blas.mnpack::<Sdot>(0, m, 0, n)
                    } else {
                        blas.mnpack::<Widening>(0, m, 0, n)
                    }
                }
            }
            c
        };
        let want = run(false, 1);
        assert!(want.iter().any(|v| *v != 0.0));
        for (j, col) in want.chunks(m).enumerate() {
            for (i, got) in col.iter().enumerate() {
                let (x, y) = (&a[i * kb..(i + 1) * kb], &b[j * kb..(j + 1) * kb]);
                let plain = BlockQ8_0::vec_dot_unopt(k, x, y).unwrap();
                assert!((got - plain).abs() <= 1e-4 * plain.abs().max(1.0), "[{i}, {j}]");
            }
        }
        for nth in [1, 3] {
            for sdot in [false, true] {
                let got = run(sdot, nth);
                assert!(
                    got.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()),
                    "sdot {sdot}, {nth} threads"
                );
            }
        }
    }
}

/// P3 3c: the pairwise-folded widening dot must agree with the unfolded one lane for
/// lane and bit for bit. Needs no dot product extension, so it runs wherever the
/// widening build does -- 32-bit Arm included, which the sdot comparisons above
/// cannot reach.
#[cfg(test)]
mod fold_tests {
    use super::*;

    fn lanes(v: int32x4_t) -> [i32; 4] {
        let mut out = [0i32; 4];
        // SAFETY: storing four i32 lanes into the array's four slots.
        unsafe { vst1q_s32(out.as_mut_ptr(), v) };
        out
    }

    /// Deterministic full-range bytes for the weight side, which may hold `-128`.
    fn weight_bytes(n: usize, seed: u32) -> Vec<i8> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as i8
            })
            .collect()
    }

    /// The same for the activation side, which `BlockQ8_0::from_float` keeps within
    /// `±127` -- the guarantee the i16 pair sums rely on.
    fn activation_bytes(n: usize, seed: u32) -> Vec<i8> {
        weight_bytes(n, seed).into_iter().map(|q| q.max(-127)).collect()
    }

    #[test]
    fn folded_widening_dot_matches_unfolded_bits() {
        let weight_cases: Vec<Vec<i8>> = vec![
            weight_bytes(16 * 8, 7),
            vec![-128; 16],
            vec![127; 16],
            (0..16).map(|i| if i % 2 == 0 { -128 } else { 127 }).collect(),
        ];
        let activation_cases: Vec<Vec<i8>> = vec![
            activation_bytes(16 * 8, 99),
            vec![127; 16],
            vec![-127; 16],
            (0..16).map(|i| if i % 2 == 0 { 127 } else { -127 }).collect(),
        ];
        // Cases 1 and 2 pair the all-`-128` weight stream against the extreme
        // activations: the worst i16 pair sums are -2 * 128 * 127 = -32512 and
        // +2 * 128 * 127 = +32512, both inside i16 by the activation bound.

        for (ci, (aw, bw)) in weight_cases.iter().zip(activation_cases.iter()).enumerate() {
            // SAFETY: the arrays hold exactly 16 bytes each, and neither helper reads
            // anything of the CPU.
            let (a, b) = unsafe { (vld1q_s8(aw.as_ptr()), vld1q_s8(bw.as_ptr())) };
            // SAFETY: building splat vectors reads nothing of the CPU.
            let accs = unsafe { [vdupq_n_s32(0), vdupq_n_s32(1), vdupq_n_s32(i32::MIN)] };
            for acc in accs {
                // SAFETY: as above.
                let unfolded = unsafe { widening_dot(acc, a, b) };
                // SAFETY: as above.
                let folded = unsafe { widening_dot_q8_0(acc, a, b) };
                assert_eq!(
                    lanes(unfolded),
                    lanes(folded),
                    "case {ci}: acc lane0 {}",
                    lanes(acc)[0]
                );
            }
        }
        // The deterministic streams again at every relative phase, so no lane grouping
        // goes untested.
        let w = weight_bytes(16 * 16, 12345);
        let s = activation_bytes(16 * 16, 54321);
        for off in 0..16 {
            // SAFETY: both slices are 256 bytes and every offset below stays 16 inside.
            let (a, b) = unsafe {
                (vld1q_s8(w.as_ptr().add(off)), vld1q_s8(s.as_ptr().add(off * 37 % 240)))
            };
            // SAFETY: as above.
            let unfolded = unsafe { widening_dot(vdupq_n_s32(0), a, b) };
            // SAFETY: as above.
            let folded = unsafe { widening_dot_q8_0(vdupq_n_s32(0), a, b) };
            assert_eq!(lanes(unfolded), lanes(folded), "offset {off}");
        }
    }
}
