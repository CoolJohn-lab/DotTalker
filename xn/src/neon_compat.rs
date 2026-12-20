//! NEON intrinsics for the direct kernels: aarch64's, or 32-bit ARM's plus the three the kernels use
//! that 32-bit ARM lacks.

#[cfg(target_arch = "aarch64")]
pub use core::arch::aarch64::*;
#[cfg(target_arch = "arm")]
pub use core::arch::arm::*;

#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vaddvq_f32(a: float32x4_t) -> f32 {
    unsafe {
        let s = vadd_f32(vget_low_f32(a), vget_high_f32(a));
        vget_lane_f32::<0>(vpadd_f32(s, s))
    }
}

#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vpaddq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    unsafe {
        vcombine_f32(
            vpadd_f32(vget_low_f32(a), vget_high_f32(a)),
            vpadd_f32(vget_low_f32(b), vget_high_f32(b)),
        )
    }
}

#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vfmaq_laneq_f32<const L: i32>(
    a: float32x4_t,
    b: float32x4_t,
    v: float32x4_t,
) -> float32x4_t {
    unsafe {
        let half = if L < 2 { vget_low_f32(v) } else { vget_high_f32(v) };
        let x = if L % 2 == 0 { vdup_lane_f32::<0>(half) } else { vdup_lane_f32::<1>(half) };
        vfmaq_f32(a, b, vcombine_f32(x, x))
    }
}

#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vaddvq_s32(a: int32x4_t) -> i32 {
    unsafe {
        let s = vadd_s32(vget_low_s32(a), vget_high_s32(a));
        vget_lane_s32::<0>(vpadd_s32(s, s))
    }
}

#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vpaddq_s32(a: int32x4_t, b: int32x4_t) -> int32x4_t {
    unsafe {
        vcombine_s32(
            vpadd_s32(vget_low_s32(a), vget_high_s32(a)),
            vpadd_s32(vget_low_s32(b), vget_high_s32(b)),
        )
    }
}

#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vpaddq_s16(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    unsafe {
        vcombine_s16(
            vpadd_s16(vget_low_s16(a), vget_high_s16(a)),
            vpadd_s16(vget_low_s16(b), vget_high_s16(b)),
        )
    }
}

/// 32-bit NEON has no divide: a reciprocal estimate and two Newton steps.
#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vdivq_f32(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    unsafe {
        let mut r = vrecpeq_f32(b);
        r = vmulq_f32(vrecpsq_f32(b, r), r);
        r = vmulq_f32(vrecpsq_f32(b, r), r);
        vmulq_f32(a, r)
    }
}

#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vmaxvq_f32(a: float32x4_t) -> f32 {
    unsafe {
        let m = vpmax_f32(vget_low_f32(a), vget_high_f32(a));
        vget_lane_f32::<0>(vpmax_f32(m, m))
    }
}

#[cfg(target_arch = "arm")]
#[inline(always)]
pub unsafe fn vmaxvq_u32(a: uint32x4_t) -> u32 {
    unsafe {
        let m = vpmax_u32(vget_low_u32(a), vget_high_u32(a));
        vget_lane_u32::<0>(vpmax_u32(m, m))
    }
}
