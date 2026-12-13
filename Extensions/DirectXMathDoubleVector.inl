//-------------------------------------------------------------------------------------
// DirectXMathDoubleVector.inl -- Double-precision extension for SIMD C++ Math library
//
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
//
// https://go.microsoft.com/fwlink/?LinkID=615560
//-------------------------------------------------------------------------------------

#pragma once

//------------------------------------------------------------------------------

namespace MathInternal
{
#if defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    inline uint32_t XM_CALLCONV XMDMaskBits(FXMDVECTOR V) noexcept
    {
        return wasm_i64x2_bitmask(V.val[0]) | (wasm_i64x2_bitmask(V.val[1]) << 2);
    }
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    inline uint64_t XM_CALLCONV XMDPackComparisonMask(FXMDVECTOR V) noexcept
    {
        const uint32x4_t vTemp = vuzp1q_u32(vreinterpretq_u32_f64(V.val[0]), vreinterpretq_u32_f64(V.val[1]));
        return vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(vTemp)), 0);
    }
#endif

    // Comparison masks contain either all zero bits or all one bits in each lane.
    inline bool XM_CALLCONV mask_any_full(FXMDVECTOR mask) noexcept
    {
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
        return (mask.vector4_u64[0] | mask.vector4_u64[1] | mask.vector4_u64[2] | mask.vector4_u64[3]) != 0;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
        return wasm_v128_any_true(wasm_v128_or(mask.val[0], mask.val[1]));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
        return XMDPackComparisonMask(mask) != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
        return _mm256_movemask_pd(mask) != 0;
#endif
    }

    inline bool XM_CALLCONV mask_all_full(FXMDVECTOR mask) noexcept
    {
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
        return (mask.vector4_u64[0] & mask.vector4_u64[1] & mask.vector4_u64[2] & mask.vector4_u64[3]) != 0;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
        return wasm_i64x2_all_true(wasm_v128_and(mask.val[0], mask.val[1]));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
        return XMDPackComparisonMask(mask) == UINT64_MAX;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
        return _mm256_movemask_pd(mask) == 0xF;
#endif
    }

#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
    inline XMDVECTOR XM_CALLCONV replicate_m128d_to_m256d(__m128d value) noexcept
    {
#if defined(_XM_DOUBLE_AVX2_INTRINSICS_)
        return _mm256_broadcastsd_pd(value);
#else
        return _mm256_insertf128_pd(_mm256_castpd128_pd256(value), value, 1);
#endif
    }

#endif

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    inline uint8x16_t neon_f64x2_byte_lane_indices(uint32_t first, uint32_t second) noexcept
    {
        const uint8x8_t byteOffsets = vreinterpret_u8_u64(vcreate_u64(0x0706050403020100ULL));
        const uint8x8_t firstBase   = vdup_n_u8(static_cast<uint8_t>((first & 7U) * 8U));
        const uint8x8_t secondBase  = vdup_n_u8(static_cast<uint8_t>((second & 7U) * 8U));
        return vcombine_u8(vadd_u8(firstBase, byteOffsets), vadd_u8(secondBase, byteOffsets));
    }

    inline float64x2_t XM_CALLCONV permute_pair_neon_f64x4(FXMDVECTOR value1, FXMDVECTOR value2, uint32_t first, uint32_t second) noexcept
    {
        const uint8x16x4_t table{ {
            vreinterpretq_u8_f64(value1.val[0]),
            vreinterpretq_u8_f64(value1.val[1]),
            vreinterpretq_u8_f64(value2.val[0]),
            vreinterpretq_u8_f64(value2.val[1]),
        } };
        return vreinterpretq_f64_u8(vqtbl4q_u8(table, neon_f64x2_byte_lane_indices(first, second)));
    }

    inline XMDVECTOR XM_CALLCONV
    permute_neon_f64x4(FXMDVECTOR value1, FXMDVECTOR value2, uint32_t x, uint32_t y, uint32_t z, uint32_t w) noexcept
    {
        return XMDVECTOR{ { permute_pair_neon_f64x4(value1, value2, x, y), permute_pair_neon_f64x4(value1, value2, z, w) } };
    }

#endif
    inline uint32_t XM_CALLCONV comparison_record(FXMDVECTOR mask) noexcept
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        const int  bits = _mm256_movemask_pd(mask);
        const bool any  = bits != 0;
        const bool all  = bits == 0xF;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
        const uint64_t bits = XMDPackComparisonMask(mask);
        const bool     any  = bits != 0;
        const bool     all  = bits == UINT64_MAX;
#else
        const bool any = mask_any_full(mask);
        const bool all = mask_all_full(mask);
#endif
        if (all)
        {
            return XM_CRMASK_CR6TRUE;
        }
        if (!any)
        {
            return XM_CRMASK_CR6FALSE;
        }
        return 0;
    }

    // Lengths and dot products are replicated. Reuse one NEON register for
    // both halves, or compute one scalar result and broadcast it.
    inline XMDVECTOR XM_CALLCONV sqrt_replicated(FXMDVECTOR value) noexcept
    {
#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
        const float64x2_t root = vsqrtq_f64(value.val[0]);
        return XMDVECTOR{ { root, root } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
        const __m128d low  = _mm256_castpd256_pd128(value);
        const __m128d root = _mm_sqrt_sd(low, low);
        return replicate_m128d_to_m256d(_mm_unpacklo_pd(root, root));
#else
        return XMDVectorReplicate(sqrt(XMDVectorGetX(value)));
#endif
    }

    inline XMDVECTOR XM_CALLCONV reciprocal_sqrt_replicated(FXMDVECTOR value) noexcept
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        const __m128d low        = _mm256_castpd256_pd128(value);
        const __m128d root       = _mm_sqrt_sd(low, low);
        const __m128d reciprocal = _mm_div_sd(_mm_set_sd(1.0), root);
        return replicate_m128d_to_m256d(_mm_unpacklo_pd(reciprocal, reciprocal));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
        const float64x2_t root       = vsqrtq_f64(value.val[0]);
        const float64x2_t reciprocal = vdivq_f64(vdupq_n_f64(1.0), root);
        return XMDVECTOR{ { reciprocal, reciprocal } };
#else
        return XMDVectorReplicate(1.0 / sqrt(XMDVectorGetX(value)));
#endif
    }

    // Both operands must be replicated, as for a ratio of two dot products.
    inline XMDVECTOR XM_CALLCONV divide_replicated(FXMDVECTOR numerator, FXMDVECTOR denominator) noexcept
    {
        return XMDVectorReplicate(XMDVectorGetX(numerator) / XMDVectorGetX(denominator));
    }

    inline XMDVECTOR XM_CALLCONV acos_replicated(FXMDVECTOR value) noexcept
    {
        return XMDVectorReplicate(acos(XMDVectorGetX(value)));
    }

    inline XMDVECTOR XM_CALLCONV clamp_length(FXMDVECTOR V, FXMDVECTOR LengthMin, FXMDVECTOR LengthMax, GXMDVECTOR LengthSq) noexcept
    {
        const XMDVECTOR Zero           = XMDVectorZero();
        XMDVECTOR       RcpLength      = reciprocal_sqrt_replicated(LengthSq);
        XMDVECTOR       InfiniteLength = XMDVectorEqualInt(LengthSq, XMDVectorSplatInfinity());
        XMDVECTOR       ZeroLength     = XMDVectorEqual(LengthSq, Zero);
        XMDVECTOR       Length         = XMDVectorMultiply(LengthSq, RcpLength);
        XMDVECTOR       Normal         = XMDVectorMultiply(V, RcpLength);
        XMDVECTOR       Select         = XMDVectorEqualInt(InfiniteLength, ZeroLength);
        Length                         = XMDVectorSelect(LengthSq, Length, Select);
        Normal                         = XMDVectorSelect(LengthSq, Normal, Select);

        XMDVECTOR ControlMax  = XMDVectorGreater(Length, LengthMax);
        XMDVECTOR ControlMin  = XMDVectorLess(Length, LengthMin);
        XMDVECTOR ClampLength = XMDVectorSelect(Length, LengthMax, ControlMax);
        ClampLength           = XMDVectorSelect(ClampLength, LengthMin, ControlMin);
        XMDVECTOR Result      = XMDVectorMultiply(Normal, ClampLength);

        // Preserve the original vector (with no precision loss) if the length falls within the given range
        XMDVECTOR Control = XMDVectorEqualInt(ControlMax, ControlMin);
        return XMDVectorSelect(Result, V, Control);
    }

} // namespace MathInternal

/****************************************************************************
 *
 * General Vector
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
// Assignment operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// Return a vector with all elements equaling zero
inline XMDVECTOR XM_CALLCONV XMDVectorZero() noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 vResult = { { { 0.0, 0.0, 0.0, 0.0 } } };
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorReplicate(0.0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vdupq_n_f64(0.0), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_setzero_pd();
#endif
}

//------------------------------------------------------------------------------
// Initialize a vector with four floating point values
inline XMDVECTOR XM_CALLCONV XMDVectorSet(double x, double y, double z, double w) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 vResult = { { { x, y, z, w } } };
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_make(x, y), wasm_f64x2_make(z, w) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    float64x2_t V0 = vsetq_lane_f64(y, vdupq_n_f64(x), 1);
    float64x2_t V1 = vsetq_lane_f64(w, vdupq_n_f64(z), 1);
    return XMDVECTOR{ { V0, V1 } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_set_pd(w, z, y, x);
#endif
}

//------------------------------------------------------------------------------
// Initialize a vector with four integer values
inline XMDVECTOR XM_CALLCONV XMDVectorSetInt(uint64_t x, uint64_t y, uint64_t z, uint64_t w) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 vResult = { { { x, y, z, w } } };
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_u64x2_make(x, y), wasm_u64x2_make(z, w) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcombine_u64(vcreate_u64(x), vcreate_u64(y))),
        vreinterpretq_f64_u64(vcombine_u64(vcreate_u64(z), vcreate_u64(w))) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_castsi256_pd(
        _mm256_set_epi64x(static_cast<long long>(w), static_cast<long long>(z), static_cast<long long>(y), static_cast<long long>(x)));
#endif
}

//------------------------------------------------------------------------------
// Initialize a vector with a replicated floating point value
inline XMDVECTOR XM_CALLCONV XMDVectorReplicate(double Value) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 vResult;
    vResult.f[0] = vResult.f[1] = vResult.f[2] = vResult.f[3] = Value;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const v128_t v = wasm_f64x2_splat(Value);
    return XMDVECTOR{ { v, v } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Pair = vdupq_n_f64(Value);
    return XMDVECTOR{ { Pair, Pair } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_set1_pd(Value);
#endif
}

//------------------------------------------------------------------------------
// Initialize a vector with a replicated floating point value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorReplicatePtr(const double* pValue) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    double       Value = pValue[0];
    XMDVECTORF64 vResult;
    vResult.f[0] = vResult.f[1] = vResult.f[2] = vResult.f[3] = Value;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const v128_t v = wasm_v128_load64_splat(pValue);
    return XMDVECTOR{ { v, v } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Pair = vld1q_dup_f64(pValue);
    return XMDVECTOR{ { Pair, Pair } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_broadcast_sd(pValue);
#endif
}

//------------------------------------------------------------------------------
// Initialize a vector with a replicated integer value
inline XMDVECTOR XM_CALLCONV XMDVectorReplicateInt(uint64_t Value) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 vResult;
    vResult.u[0] = vResult.u[1] = vResult.u[2] = vResult.u[3] = Value;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const v128_t v = wasm_u64x2_splat(Value);
    return XMDVECTOR{ { v, v } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Pair = vreinterpretq_f64_u64(vdupq_n_u64(Value));
    return XMDVECTOR{ { Pair, Pair } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(Value)));
#endif
}

//------------------------------------------------------------------------------
// Initialize a vector with a replicated integer value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorReplicateIntPtr(const uint64_t* pValue) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint64_t     Value = pValue[0];
    XMDVECTORU64 vResult;
    vResult.u[0] = vResult.u[1] = vResult.u[2] = vResult.u[3] = Value;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const v128_t v = wasm_v128_load64_splat(pValue);
    return XMDVECTOR{ { v, v } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Pair = vreinterpretq_f64_u64(vld1q_dup_u64(pValue));
    return XMDVECTOR{ { Pair, Pair } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_broadcast_sd(reinterpret_cast<const double*>(pValue));
#endif
}

//------------------------------------------------------------------------------
// Initialize a vector with all bits set (true mask)
inline XMDVECTOR XM_CALLCONV XMDVectorTrueInt() noexcept
{
    return XMDVectorReplicateInt(XMD_SELECT_1);
}

//------------------------------------------------------------------------------
// Initialize a vector with all bits clear (false mask)
inline XMDVECTOR XM_CALLCONV XMDVectorFalseInt() noexcept
{
    return XMDVectorZero();
}

//------------------------------------------------------------------------------
// Replicate the x component of the vector
inline XMDVECTOR XM_CALLCONV XMDVectorSplatX(FXMDVECTOR V) noexcept
{
    return XMDVectorSwizzle<XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_X>(V);
}

//------------------------------------------------------------------------------
// Replicate the y component of the vector
inline XMDVECTOR XM_CALLCONV XMDVectorSplatY(FXMDVECTOR V) noexcept
{
    return XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_Y, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(V);
}

//------------------------------------------------------------------------------
// Replicate the z component of the vector
inline XMDVECTOR XM_CALLCONV XMDVectorSplatZ(FXMDVECTOR V) noexcept
{
    return XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_Z, XM_SWIZZLE_Z, XM_SWIZZLE_Z>(V);
}

//------------------------------------------------------------------------------
// Replicate the w component of the vector
inline XMDVECTOR XM_CALLCONV XMDVectorSplatW(FXMDVECTOR V) noexcept
{
    return XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_W>(V);
}

//------------------------------------------------------------------------------
// Return a vector of 1.0,1.0,1.0,1.0
inline XMDVECTOR XM_CALLCONV XMDVectorSplatOne() noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 vResult;
    vResult.f[0] = vResult.f[1] = vResult.f[2] = vResult.f[3] = 1.0;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorReplicate(1.0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Pair = vdupq_n_f64(1.0);
    return XMDVECTOR{ { Pair, Pair } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return g_XMDOne;
#endif
}

//------------------------------------------------------------------------------
// Return a vector of INF,INF,INF,INF
inline XMDVECTOR XM_CALLCONV XMDVectorSplatInfinity() noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 vResult;
    vResult.u[0] = vResult.u[1] = vResult.u[2] = vResult.u[3] = 0x7FF0000000000000ULL;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorReplicateInt(0x7FF0000000000000ULL);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Pair = vreinterpretq_f64_u64(vdupq_n_u64(0x7FF0000000000000ULL));
    return XMDVECTOR{ { Pair, Pair } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return g_XMDInfinity;
#endif
}

//------------------------------------------------------------------------------
// Return a vector of Q_NAN,Q_NAN,Q_NAN,Q_NAN
inline XMDVECTOR XM_CALLCONV XMDVectorSplatQNaN() noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 vResult;
    vResult.u[0] = vResult.u[1] = vResult.u[2] = vResult.u[3] = 0x7FF8000000000000ULL;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorReplicateInt(0x7FF8000000000000ULL);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Pair = vreinterpretq_f64_u64(vdupq_n_u64(0x7FF8000000000000ULL));
    return XMDVECTOR{ { Pair, Pair } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return g_XMDQNaN;
#endif
}

//------------------------------------------------------------------------------
// Return a vector of 2.2204460492503131e-16,2.2204460492503131e-16,2.2204460492503131e-16,2.2204460492503131e-16
inline XMDVECTOR XM_CALLCONV XMDVectorSplatEpsilon() noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 vResult;
    vResult.u[0] = vResult.u[1] = vResult.u[2] = vResult.u[3] = 0x3CB0000000000000ULL;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorReplicateInt(0x3CB0000000000000ULL);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Pair = vreinterpretq_f64_u64(vdupq_n_u64(0x3CB0000000000000ULL));
    return XMDVECTOR{ { Pair, Pair } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return g_XMDEpsilon;
#endif
}

//------------------------------------------------------------------------------
// Return a vector of -0.0 (0x8000000000000000),-0.0,-0.0,-0.0
inline XMDVECTOR XM_CALLCONV XMDVectorSplatSignMask() noexcept
{
    return XMDVectorReplicateInt(0x8000000000000000ULL);
}

//------------------------------------------------------------------------------
// Return a floating point value via an index. This is not a recommended
// function to use due to performance loss.
inline double XM_CALLCONV XMDVectorGetByIndex(FXMDVECTOR V, size_t i) noexcept
{
    assert(i < 4);
    _Analysis_assume_(i < 4);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_f64[i];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDVECTORF64 value;
    value.v = V;
    return value.f[i];
#else
    XMDVECTORF64 U;
    U.v = V;
    return U.f[i];
#endif
}

//------------------------------------------------------------------------------
// Return the X component in an FPU register.
inline double XM_CALLCONV XMDVectorGetX(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_f64[0];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return wasm_f64x2_extract_lane(V.val[0], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vgetq_lane_f64(V.val[0], 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm_cvtsd_f64(_mm256_castpd256_pd128(V));
#endif
}

//------------------------------------------------------------------------------
// Return the Y component in an FPU register.
inline double XM_CALLCONV XMDVectorGetY(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_f64[1];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return wasm_f64x2_extract_lane(V.val[0], 1);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vgetq_lane_f64(V.val[0], 1);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128d vTemp = _mm256_castpd256_pd128(V);
    return _mm_cvtsd_f64(_mm_unpackhi_pd(vTemp, vTemp));
#endif
}

//------------------------------------------------------------------------------
// Return the Z component in an FPU register.
inline double XM_CALLCONV XMDVectorGetZ(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_f64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return wasm_f64x2_extract_lane(V.val[1], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vgetq_lane_f64(V.val[1], 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm_cvtsd_f64(_mm256_extractf128_pd(V, 1));
#endif
}

//------------------------------------------------------------------------------
// Return the W component in an FPU register.
inline double XM_CALLCONV XMDVectorGetW(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_f64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return wasm_f64x2_extract_lane(V.val[1], 1);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vgetq_lane_f64(V.val[1], 1);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128d vTemp = _mm256_extractf128_pd(V, 1);
    return _mm_cvtsd_f64(_mm_unpackhi_pd(vTemp, vTemp));
#endif
}

//------------------------------------------------------------------------------
// Store a component indexed by i into a 64 bit float location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetByIndexPtr(double* f, FXMDVECTOR V, size_t i) noexcept
{
    assert(f != nullptr);
    assert(i < 4);
    _Analysis_assume_(i < 4);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *f = V.vector4_f64[i];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    *f = XMDVectorGetByIndex(V, i);
#else
    XMDVECTORF64 U;
    U.v = V;
    *f  = U.f[i];
#endif
}

//------------------------------------------------------------------------------
// Store the X component into a 64 bit float location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetXPtr(double* x, FXMDVECTOR V) noexcept
{
    assert(x != nullptr);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *x = V.vector4_f64[0];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(x, V.val[0], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_f64(x, V.val[0], 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_sd(x, _mm256_castpd256_pd128(V));
#endif
}

//------------------------------------------------------------------------------
// Store the Y component into a 64 bit float location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetYPtr(double* y, FXMDVECTOR V) noexcept
{
    assert(y != nullptr);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *y = V.vector4_f64[1];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(y, V.val[0], 1);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_f64(y, V.val[0], 1);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storeh_pd(y, _mm256_castpd256_pd128(V));
#endif
}

//------------------------------------------------------------------------------
// Store the Z component into a 64 bit float location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetZPtr(double* z, FXMDVECTOR V) noexcept
{
    assert(z != nullptr);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *z = V.vector4_f64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(z, V.val[1], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_f64(z, V.val[1], 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_sd(z, _mm256_extractf128_pd(V, 1));
#endif
}

//------------------------------------------------------------------------------
// Store the W component into a 64 bit float location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetWPtr(double* w, FXMDVECTOR V) noexcept
{
    assert(w != nullptr);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *w = V.vector4_f64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(w, V.val[1], 1);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_f64(w, V.val[1], 1);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storeh_pd(w, _mm256_extractf128_pd(V, 1));
#endif
}

//------------------------------------------------------------------------------
// Return an integer value via an index. This is not a recommended
// function to use due to performance loss.
inline uint64_t XM_CALLCONV XMDVectorGetIntByIndex(FXMDVECTOR V, size_t i) noexcept
{
    assert(i < 4);
    _Analysis_assume_(i < 4);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_u64[i];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDVECTORU64 value;
    value.v = V;
    return value.u[i];
#else
    XMDVECTORU64 U;
    U.v = V;
    return U.u[i];
#endif
}

//------------------------------------------------------------------------------
// Return the X component in an integer register.
inline uint64_t XM_CALLCONV XMDVectorGetIntX(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_u64[0];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return wasm_u64x2_extract_lane(V.val[0], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vgetq_lane_u64(vreinterpretq_u64_f64(V.val[0]), 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_) && (defined(_M_X64) || defined(__x86_64__))
    return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_castpd_si128(_mm256_castpd256_pd128(V))));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTORU64 U;
    U.v = V;
    return U.u[0];
#endif
}

//------------------------------------------------------------------------------
// Return the Y component in an integer register.
inline uint64_t XM_CALLCONV XMDVectorGetIntY(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_u64[1];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return wasm_u64x2_extract_lane(V.val[0], 1);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vgetq_lane_u64(vreinterpretq_u64_f64(V.val[0]), 1);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_) && (defined(_M_X64) || defined(__x86_64__))
    const __m128i vTemp = _mm_castpd_si128(_mm256_castpd256_pd128(V));
    return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(vTemp, vTemp)));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTORU64 U;
    U.v = V;
    return U.u[1];
#endif
}

//------------------------------------------------------------------------------
// Return the Z component in an integer register.
inline uint64_t XM_CALLCONV XMDVectorGetIntZ(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_u64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return wasm_u64x2_extract_lane(V.val[1], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vgetq_lane_u64(vreinterpretq_u64_f64(V.val[1]), 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_) && (defined(_M_X64) || defined(__x86_64__))
    return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_castpd_si128(_mm256_extractf128_pd(V, 1))));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTORU64 U;
    U.v = V;
    return U.u[2];
#endif
}

//------------------------------------------------------------------------------
// Return the W component in an integer register.
inline uint64_t XM_CALLCONV XMDVectorGetIntW(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return V.vector4_u64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return wasm_u64x2_extract_lane(V.val[1], 1);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vgetq_lane_u64(vreinterpretq_u64_f64(V.val[1]), 1);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_) && (defined(_M_X64) || defined(__x86_64__))
    const __m128i vTemp = _mm_castpd_si128(_mm256_extractf128_pd(V, 1));
    return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(vTemp, vTemp)));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTORU64 U;
    U.v = V;
    return U.u[3];
#endif
}

//------------------------------------------------------------------------------
// Store a component indexed by i into a 64 bit integer location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetIntByIndexPtr(uint64_t* x, FXMDVECTOR V, size_t i) noexcept
{
    assert(x != nullptr);
    assert(i < 4);
    _Analysis_assume_(i < 4);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *x = V.vector4_u64[i];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    *x = XMDVectorGetIntByIndex(V, i);
#else
    XMDVECTORU64 U;
    U.v = V;
    *x  = U.u[i];
#endif
}

//------------------------------------------------------------------------------
// Store the X component into a 64 bit integer location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetIntXPtr(uint64_t* x, FXMDVECTOR V) noexcept
{
    assert(x != nullptr);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *x = V.vector4_u64[0];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(x, V.val[0], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_u64(x, vreinterpretq_u64_f64(V.val[0]), 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_sd(reinterpret_cast<double*>(x), _mm256_castpd256_pd128(V));
#endif
}

//------------------------------------------------------------------------------
// Store the Y component into a 64 bit integer location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetIntYPtr(uint64_t* y, FXMDVECTOR V) noexcept
{
    assert(y != nullptr);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *y = V.vector4_u64[1];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(y, V.val[0], 1);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_u64(y, vreinterpretq_u64_f64(V.val[0]), 1);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storeh_pd(reinterpret_cast<double*>(y), _mm256_castpd256_pd128(V));
#endif
}

//------------------------------------------------------------------------------
// Store the Z component into a 64 bit integer location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetIntZPtr(uint64_t* z, FXMDVECTOR V) noexcept
{
    assert(z != nullptr);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *z = V.vector4_u64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(z, V.val[1], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_u64(z, vreinterpretq_u64_f64(V.val[1]), 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_sd(reinterpret_cast<double*>(z), _mm256_extractf128_pd(V, 1));
#endif
}

//------------------------------------------------------------------------------
// Store the W component into a 64 bit integer location in memory.
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorGetIntWPtr(uint64_t* w, FXMDVECTOR V) noexcept
{
    assert(w != nullptr);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *w = V.vector4_u64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(w, V.val[1], 1);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_u64(w, vreinterpretq_u64_f64(V.val[1]), 1);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storeh_pd(reinterpret_cast<double*>(w), _mm256_extractf128_pd(V, 1));
#endif
}

//------------------------------------------------------------------------------
// Set a single indexed floating point component
inline XMDVECTOR XM_CALLCONV XMDVectorSetByIndex(FXMDVECTOR V, double f, size_t i) noexcept
{
    assert(i < 4);
    _Analysis_assume_(i < 4);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR Result      = V;
    Result.vector4_f64[i] = f;
    return Result;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDVECTORF64 value;
    value.v    = V;
    value.f[i] = f;
    return value.v;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const uint64x2_t  index       = vdupq_n_u64(i);
    const uint64x2_t  lowIndices  = vcombine_u64(vcreate_u64(0), vcreate_u64(1));
    const uint64x2_t  highIndices = vcombine_u64(vcreate_u64(2), vcreate_u64(3));
    const float64x2_t value       = vdupq_n_f64(f);
    return XMDVECTOR{ { vbslq_f64(vceqq_u64(index, lowIndices), value, V.val[0]),
        vbslq_f64(vceqq_u64(index, highIndices), value, V.val[1]) } };
#elif defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    const __m256i mask = _mm256_cmpeq_epi64(_mm256_set1_epi64x(static_cast<long long>(i)), _mm256_set_epi64x(3, 2, 1, 0));
    return _mm256_blendv_pd(V, _mm256_set1_pd(f), _mm256_castsi256_pd(mask));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d mask = _mm256_cmp_pd(_mm256_set1_pd(static_cast<double>(i)), _mm256_set_pd(3.0, 2.0, 1.0, 0.0), _CMP_EQ_OQ);
    return _mm256_blendv_pd(V, _mm256_set1_pd(f), mask);
#endif
}

//------------------------------------------------------------------------------
// Sets the X component of a vector to a passed floating point value
inline XMDVECTOR XM_CALLCONV XMDVectorSetX(FXMDVECTOR V, double x) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 U = { { { x, V.vector4_f64[1], V.vector4_f64[2], V.vector4_f64[3] } } };
    return U.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_replace_lane(V.val[0], 0, x), V.val[1] } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR result = V;
    result.val[0]    = vsetq_lane_f64(x, V.val[0], 0);
    return result;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_blend_pd(V, _mm256_castpd128_pd256(_mm_set_sd(x)), 0x1);
#endif
}

//------------------------------------------------------------------------------
// Sets the Y component of a vector to a passed floating point value
inline XMDVECTOR XM_CALLCONV XMDVectorSetY(FXMDVECTOR V, double y) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 U = { { { V.vector4_f64[0], y, V.vector4_f64[2], V.vector4_f64[3] } } };
    return U.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_replace_lane(V.val[0], 1, y), V.val[1] } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR result = V;
    result.val[0]    = vsetq_lane_f64(y, V.val[0], 1);
    return result;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_blend_pd(V, _mm256_set1_pd(y), 0x2);
#endif
}

//------------------------------------------------------------------------------
// Sets the Z component of a vector to a passed floating point value
inline XMDVECTOR XM_CALLCONV XMDVectorSetZ(FXMDVECTOR V, double z) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 U = { { { V.vector4_f64[0], V.vector4_f64[1], z, V.vector4_f64[3] } } };
    return U.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { V.val[0], wasm_f64x2_replace_lane(V.val[1], 0, z) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR result = V;
    result.val[1]    = vsetq_lane_f64(z, V.val[1], 0);
    return result;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_blend_pd(V, _mm256_set1_pd(z), 0x4);
#endif
}

//------------------------------------------------------------------------------
// Sets the W component of a vector to a passed floating point value
inline XMDVECTOR XM_CALLCONV XMDVectorSetW(FXMDVECTOR V, double w) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 U = { { { V.vector4_f64[0], V.vector4_f64[1], V.vector4_f64[2], w } } };
    return U.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { V.val[0], wasm_f64x2_replace_lane(V.val[1], 1, w) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR result = V;
    result.val[1]    = vsetq_lane_f64(w, V.val[1], 1);
    return result;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_blend_pd(V, _mm256_set1_pd(w), 0x8);
#endif
}

//------------------------------------------------------------------------------
// Sets a component of a vector to a floating point value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetByIndexPtr(FXMDVECTOR V, const double* f, size_t i) noexcept
{
    assert(f != nullptr);
    return XMDVectorSetByIndex(V, *f, i);
}

//------------------------------------------------------------------------------
// Sets the X component of a vector to a floating point value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetXPtr(FXMDVECTOR V, const double* x) noexcept
{
    assert(x != nullptr);
    return XMDVectorSetX(V, *x);
}

//------------------------------------------------------------------------------
// Sets the Y component of a vector to a floating point value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetYPtr(FXMDVECTOR V, const double* y) noexcept
{
    assert(y != nullptr);
    return XMDVectorSetY(V, *y);
}

//------------------------------------------------------------------------------
// Sets the Z component of a vector to a floating point value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetZPtr(FXMDVECTOR V, const double* z) noexcept
{
    assert(z != nullptr);
    return XMDVectorSetZ(V, *z);
}

//------------------------------------------------------------------------------
// Sets the W component of a vector to a floating point value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetWPtr(FXMDVECTOR V, const double* w) noexcept
{
    assert(w != nullptr);
    return XMDVectorSetW(V, *w);
}

//------------------------------------------------------------------------------
// Sets a component of a vector to an integer passed by value
inline XMDVECTOR XM_CALLCONV XMDVectorSetIntByIndex(FXMDVECTOR V, uint64_t x, size_t i) noexcept
{
    assert(i < 4);
    _Analysis_assume_(i < 4);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR Result      = V;
    Result.vector4_u64[i] = x;
    return Result;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDVECTORU64 value;
    value.v    = V;
    value.u[i] = x;
    return value.v;
#else
    // Store integer lanes explicitly; union updates can leave stale AVX lanes
    // under optimized MSVC, and a scalar double round trip can quiet NaN bits.
    XM_ALIGNED_DATA(32) uint64_t Values[4];
    XMDStoreLongLong4A(Values, V);
    Values[i] = x;
    return XMDLoadLongLong4A(Values);
#endif
}

//------------------------------------------------------------------------------
// Sets the X component of a vector to an integer passed by value
inline XMDVECTOR XM_CALLCONV XMDVectorSetIntX(FXMDVECTOR V, uint64_t x) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 U = { { { x, V.vector4_u64[1], V.vector4_u64[2], V.vector4_u64[3] } } };
    return U.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_u64x2_replace_lane(V.val[0], 0, x), V.val[1] } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR result = V;
    result.val[0]    = vreinterpretq_f64_u64(vsetq_lane_u64(x, vreinterpretq_u64_f64(V.val[0]), 0));
    return result;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_blend_pd(V, _mm256_castpd128_pd256(_mm_castsi128_pd(_mm_set_epi64x(0, static_cast<long long>(x)))), 0x1);
#endif
}

//------------------------------------------------------------------------------
// Sets the Y component of a vector to an integer passed by value
inline XMDVECTOR XM_CALLCONV XMDVectorSetIntY(FXMDVECTOR V, uint64_t y) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 U = { { { V.vector4_u64[0], y, V.vector4_u64[2], V.vector4_u64[3] } } };
    return U.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_u64x2_replace_lane(V.val[0], 1, y), V.val[1] } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR result = V;
    result.val[0]    = vreinterpretq_f64_u64(vsetq_lane_u64(y, vreinterpretq_u64_f64(V.val[0]), 1));
    return result;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_blend_pd(V, _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(y))), 0x2);
#endif
}

//------------------------------------------------------------------------------
// Sets the Z component of a vector to an integer passed by value
inline XMDVECTOR XM_CALLCONV XMDVectorSetIntZ(FXMDVECTOR V, uint64_t z) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 U = { { { V.vector4_u64[0], V.vector4_u64[1], z, V.vector4_u64[3] } } };
    return U.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { V.val[0], wasm_u64x2_replace_lane(V.val[1], 0, z) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR result = V;
    result.val[1]    = vreinterpretq_f64_u64(vsetq_lane_u64(z, vreinterpretq_u64_f64(V.val[1]), 0));
    return result;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_blend_pd(V, _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(z))), 0x4);
#endif
}

//------------------------------------------------------------------------------
// Sets the W component of a vector to an integer passed by value
inline XMDVECTOR XM_CALLCONV XMDVectorSetIntW(FXMDVECTOR V, uint64_t w) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 U = { { { V.vector4_u64[0], V.vector4_u64[1], V.vector4_u64[2], w } } };
    return U.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { V.val[0], wasm_u64x2_replace_lane(V.val[1], 1, w) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR result = V;
    result.val[1]    = vreinterpretq_f64_u64(vsetq_lane_u64(w, vreinterpretq_u64_f64(V.val[1]), 1));
    return result;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_blend_pd(V, _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(w))), 0x8);
#endif
}

//------------------------------------------------------------------------------
// Sets a component of a vector to an integer value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetIntByIndexPtr(FXMDVECTOR V, const uint64_t* x, size_t i) noexcept
{
    assert(x != nullptr);
    return XMDVectorSetIntByIndex(V, *x, i);
}

//------------------------------------------------------------------------------
// Sets the X component of a vector to an integer value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetIntXPtr(FXMDVECTOR V, const uint64_t* x) noexcept
{
    assert(x != nullptr);
    return XMDVectorSetIntX(V, *x);
}

//------------------------------------------------------------------------------
// Sets the Y component of a vector to an integer value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetIntYPtr(FXMDVECTOR V, const uint64_t* y) noexcept
{
    assert(y != nullptr);
    return XMDVectorSetIntY(V, *y);
}

//------------------------------------------------------------------------------
// Sets the Z component of a vector to an integer value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetIntZPtr(FXMDVECTOR V, const uint64_t* z) noexcept
{
    assert(z != nullptr);
    return XMDVectorSetIntZ(V, *z);
}

//------------------------------------------------------------------------------
// Sets the W component of a vector to an integer value passed by pointer
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorSetIntWPtr(FXMDVECTOR V, const uint64_t* w) noexcept
{
    assert(w != nullptr);
    return XMDVectorSetIntW(V, *w);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle(FXMDVECTOR V, uint32_t E0, uint32_t E1, uint32_t E2, uint32_t E3) noexcept
{
    assert(E0 < 4U && E1 < 4U && E2 < 4U && E3 < 4U);
    _Analysis_assume_(E0 < 4U && E1 < 4U && E2 < 4U && E3 < 4U);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { V.vector4_f64[E0], V.vector4_f64[E1], V.vector4_f64[E2], V.vector4_f64[E3] } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDVECTORU64 value;
    value.v = V;
    return XMDVectorSetInt(value.u[E0], value.u[E1], value.u[E2], value.u[E3]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const uint8x16x2_t Table{ {
        vreinterpretq_u8_f64(V.val[0]),
        vreinterpretq_u8_f64(V.val[1]),
    } };
    const float64x2_t  Low  = vreinterpretq_f64_u8(vqtbl2q_u8(Table, MathInternal::neon_f64x2_byte_lane_indices(E0 & 3U, E1 & 3U)));
    const float64x2_t  High = vreinterpretq_f64_u8(vqtbl2q_u8(Table, MathInternal::neon_f64x2_byte_lane_indices(E2 & 3U, E3 & 3U)));
    return XMDVECTOR{ { Low, High } };
#elif defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    __m256i vControl = _mm256_set_epi64x(E3, E2, E1, E0);
    vControl         = _mm256_slli_epi64(vControl, 1);
    vControl         = _mm256_or_si256(vControl, _mm256_slli_epi64(vControl, 32));
    vControl         = _mm256_or_si256(vControl, _mm256_set1_epi64x(0x0000000100000000LL));
    return _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(V), vControl));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XM_ALIGNED_DATA(32) double aPtr[4];
    _mm256_store_pd(aPtr, V);
    return _mm256_set_pd(aPtr[E3], aPtr[E2], aPtr[E1], aPtr[E0]);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV
XMDVectorPermute(FXMDVECTOR V1, FXMDVECTOR V2, uint32_t PermuteX, uint32_t PermuteY, uint32_t PermuteZ, uint32_t PermuteW) noexcept
{
    assert(PermuteX < 8U && PermuteY < 8U && PermuteZ < 8U && PermuteW < 8U);
    _Analysis_assume_(PermuteX < 8U && PermuteY < 8U && PermuteZ < 8U && PermuteW < 8U);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return XMDVectorSet(PermuteX < 4U ? XMDVectorGetByIndex(V1, PermuteX) : XMDVectorGetByIndex(V2, PermuteX - 4U),
        PermuteY < 4U ? XMDVectorGetByIndex(V1, PermuteY) : XMDVectorGetByIndex(V2, PermuteY - 4U),
        PermuteZ < 4U ? XMDVectorGetByIndex(V1, PermuteZ) : XMDVectorGetByIndex(V2, PermuteZ - 4U),
        PermuteW < 4U ? XMDVectorGetByIndex(V1, PermuteW) : XMDVectorGetByIndex(V2, PermuteW - 4U));
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    uint64_t lanes[8];
    wasm_v128_store(lanes, V1.val[0]);
    wasm_v128_store(lanes + 2, V1.val[1]);
    wasm_v128_store(lanes + 4, V2.val[0]);
    wasm_v128_store(lanes + 6, V2.val[1]);
    return XMDVectorSetInt(lanes[PermuteX], lanes[PermuteY], lanes[PermuteZ], lanes[PermuteW]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return MathInternal::permute_neon_f64x4(V1, V2, PermuteX, PermuteY, PermuteZ, PermuteW);
#elif defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    const __m256i Three    = _mm256_set1_epi64x(3);
    __m256i       vControl = _mm256_set_epi64x(PermuteW, PermuteZ, PermuteY, PermuteX);
    const __m256d vSelect  = _mm256_castsi256_pd(_mm256_cmpgt_epi64(vControl, Three));
    vControl               = _mm256_slli_epi64(_mm256_and_si256(vControl, Three), 1);
    vControl               = _mm256_or_si256(vControl, _mm256_slli_epi64(vControl, 32));
    vControl               = _mm256_or_si256(vControl, _mm256_set1_epi64x(0x0000000100000000LL));
    const XMDVECTOR vTemp1 = _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(V1), vControl));
    const XMDVECTOR vTemp2 = _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(V2), vControl));
    return _mm256_or_pd(_mm256_andnot_pd(vSelect, vTemp1), _mm256_and_pd(vSelect, vTemp2));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XM_ALIGNED_DATA(32) double aPtr[8];
    _mm256_store_pd(aPtr, V1);
    _mm256_store_pd(aPtr + 4, V2);
    return _mm256_set_pd(aPtr[PermuteW], aPtr[PermuteZ], aPtr[PermuteY], aPtr[PermuteX]);
#endif
}

//------------------------------------------------------------------------------
// Define a control vector to be used in XMDVectorSelect
// operations.  The four integers specified in XMDVectorSelectControl
// serve as indices to select between components in two vectors.
// The first index controls selection for the first component of
// the vectors involved in a select operation, the second index
// controls selection for the second component etc.  A value of
// zero for an index causes the corresponding component from the first
// vector to be selected whereas a one causes the component from the
// second vector to be selected instead.
inline XMDVECTOR XM_CALLCONV XMDVectorSelectControl(uint32_t VectorIndex0,
    uint32_t                                                 VectorIndex1,
    uint32_t                                                 VectorIndex2,
    uint32_t                                                 VectorIndex3) noexcept
{
    assert(VectorIndex0 < 2U);
    assert(VectorIndex1 < 2U);
    assert(VectorIndex2 < 2U);
    assert(VectorIndex3 < 2U);
    _Analysis_assume_(VectorIndex0 < 2U);
    _Analysis_assume_(VectorIndex1 < 2U);
    _Analysis_assume_(VectorIndex2 < 2U);
    _Analysis_assume_(VectorIndex3 < 2U);
#if defined(_XM_DOUBLE_NO_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorSetInt(0ULL - VectorIndex0, 0ULL - VectorIndex1, 0ULL - VectorIndex2, 0ULL - VectorIndex3);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const uint64x2_t low  = vcombine_u64(vcreate_u64(VectorIndex0), vcreate_u64(VectorIndex1));
    const uint64x2_t high = vcombine_u64(vcreate_u64(VectorIndex2), vcreate_u64(VectorIndex3));
    return XMDVECTOR{ { vreinterpretq_f64_u64(vtstq_u64(low, low)), vreinterpretq_f64_u64(vtstq_u64(high, high)) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i indices = _mm_set_epi32(static_cast<int>(VectorIndex3),
        static_cast<int>(VectorIndex2),
        static_cast<int>(VectorIndex1),
        static_cast<int>(VectorIndex0));
    return _mm256_cmp_pd(_mm256_cvtepi32_pd(indices), _mm256_setzero_pd(), _CMP_NEQ_OQ);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorSelect(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Control) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Result = { { {
        (V1.vector4_u64[0] & ~Control.vector4_u64[0]) | (V2.vector4_u64[0] & Control.vector4_u64[0]),
        (V1.vector4_u64[1] & ~Control.vector4_u64[1]) | (V2.vector4_u64[1] & Control.vector4_u64[1]),
        (V1.vector4_u64[2] & ~Control.vector4_u64[2]) | (V2.vector4_u64[2] & Control.vector4_u64[2]),
        (V1.vector4_u64[3] & ~Control.vector4_u64[3]) | (V2.vector4_u64[3] & Control.vector4_u64[3]),
    } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_bitselect(V2.val[0], V1.val[0], Control.val[0]),
        wasm_v128_bitselect(V2.val[1], V1.val[1], Control.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vbslq_f64(vreinterpretq_u64_f64(Control.val[0]), V2.val[0], V1.val[0]),
        vbslq_f64(vreinterpretq_u64_f64(Control.val[1]), V2.val[1], V1.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_or_pd(_mm256_andnot_pd(Control, V1), _mm256_and_pd(V2, Control));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorMergeXY(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Result = { { {
        V1.vector4_u64[0],
        V2.vector4_u64[0],
        V1.vector4_u64[1],
        V2.vector4_u64[1],
    } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorPermute<0, 4, 1, 5>(V1, V2);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vzip1q_f64(V1.val[0], V2.val[0]), vzip2q_f64(V1.val[0], V2.val[0]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d lo = _mm256_unpacklo_pd(V1, V2);
    const __m256d hi = _mm256_unpackhi_pd(V1, V2);
    return _mm256_permute2f128_pd(lo, hi, 0x20);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorMergeZW(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Result = { { { V1.vector4_u64[2], V2.vector4_u64[2], V1.vector4_u64[3], V2.vector4_u64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorPermute<2, 6, 3, 7>(V1, V2);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vzip1q_f64(V1.val[1], V2.val[1]), vzip2q_f64(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d lo = _mm256_unpacklo_pd(V1, V2);
    const __m256d hi = _mm256_unpackhi_pd(V1, V2);
    return _mm256_permute2f128_pd(lo, hi, 0x31);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorShiftLeft(FXMDVECTOR V1, FXMDVECTOR V2, uint32_t Elements) noexcept
{
    assert(Elements < 4);
    _Analysis_assume_(Elements < 4);
    return XMDVectorPermute(V1, V2, Elements, ((Elements) + 1), ((Elements) + 2), ((Elements) + 3));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorRotateLeft(FXMDVECTOR V, uint32_t Elements) noexcept
{
    assert(Elements < 4);
    _Analysis_assume_(Elements < 4);
    return XMDVectorSwizzle(V, Elements & 3, (Elements + 1) & 3, (Elements + 2) & 3, (Elements + 3) & 3);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorRotateRight(FXMDVECTOR V, uint32_t Elements) noexcept
{
    assert(Elements < 4);
    _Analysis_assume_(Elements < 4);
    return XMDVectorSwizzle(V, (4 - (Elements)) & 3, (5 - (Elements)) & 3, (6 - (Elements)) & 3, (7 - (Elements)) & 3);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorInsert(FXMDVECTOR VD,
    FXMDVECTOR                                          VS,
    uint32_t                                            VSLeftRotateElements,
    uint32_t                                            Select0,
    uint32_t                                            Select1,
    uint32_t                                            Select2,
    uint32_t                                            Select3) noexcept
{
    XMDVECTOR Control = XMDVectorSelectControl(Select0 & 1, Select1 & 1, Select2 & 1, Select3 & 1);
    return XMDVectorSelect(VD, XMDVectorRotateLeft(VS, VSLeftRotateElements), Control);
}

//------------------------------------------------------------------------------
// Comparison operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Control = { { {
        (V1.vector4_f64[0] == V2.vector4_f64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[1] == V2.vector4_f64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[2] == V2.vector4_f64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[3] == V2.vector4_f64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
    } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_eq(V1.val[0], V2.val[0]), wasm_f64x2_eq(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vceqq_f64(V1.val[0], V2.val[0])), vreinterpretq_f64_u64(vceqq_f64(V1.val[1], V2.val[1])) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_cmp_pd(V1, V2, _CMP_EQ_OQ);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorEqualR(uint32_t* pCR, FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    assert(pCR != nullptr);
    const XMDVECTOR result = XMDVectorEqual(V1, V2);
    *pCR                   = MathInternal::comparison_record(result);
    return result;
}

//------------------------------------------------------------------------------
// Treat the components of the vectors as unsigned integers and
// compare individual bits between the two.  This is useful for
// comparing control vectors and result vectors returned from
// other comparison operations.
inline XMDVECTOR XM_CALLCONV XMDVectorEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Control = { { {
        (V1.vector4_u64[0] == V2.vector4_u64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_u64[1] == V2.vector4_u64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_u64[2] == V2.vector4_u64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_u64[3] == V2.vector4_u64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
    } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_i64x2_eq(V1.val[0], V2.val[0]), wasm_i64x2_eq(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vceqq_u64(vreinterpretq_u64_f64(V1.val[0]), vreinterpretq_u64_f64(V2.val[0]))),
        vreinterpretq_f64_u64(vceqq_u64(vreinterpretq_u64_f64(V1.val[1]), vreinterpretq_u64_f64(V2.val[1]))) } };
#elif defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    return _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_castpd_si256(V1), _mm256_castpd_si256(V2)));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low  = _mm_cmpeq_epi64(_mm_castpd_si128(_mm256_castpd256_pd128(V1)), _mm_castpd_si128(_mm256_castpd256_pd128(V2)));
    const __m128i high = _mm_cmpeq_epi64(_mm_castpd_si128(_mm256_extractf128_pd(V1, 1)), _mm_castpd_si128(_mm256_extractf128_pd(V2, 1)));
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_castsi128_pd(low)), _mm_castsi128_pd(high), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorEqualIntR(uint32_t* pCR, FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    assert(pCR != nullptr);
    const XMDVECTOR result = XMDVectorEqualInt(V1, V2);
    *pCR                   = MathInternal::comparison_record(result);
    return result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorNearEqual(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Epsilon) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    double fDeltax = V1.vector4_f64[0] - V2.vector4_f64[0];
    double fDeltay = V1.vector4_f64[1] - V2.vector4_f64[1];
    double fDeltaz = V1.vector4_f64[2] - V2.vector4_f64[2];
    double fDeltaw = V1.vector4_f64[3] - V2.vector4_f64[3];

    fDeltax = fabs(fDeltax);
    fDeltay = fabs(fDeltay);
    fDeltaz = fabs(fDeltaz);
    fDeltaw = fabs(fDeltaw);

    XMDVECTORU64 Control = { { {
        (fDeltax <= Epsilon.vector4_f64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (fDeltay <= Epsilon.vector4_f64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (fDeltaz <= Epsilon.vector4_f64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (fDeltaw <= Epsilon.vector4_f64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
    } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorLessOrEqual(XMDVectorAbs(XMDVectorSubtract(V1, V2)), Epsilon);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t loDelta = vabsq_f64(vsubq_f64(V1.val[0], V2.val[0]));
    const float64x2_t hiDelta = vabsq_f64(vsubq_f64(V1.val[1], V2.val[1]));
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcleq_f64(loDelta, Epsilon.val[0])),
        vreinterpretq_f64_u64(vcleq_f64(hiDelta, Epsilon.val[1])) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d magnitudeMask = _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(0x7FFFFFFFFFFFFFFFULL)));
    const __m256d delta         = _mm256_and_pd(_mm256_sub_pd(V1, V2), magnitudeMask);
    return _mm256_cmp_pd(delta, Epsilon, _CMP_LE_OQ);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorNotEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Control = { { {
        (V1.vector4_f64[0] != V2.vector4_f64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[1] != V2.vector4_f64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[2] != V2.vector4_f64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[3] != V2.vector4_f64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
    } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_ne(V1.val[0], V2.val[0]), wasm_f64x2_ne(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const XMDVECTOR equal = XMDVectorEqual(V1, V2);
    return XMDVectorXorInt(equal, XMDVectorTrueInt());
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_cmp_pd(V1, V2, _CMP_NEQ_UQ);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorNotEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 Control = { { { (V1.vector4_u64[0] != V2.vector4_u64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_u64[1] != V2.vector4_u64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_u64[2] != V2.vector4_u64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_u64[3] != V2.vector4_u64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0 } } };
    return Control.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_i64x2_ne(V1.val[0], V2.val[0]), wasm_i64x2_ne(V1.val[1], V2.val[1]) } };
#else
    return XMDVectorXorInt(XMDVectorEqualInt(V1, V2), XMDVectorTrueInt());
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorGreater(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Control = { { { (V1.vector4_f64[0] > V2.vector4_f64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[1] > V2.vector4_f64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[2] > V2.vector4_f64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[3] > V2.vector4_f64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0 } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_gt(V1.val[0], V2.val[0]), wasm_f64x2_gt(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcgtq_f64(V1.val[0], V2.val[0])), vreinterpretq_f64_u64(vcgtq_f64(V1.val[1], V2.val[1])) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_cmp_pd(V1, V2, _CMP_GT_OQ);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorGreaterR(uint32_t* pCR, FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    assert(pCR != nullptr);
    const XMDVECTOR result = XMDVectorGreater(V1, V2);
    *pCR                   = MathInternal::comparison_record(result);
    return result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorGreaterOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Control = { { { (V1.vector4_f64[0] >= V2.vector4_f64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[1] >= V2.vector4_f64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[2] >= V2.vector4_f64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[3] >= V2.vector4_f64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0 } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_ge(V1.val[0], V2.val[0]), wasm_f64x2_ge(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcgeq_f64(V1.val[0], V2.val[0])), vreinterpretq_f64_u64(vcgeq_f64(V1.val[1], V2.val[1])) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_cmp_pd(V1, V2, _CMP_GE_OQ);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorGreaterOrEqualR(uint32_t* pCR, FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    assert(pCR != nullptr);
    const XMDVECTOR result = XMDVectorGreaterOrEqual(V1, V2);
    *pCR                   = MathInternal::comparison_record(result);
    return result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorLess(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Control = { { { (V1.vector4_f64[0] < V2.vector4_f64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[1] < V2.vector4_f64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[2] < V2.vector4_f64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[3] < V2.vector4_f64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0 } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_lt(V1.val[0], V2.val[0]), wasm_f64x2_lt(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcltq_f64(V1.val[0], V2.val[0])), vreinterpretq_f64_u64(vcltq_f64(V1.val[1], V2.val[1])) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_cmp_pd(V1, V2, _CMP_LT_OQ);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorLessOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Control = { { { (V1.vector4_f64[0] <= V2.vector4_f64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[1] <= V2.vector4_f64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[2] <= V2.vector4_f64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
        (V1.vector4_f64[3] <= V2.vector4_f64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0 } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_le(V1.val[0], V2.val[0]), wasm_f64x2_le(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcleq_f64(V1.val[0], V2.val[0])), vreinterpretq_f64_u64(vcleq_f64(V1.val[1], V2.val[1])) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_cmp_pd(V1, V2, _CMP_LE_OQ);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorInBounds(FXMDVECTOR V, FXMDVECTOR Bounds) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Control
        = { { { (V.vector4_f64[0] <= Bounds.vector4_f64[0] && V.vector4_f64[0] >= -Bounds.vector4_f64[0]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
            (V.vector4_f64[1] <= Bounds.vector4_f64[1] && V.vector4_f64[1] >= -Bounds.vector4_f64[1]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
            (V.vector4_f64[2] <= Bounds.vector4_f64[2] && V.vector4_f64[2] >= -Bounds.vector4_f64[2]) ? 0xFFFFFFFFFFFFFFFFULL : 0,
            (V.vector4_f64[3] <= Bounds.vector4_f64[3] && V.vector4_f64[3] >= -Bounds.vector4_f64[3]) ? 0xFFFFFFFFFFFFFFFFULL : 0 } } };
    return Control.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorLessOrEqual(XMDVectorAbs(V), Bounds);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcleq_f64(vabsq_f64(V.val[0]), Bounds.val[0])),
        vreinterpretq_f64_u64(vcleq_f64(vabsq_f64(V.val[1]), Bounds.val[1])) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d magnitudeMask = _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(0x7FFFFFFFFFFFFFFFULL)));
    const __m256d magnitude     = _mm256_and_pd(V, magnitudeMask);
    return _mm256_cmp_pd(magnitude, Bounds, _CMP_LE_OQ);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDVectorInBoundsR(uint32_t* pCR, FXMDVECTOR V, FXMDVECTOR Bounds) noexcept
{
    assert(pCR != nullptr);
    const XMDVECTOR result = XMDVectorInBounds(V, Bounds);
    *pCR                   = MathInternal::mask_all_full(result) ? XM_CRMASK_CR6BOUNDS : 0;
    return result;
}

//------------------------------------------------------------------------------

#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(push)
#pragma float_control(precise, on)
#endif

inline XMDVECTOR XM_CALLCONV XMDVectorIsNaN(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORU64 Control;
    for (size_t i = 0; i < 4; ++i)
        Control.u[i] = ((V.vector4_u64[i] & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) ? UINT64_MAX : 0;
    return Control.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR magnitude = XMDVectorAbs(V);
    const v128_t    infinity  = wasm_i64x2_splat(0x7FF0000000000000LL);
    return XMDVECTOR{ { wasm_i64x2_gt(magnitude.val[0], infinity), wasm_i64x2_gt(magnitude.val[1], infinity) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const uint64x2_t signless = vreinterpretq_u64_f64(g_XMDAbsMask.v.val[0]);
    const uint64x2_t infinity = vreinterpretq_u64_f64(g_XMDInfinity.v.val[0]);
    const uint64x2_t low      = vandq_u64(vreinterpretq_u64_f64(V.val[0]), signless);
    const uint64x2_t high     = vandq_u64(vreinterpretq_u64_f64(V.val[1]), signless);
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcgtq_u64(low, infinity)), vreinterpretq_f64_u64(vcgtq_u64(high, infinity)) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
    // With finite-math assumptions the compiler can fold an unordered FP compare to false.
    const __m256d magnitude = _mm256_and_pd(V, g_XMDAbsMask);
#if defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    return _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_castpd_si256(magnitude), g_XMDInfinity));
#else
    const __m128i infinity = _mm256_castsi256_si128(g_XMDInfinity);
    const __m128i low      = _mm_cmpgt_epi64(_mm_castpd_si128(_mm256_castpd256_pd128(magnitude)), infinity);
    const __m128i high     = _mm_cmpgt_epi64(_mm_castpd_si128(_mm256_extractf128_pd(magnitude, 1)), infinity);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_castsi128_pd(low)), _mm_castsi128_pd(high), 1);
#endif
#else
    return _mm256_cmp_pd(V, V, _CMP_UNORD_Q);
#endif
#endif
}

#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(pop)
#endif

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorIsInfinite(FXMDVECTOR V) noexcept
{
    return XMDVectorEqualInt(XMDVectorAndInt(V, g_XMDAbsMask.v), g_XMDInfinity.v);
}

//------------------------------------------------------------------------------
// Rounding and clamping operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorMin(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORF64 Result = { { { (V1.vector4_f64[0] < V2.vector4_f64[0]) ? V1.vector4_f64[0] : V2.vector4_f64[0],
        (V1.vector4_f64[1] < V2.vector4_f64[1]) ? V1.vector4_f64[1] : V2.vector4_f64[1],
        (V1.vector4_f64[2] < V2.vector4_f64[2]) ? V1.vector4_f64[2] : V2.vector4_f64[2],
        (V1.vector4_f64[3] < V2.vector4_f64[3]) ? V1.vector4_f64[3] : V2.vector4_f64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_min(V1.val[0], V2.val[0]), wasm_f64x2_min(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vminq_f64(V1.val[0], V2.val[0]), vminq_f64(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_min_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorMax(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORF64 Result = { { { (V1.vector4_f64[0] > V2.vector4_f64[0]) ? V1.vector4_f64[0] : V2.vector4_f64[0],
        (V1.vector4_f64[1] > V2.vector4_f64[1]) ? V1.vector4_f64[1] : V2.vector4_f64[1],
        (V1.vector4_f64[2] > V2.vector4_f64[2]) ? V1.vector4_f64[2] : V2.vector4_f64[2],
        (V1.vector4_f64[3] > V2.vector4_f64[3]) ? V1.vector4_f64[3] : V2.vector4_f64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_max(V1.val[0], V2.val[0]), wasm_f64x2_max(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vmaxq_f64(V1.val[0], V2.val[0]), vmaxq_f64(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_max_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------

namespace MathInternal
{
    // Round to nearest (even) a.k.a. banker's rounding
    inline double round_to_nearest(double x) noexcept
    {
        double i = floor(x);
        x -= i;
        if (x < 0.5)
            return i;
        if (x > 0.5)
            return i + 1.0;

        double int_part;
        (void)modf(i / 2.0, &int_part);
        if ((2.0 * int_part) == i)
        {
            return i;
        }

        return i + 1.0;
    }
} // namespace MathInternal

//------------------------------------------------------------------------------

#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(push)
#pragma float_control(precise, on)
#endif

inline XMDVECTOR XM_CALLCONV XMDVectorRound(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORF64 Result = { { { MathInternal::round_to_nearest(V.vector4_f64[0]),
        MathInternal::round_to_nearest(V.vector4_f64[1]),
        MathInternal::round_to_nearest(V.vector4_f64[2]),
        MathInternal::round_to_nearest(V.vector4_f64[3]) } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_nearest(V.val[0]), wasm_f64x2_nearest(V.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vrndnq_f64(V.val[0]), vrndnq_f64(V.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_round_pd(V, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#endif
}

#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(pop)
#endif

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorTruncate(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR Result;
    uint32_t  i;

    // Avoid C4701
    Result.vector4_f64[0] = 0.0;

    for (i = 0; i < 4; i++)
    {
        if (isnan(V.vector4_f64[i]))
        {
            Result.vector4_u64[i] = 0x7FF8000000000000ULL;
        }
        else if (fabs(V.vector4_f64[i]) < 4503599627370496.0)
        {
            Result.vector4_f64[i] = static_cast<double>(static_cast<int64_t>(V.vector4_f64[i]));
        }
        else
        {
            Result.vector4_f64[i] = V.vector4_f64[i];
        }
    }
    return Result;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_trunc(V.val[0]), wasm_f64x2_trunc(V.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vrndq_f64(V.val[0]), vrndq_f64(V.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_round_pd(V, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorFloor(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { floor(V.vector4_f64[0]), floor(V.vector4_f64[1]), floor(V.vector4_f64[2]), floor(V.vector4_f64[3]) } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_floor(V.val[0]), wasm_f64x2_floor(V.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vrndmq_f64(V.val[0]), vrndmq_f64(V.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_round_pd(V, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorCeiling(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { ceil(V.vector4_f64[0]), ceil(V.vector4_f64[1]), ceil(V.vector4_f64[2]), ceil(V.vector4_f64[3]) } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_ceil(V.val[0]), wasm_f64x2_ceil(V.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vrndpq_f64(V.val[0]), vrndpq_f64(V.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_round_pd(V, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorClamp(FXMDVECTOR V, FXMDVECTOR Min, FXMDVECTOR Max) noexcept
{
    assert(XMDVector4LessOrEqual(Min, Max));

    XMDVECTOR Result;
    Result = XMDVectorMax(Min, V);
    Result = XMDVectorMin(Max, Result);
    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorSaturate(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR Zero = XMDVectorZero();

    return XMDVectorClamp(V, Zero, XMDVectorReplicate(1.0));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t Zero = vdupq_n_f64(0.0);
    const float64x2_t One  = vdupq_n_f64(1.0);
    return XMDVECTOR{ { vminq_f64(vmaxq_f64(V.val[0], Zero), One), vminq_f64(vmaxq_f64(V.val[1], Zero), One) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_min_pd(_mm256_max_pd(V, g_XMDZero), g_XMDOne);
#endif
}

//------------------------------------------------------------------------------
// Bitwise logical operations
//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorAndInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Result = { { { V1.vector4_u64[0] & V2.vector4_u64[0],
        V1.vector4_u64[1] & V2.vector4_u64[1],
        V1.vector4_u64[2] & V2.vector4_u64[2],
        V1.vector4_u64[3] & V2.vector4_u64[3] } } };
    return Result;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_and(V1.val[0], V2.val[0]), wasm_v128_and(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(V1.val[0]), vreinterpretq_u64_f64(V2.val[0]))),
        vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(V1.val[1]), vreinterpretq_u64_f64(V2.val[1]))) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_and_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorAndCInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Result = { { { V1.vector4_u64[0] & ~V2.vector4_u64[0],
        V1.vector4_u64[1] & ~V2.vector4_u64[1],
        V1.vector4_u64[2] & ~V2.vector4_u64[2],
        V1.vector4_u64[3] & ~V2.vector4_u64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_andnot(V1.val[0], V2.val[0]), wasm_v128_andnot(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(V1.val[0]), vreinterpretq_u64_f64(V2.val[0]))),
        vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(V1.val[1]), vreinterpretq_u64_f64(V2.val[1]))) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_andnot_pd(V2, V1);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorOrInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Result = { { { V1.vector4_u64[0] | V2.vector4_u64[0],
        V1.vector4_u64[1] | V2.vector4_u64[1],
        V1.vector4_u64[2] | V2.vector4_u64[2],
        V1.vector4_u64[3] | V2.vector4_u64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_or(V1.val[0], V2.val[0]), wasm_v128_or(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(V1.val[0]), vreinterpretq_u64_f64(V2.val[0]))),
        vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(V1.val[1]), vreinterpretq_u64_f64(V2.val[1]))) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_or_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorNorInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    return XMDVectorAndCInt(XMDVectorTrueInt(), XMDVectorOrInt(V1, V2));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorXorInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORU64 Result = { { { V1.vector4_u64[0] ^ V2.vector4_u64[0],
        V1.vector4_u64[1] ^ V2.vector4_u64[1],
        V1.vector4_u64[2] ^ V2.vector4_u64[2],
        V1.vector4_u64[3] ^ V2.vector4_u64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_xor(V1.val[0], V2.val[0]), wasm_v128_xor(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(V1.val[0]), vreinterpretq_u64_f64(V2.val[0]))),
        vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(V1.val[1]), vreinterpretq_u64_f64(V2.val[1]))) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_xor_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------
// Computation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorNegate(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORF64 Result = { { { -V.vector4_f64[0], -V.vector4_f64[1], -V.vector4_f64[2], -V.vector4_f64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_neg(V.val[0]), wasm_f64x2_neg(V.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vnegq_f64(V.val[0]), vnegq_f64(V.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d sign = _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(0x8000000000000000ULL)));
    return _mm256_xor_pd(V, sign);
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorAdd(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORF64 Result = { { { V1.vector4_f64[0] + V2.vector4_f64[0],
        V1.vector4_f64[1] + V2.vector4_f64[1],
        V1.vector4_f64[2] + V2.vector4_f64[2],
        V1.vector4_f64[3] + V2.vector4_f64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_add(V1.val[0], V2.val[0]), wasm_f64x2_add(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vaddq_f64(V1.val[0], V2.val[0]), vaddq_f64(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_add_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorSum(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result;
    Result.f[0] = Result.f[1] = Result.f[2] = Result.f[3] = V.vector4_f64[0] + V.vector4_f64[1] + V.vector4_f64[2] + V.vector4_f64[3];
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const v128_t xz    = wasm_i64x2_shuffle(V.val[0], V.val[1], 0, 2);
    const v128_t yw    = wasm_i64x2_shuffle(V.val[0], V.val[1], 1, 3);
    const v128_t pairs = wasm_f64x2_add(xz, yw);
    const v128_t sum   = wasm_f64x2_add(pairs, wasm_i64x2_shuffle(pairs, pairs, 1, 0));
    return XMDVECTOR{ { sum, sum } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t partial = vpaddq_f64(V.val[0], V.val[1]);
    const float64x2_t sum     = vpaddq_f64(partial, partial);
    return XMDVECTOR{ { sum, sum } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d pairs = _mm256_hadd_pd(V, V);
    const __m128d sum   = _mm_add_pd(_mm256_castpd256_pd128(pairs), _mm256_extractf128_pd(pairs, 1));
    return MathInternal::replicate_m128d_to_m256d(sum);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorAddAngles(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    const XMDVECTOR Zero = XMDVectorZero();

    // Add the given angles together.  If the range of V1 is such
    // that -Pi <= V1 < Pi and the range of V2 is such that
    // -2Pi <= V2 <= 2Pi, then the range of the resulting angle
    // will be -Pi <= Result < Pi.
    XMDVECTOR Result = XMDVectorAdd(V1, V2);

    XMDVECTOR Mask   = XMDVectorLess(Result, g_XMDNegativePi.v);
    XMDVECTOR Offset = XMDVectorSelect(Zero, g_XMDTwoPi.v, Mask);

    Mask   = XMDVectorGreaterOrEqual(Result, g_XMDPi.v);
    Offset = XMDVectorSelect(Offset, g_XMDNegativeTwoPi.v, Mask);

    Result = XMDVectorAdd(Result, Offset);

    return Result;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorSubtract(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORF64 Result = { { { V1.vector4_f64[0] - V2.vector4_f64[0],
        V1.vector4_f64[1] - V2.vector4_f64[1],
        V1.vector4_f64[2] - V2.vector4_f64[2],
        V1.vector4_f64[3] - V2.vector4_f64[3] } } };
    return Result.v;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_sub(V1.val[0], V2.val[0]), wasm_f64x2_sub(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vsubq_f64(V1.val[0], V2.val[0]), vsubq_f64(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_sub_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorSubtractAngles(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    const XMDVECTOR Zero = XMDVectorZero();

    // Subtract the given angles.  If the range of V1 is such
    // that -Pi <= V1 < Pi and the range of V2 is such that
    // -2Pi <= V2 <= 2Pi, then the range of the resulting angle
    // will be -Pi <= Result < Pi.
    XMDVECTOR Result = XMDVectorSubtract(V1, V2);

    XMDVECTOR Mask   = XMDVectorLess(Result, g_XMDNegativePi.v);
    XMDVECTOR Offset = XMDVectorSelect(Zero, g_XMDTwoPi.v, Mask);

    Mask   = XMDVectorGreaterOrEqual(Result, g_XMDPi.v);
    Offset = XMDVectorSelect(Offset, g_XMDNegativeTwoPi.v, Mask);

    Result = XMDVectorAdd(Result, Offset);

    return Result;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorMultiply(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { V1.vector4_f64[0] * V2.vector4_f64[0],
        V1.vector4_f64[1] * V2.vector4_f64[1],
        V1.vector4_f64[2] * V2.vector4_f64[2],
        V1.vector4_f64[3] * V2.vector4_f64[3] } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_mul(V1.val[0], V2.val[0]), wasm_f64x2_mul(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vmulq_f64(V1.val[0], V2.val[0]), vmulq_f64(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_mul_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorMultiplyAdd(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR V3) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { V1.vector4_f64[0] * V2.vector4_f64[0] + V3.vector4_f64[0],
        V1.vector4_f64[1] * V2.vector4_f64[1] + V3.vector4_f64[1],
        V1.vector4_f64[2] * V2.vector4_f64[2] + V3.vector4_f64[2],
        V1.vector4_f64[3] * V2.vector4_f64[3] + V3.vector4_f64[3] } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorAdd(XMDVectorMultiply(V1, V2), V3);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vfmaq_f64(V3.val[0], V1.val[0], V2.val[0]), vfmaq_f64(V3.val[1], V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return XM256_FMADD_PD(V1, V2, V3);
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorDivide(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { V1.vector4_f64[0] / V2.vector4_f64[0],
        V1.vector4_f64[1] / V2.vector4_f64[1],
        V1.vector4_f64[2] / V2.vector4_f64[2],
        V1.vector4_f64[3] / V2.vector4_f64[3] } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_div(V1.val[0], V2.val[0]), wasm_f64x2_div(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vdivq_f64(V1.val[0], V2.val[0]), vdivq_f64(V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_div_pd(V1, V2);
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorNegativeMultiplySubtract(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR V3) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { V3.vector4_f64[0] - (V1.vector4_f64[0] * V2.vector4_f64[0]),
        V3.vector4_f64[1] - (V1.vector4_f64[1] * V2.vector4_f64[1]),
        V3.vector4_f64[2] - (V1.vector4_f64[2] * V2.vector4_f64[2]),
        V3.vector4_f64[3] - (V1.vector4_f64[3] * V2.vector4_f64[3]) } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorSubtract(V3, XMDVectorMultiply(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vfmsq_f64(V3.val[0], V1.val[0], V2.val[0]), vfmsq_f64(V3.val[1], V1.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return XM256_FNMADD_PD(V1, V2, V3);
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVectorScale(FXMDVECTOR V, double ScaleFactor) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { V.vector4_f64[0] * ScaleFactor,
        V.vector4_f64[1] * ScaleFactor,
        V.vector4_f64[2] * ScaleFactor,
        V.vector4_f64[3] * ScaleFactor } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorMultiply(V, XMDVectorReplicate(ScaleFactor));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vmulq_n_f64(V.val[0], ScaleFactor), vmulq_n_f64(V.val[1], ScaleFactor) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vResult = _mm256_set1_pd(ScaleFactor);
    return _mm256_mul_pd(vResult, V);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorReciprocalEst(FXMDVECTOR V) noexcept
{
    // Double estimates use the full-precision operation on every backend.
    return XMDVectorReciprocal(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorReciprocal(FXMDVECTOR V) noexcept
{
    return XMDVectorDivide(XMDVectorReplicate(1.0), V);
}

//------------------------------------------------------------------------------
// Return the full-precision square root (the double Est contract).
inline XMDVECTOR XM_CALLCONV XMDVectorSqrtEst(FXMDVECTOR V) noexcept
{
    // Double estimates use the full-precision operation on every backend.
    return XMDVectorSqrt(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorSqrt(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { sqrt(V.vector4_f64[0]), sqrt(V.vector4_f64[1]), sqrt(V.vector4_f64[2]), sqrt(V.vector4_f64[3]) } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_sqrt(V.val[0]), wasm_f64x2_sqrt(V.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vsqrtq_f64(V.val[0]), vsqrtq_f64(V.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_sqrt_pd(V);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorReciprocalSqrtEst(FXMDVECTOR V) noexcept
{
    // Double estimates use the full-precision operation on every backend.
    return XMDVectorReciprocalSqrt(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorReciprocalSqrt(FXMDVECTOR V) noexcept
{
    return XMDVectorDivide(XMDVectorReplicate(1.0), XMDVectorSqrt(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorExp2(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_exp2_pd(V);
#else
    return XMDVectorSet(exp2(XMDVectorGetX(V)), exp2(XMDVectorGetY(V)), exp2(XMDVectorGetZ(V)), exp2(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorExp10(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_exp10_pd(V);
#else
    return XMDVectorSet(pow(10.0, XMDVectorGetX(V)), pow(10.0, XMDVectorGetY(V)), pow(10.0, XMDVectorGetZ(V)), pow(10.0, XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorExpE(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_exp_pd(V);
#else
    return XMDVectorSet(exp(XMDVectorGetX(V)), exp(XMDVectorGetY(V)), exp(XMDVectorGetZ(V)), exp(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorExp(FXMDVECTOR V) noexcept
{
    return XMDVectorExp2(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorLog2(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_log2_pd(V);
#else
    return XMDVectorSet(log2(XMDVectorGetX(V)), log2(XMDVectorGetY(V)), log2(XMDVectorGetZ(V)), log2(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorLog10(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_log10_pd(V);
#else
    return XMDVectorSet(log10(XMDVectorGetX(V)), log10(XMDVectorGetY(V)), log10(XMDVectorGetZ(V)), log10(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorLogE(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_log_pd(V);
#else
    return XMDVectorSet(log(XMDVectorGetX(V)), log(XMDVectorGetY(V)), log(XMDVectorGetZ(V)), log(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorLog(FXMDVECTOR V) noexcept
{
    return XMDVectorLog2(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorPow(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_pow_pd(V1, V2);
#else
    return XMDVectorSet(pow(XMDVectorGetX(V1), XMDVectorGetX(V2)),
        pow(XMDVectorGetY(V1), XMDVectorGetY(V2)),
        pow(XMDVectorGetZ(V1), XMDVectorGetZ(V2)),
        pow(XMDVectorGetW(V1), XMDVectorGetW(V2)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorAbs(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 vResult = { { { fabs(V.vector4_f64[0]), fabs(V.vector4_f64[1]), fabs(V.vector4_f64[2]), fabs(V.vector4_f64[3]) } } };
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_f64x2_abs(V.val[0]), wasm_f64x2_abs(V.val[1]) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vabsq_f64(V.val[0]), vabsq_f64(V.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    constexpr uint64_t magnitudeMask = 0x7FFFFFFFFFFFFFFFULL;
    const __m256d      mask          = _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(magnitudeMask)));
    return _mm256_and_pd(V, mask);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorMod(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    // V1 % V2 = V1 - V2 * truncate(V1 / V2)

#if defined(_XM_DOUBLE_NO_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)

    XMDVECTOR Quotient = XMDVectorDivide(V1, V2);
    Quotient           = XMDVectorTruncate(Quotient);
    XMDVECTOR Result   = XMDVectorNegativeMultiplySubtract(V2, Quotient, V1);
    return Result;

#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vResult = XMDVectorDivide(V1, V2);
    vResult           = XMDVectorTruncate(vResult);
    return XMDVECTOR{ { vfmsq_f64(V1.val[0], vResult.val[0], V2.val[0]), vfmsq_f64(V1.val[1], vResult.val[1], V2.val[1]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vResult = _mm256_div_pd(V1, V2);
    vResult           = XMDVectorTruncate(vResult);
    return XM256_FNMADD_PD(vResult, V2, V1);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorModAngles(FXMDVECTOR Angles) noexcept
{
    XMDVECTOR V;
    XMDVECTOR Result;

    // Modulo the range of the given angles such that -XMD_PI <= Angles < XMD_PI
    V      = XMDVectorMultiply(Angles, g_XMDReciprocalTwoPi.v);
    V      = XMDVectorRound(V);
    Result = XMDVectorNegativeMultiplySubtract(g_XMDTwoPi.v, V, Angles);
    return Result;
}

//------------------------------------------------------------------------------

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_AVX_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_) \
    || defined(_M_IX86)
namespace MathInternal
{
    // Reduce directly against pi/2, then evaluate minimax kernels on [-pi/4, pi/4].
    // The leading two parts have 33 significant bits, so their products with the
    // integer quadrant are exact within this bound even without FMA. Larger and
    // non-finite arguments use the scalar trigonometric functions per lane.
    constexpr double sin_cos_limit = 524288.0;

    // Three-part Cody-Waite constants for the pi/2-quadrant reduction
    // Polynomial and range-reduction constants from fdlibm's k_sin.c,
    // k_cos.c and e_rem_pio2.c: https://netlib.org/fdlibm/
    // Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
    //
    // Developed at SunSoft, a Sun Microsystems, Inc. business.
    // Permission to use, copy, modify, and distribute this
    // software is freely granted, provided that this notice
    // is preserved.
    //
    constexpr double two_over_pi = 6.36619772367581382433e-01;
    constexpr double half_pi_hi  = 1.57079632673412561417e+00;
    constexpr double half_pi_mid = 6.07710050630396597660e-11;
    constexpr double half_pi_lo  = 2.02226624879595063154e-21;

#if defined(_M_IX86)
    // The 32-bit Windows CRT loses argument-reduction precision, even at pi/2.
    // Return the nearest quadrant modulo four and a remainder in [-pi/4, pi/4].
    inline unsigned ReduceTrigArgument(double value, double& reduced) noexcept
    {
        const double magnitude = fabs(value);
        uint64_t     bits;
        memcpy(&bits, &value, sizeof(bits));
        const unsigned biasedExponent = static_cast<unsigned>(bits >> 52) & 0x7FF;
        if (magnitude <= XMD_PIDIV4 || biasedExponent == 0x7FF)
        {
            reduced = value;
            return 0;
        }
        if (magnitude <= sin_cos_limit)
        {
            const int n = static_cast<int>(value * two_over_pi + (value < 0 ? -0.5 : 0.5));
            reduced     = ((value - n * half_pi_hi) - n * half_pi_mid) - n * half_pi_lo;
            return static_cast<unsigned>(n) & 3;
        }

        // Little-endian words of floor(2^1280 * 2/pi). Even at DBL_MAX the
        // truncation error in the quotient is less than 2^-256.
        static const uint32_t twoOverPi[] = { 0x9AF4361Du,
            0xF0CFBC20u,
            0xFC7B6BABu,
            0x56033046u,
            0x1F8D5D08u,
            0x6BFB5FB1u,
            0x8A5292EAu,
            0x3D0739F7u,
            0xEBE5F17Bu,
            0x7527BAC7u,
            0x9E5FEA2Du,
            0x4F463F66u,
            0x27CB09B7u,
            0x6D367ECFu,
            0x5A0A6D1Fu,
            0xEF2F118Bu,
            0xDE05980Fu,
            0x1FF897FFu,
            0xBDF9283Bu,
            0x9C845F8Bu,
            0x835339F4u,
            0x3991D639u,
            0xB45F7E41u,
            0xE99C7026u,
            0x2EBB4484u,
            0xE88235F5u,
            0xB129A73Eu,
            0xFE1DEB1Cu,
            0x09D1921Cu,
            0x06492EEAu,
            0x424DD2E0u,
            0xB7246E3Au,
            0xDEBBC561u,
            0xFE5163ABu,
            0x3C439041u,
            0xDB629599u,
            0xF534DDC0u,
            0xFC2757D1u,
            0x4E441529u,
            0xA2F9836Eu };
        uint64_t              mantissa    = (bits & 0x000FFFFFFFFFFFFFULL) | (1ULL << 52);
        uint32_t              product[43] = {}; // 40 words times two words, plus a zero word for extraction
        for (size_t j = 0; j < 2; ++j, mantissa >>= 32)
        {
            uint64_t carry = 0;
            for (size_t i = 0; i < 40; ++i)
            {
                carry += uint64_t(twoOverPi[i]) * static_cast<uint32_t>(mantissa) + product[i + j];
                product[i + j] = static_cast<uint32_t>(carry);
                carry >>= 32;
            }
            product[40 + j] = static_cast<uint32_t>(carry);
        }

        const unsigned shift = 1280 + 52 + 1023 - biasedExponent;
        const unsigned word = shift / 32, bit = shift % 32;
        const uint64_t integerWords = (uint64_t(product[word + 1]) << 32) | product[word];
        unsigned       quadrant     = static_cast<unsigned>(integerWords >> bit) & 3;
        const bool     roundUp      = ((product[(shift - 1) / 32] >> ((shift - 1) % 32)) & 1) != 0;
        if (roundUp)
        {
            ++quadrant;
            // Take the fractional distance to the next integer before rounding to double.
            uint64_t carry = 1;
            for (unsigned i = 0; i <= word; ++i)
            {
                carry += static_cast<uint64_t>(product[i] ^ UINT32_MAX);
                product[i] = static_cast<uint32_t>(carry);
                carry >>= 32;
            }
        }
        product[word] &= (1u << bit) - 1;
        double fraction = 0;
        for (unsigned i = 0; i <= word; ++i)
            fraction = fraction * (1.0 / 4294967296.0) + product[i];
        reduced = ldexp(fraction, -static_cast<int>(bit)) * XMD_PIDIV2;
        if (roundUp)
            reduced = -reduced;
        if (value < 0)
        {
            reduced  = -reduced;
            quadrant = 0u - quadrant;
        }
        return quadrant & 3;
    }
#endif

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_AVX_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    // 13-degree minimax approximation coefficients for sin on [-pi/4, pi/4]
    constexpr double sin_c1 = -1.66666666666666324348e-01;
    constexpr double sin_c2 = 8.33333333332248946124e-03;
    constexpr double sin_c3 = -1.98412698298579493134e-04;
    constexpr double sin_c4 = 2.75573137070700676789e-06;
    constexpr double sin_c5 = -2.50507602534068634195e-08;
    constexpr double sin_c6 = 1.58969099521155010221e-10;

    // 14-degree minimax approximation coefficients for cos on [-pi/4, pi/4]
    constexpr double cos_c1 = 4.16666666666666019037e-02;
    constexpr double cos_c2 = -1.38888888888741095749e-03;
    constexpr double cos_c3 = 2.48015872894767294178e-05;
    constexpr double cos_c4 = -2.75573143513906633035e-07;
    constexpr double cos_c5 = 2.08757232129817482790e-09;
    constexpr double cos_c6 = -1.13596475577881948265e-11;

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    inline void XM_CALLCONV sin_cos_neon_f64x2(float64x2_t x, float64x2_t* sinResult, float64x2_t* cosResult) noexcept
    {
        float64x2_t n = vrndnq_f64(vmulq_n_f64(x, two_over_pi));
        float64x2_t t = vfmsq_f64(x, n, vdupq_n_f64(half_pi_hi));
        t             = vfmsq_f64(t, n, vdupq_n_f64(half_pi_mid));
        t             = vfmsq_f64(t, n, vdupq_n_f64(half_pi_lo));

        const float64x2_t z    = vmulq_f64(t, t);
        float64x2_t       p    = vfmaq_f64(vdupq_n_f64(sin_c5), z, vdupq_n_f64(sin_c6));
        p                      = vfmaq_f64(vdupq_n_f64(sin_c4), z, p);
        p                      = vfmaq_f64(vdupq_n_f64(sin_c3), z, p);
        p                      = vfmaq_f64(vdupq_n_f64(sin_c2), z, p);
        p                      = vfmaq_f64(vdupq_n_f64(sin_c1), z, p);
        const float64x2_t sinT = vfmaq_f64(t, vmulq_f64(t, z), p);

        float64x2_t q    = vfmaq_f64(vdupq_n_f64(cos_c5), z, vdupq_n_f64(cos_c6));
        q                = vfmaq_f64(vdupq_n_f64(cos_c4), z, q);
        q                = vfmaq_f64(vdupq_n_f64(cos_c3), z, q);
        q                = vfmaq_f64(vdupq_n_f64(cos_c2), z, q);
        q                = vfmaq_f64(vdupq_n_f64(cos_c1), z, q);
        float64x2_t cosT = vfmaq_f64(vdupq_n_f64(1.0), z, vdupq_n_f64(-0.5));
        cosT             = vfmaq_f64(cosT, vmulq_f64(z, z), q);

        const uint64x2_t quadrant  = vreinterpretq_u64_s64(vcvtq_s64_f64(n));
        const uint64x2_t oddMask   = vtstq_u64(quadrant, vdupq_n_u64(1));
        const uint64x2_t negateSin = vshlq_n_u64(quadrant, 62);
        const uint64x2_t negateCos = vshlq_n_u64(vaddq_u64(quadrant, vdupq_n_u64(1)), 62);
        const uint64x2_t signBit   = vdupq_n_u64(0x8000000000000000ULL);

        const float64x2_t sinBase = vbslq_f64(oddMask, cosT, sinT);
        const float64x2_t cosBase = vbslq_f64(oddMask, sinT, cosT);
        *sinResult                = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sinBase), vandq_u64(negateSin, signBit)));
        *cosResult                = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cosBase), vandq_u64(negateCos, signBit)));
    }
#endif

    // Quadrant selection needs both polynomials, but the scalar fallback should
    // evaluate only the outputs requested by the caller.
    template<bool ComputeSin, bool ComputeCos>
    inline void XM_CALLCONV sin_cos_f64x4(XMDVECTOR* sinResult, XMDVECTOR* cosResult, FXMDVECTOR V) noexcept
    {
        const XMDVECTOR input   = V;
        const XMDVECTOR inRange = XMDVectorLessOrEqual(XMDVectorAbs(input), XMDVectorReplicate(sin_cos_limit));
        // Keep exceptional lanes out of the polynomial and integer conversion.
        const XMDVECTOR x = XMDVectorSelect(XMDVectorZero(), input, inRange);
#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
        float64x2_t sinLow;
        float64x2_t cosLow;
        float64x2_t sinHigh;
        float64x2_t cosHigh;
        sin_cos_neon_f64x2(x.val[0], &sinLow, &cosLow);
        sin_cos_neon_f64x2(x.val[1], &sinHigh, &cosHigh);
        if (ComputeSin)
            *sinResult = XMDVECTOR{ { sinLow, sinHigh } };
        if (ComputeCos)
            *cosResult = XMDVECTOR{ { cosLow, cosHigh } };
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
        const XMDVECTOR n = XMDVectorRound(XMDVectorScale(x, two_over_pi));
        XMDVECTOR       t = XMDVectorNegativeMultiplySubtract(n, XMDVectorReplicate(half_pi_hi), x);
        t                 = XMDVectorNegativeMultiplySubtract(n, XMDVectorReplicate(half_pi_mid), t);
        t                 = XMDVectorNegativeMultiplySubtract(n, XMDVectorReplicate(half_pi_lo), t);

        const XMDVECTOR z    = XMDVectorMultiply(t, t);
        XMDVECTOR       p    = XMDVectorMultiplyAdd(z, XMDVectorReplicate(sin_c6), XMDVectorReplicate(sin_c5));
        p                    = XMDVectorMultiplyAdd(z, p, XMDVectorReplicate(sin_c4));
        p                    = XMDVectorMultiplyAdd(z, p, XMDVectorReplicate(sin_c3));
        p                    = XMDVectorMultiplyAdd(z, p, XMDVectorReplicate(sin_c2));
        p                    = XMDVectorMultiplyAdd(z, p, XMDVectorReplicate(sin_c1));
        const XMDVECTOR sinT = XMDVectorMultiplyAdd(XMDVectorMultiply(t, z), p, t);

        XMDVECTOR q    = XMDVectorMultiplyAdd(z, XMDVectorReplicate(cos_c6), XMDVectorReplicate(cos_c5));
        q              = XMDVectorMultiplyAdd(z, q, XMDVectorReplicate(cos_c4));
        q              = XMDVectorMultiplyAdd(z, q, XMDVectorReplicate(cos_c3));
        q              = XMDVectorMultiplyAdd(z, q, XMDVectorReplicate(cos_c2));
        q              = XMDVectorMultiplyAdd(z, q, XMDVectorReplicate(cos_c1));
        XMDVECTOR cosT = XMDVectorMultiplyAdd(z, XMDVectorReplicate(-0.5), XMDVectorSplatOne());
        cosT           = XMDVectorMultiplyAdd(XMDVectorMultiply(z, z), q, cosT);

        for (size_t i = 0; i < 2; ++i)
        {
            // The range check bounds each quadrant to a signed 32-bit integer.
            const v128_t quadrant = wasm_i64x2_extend_low_i32x4(wasm_i32x4_trunc_sat_f64x2_zero(n.val[i]));
            const v128_t one      = wasm_i64x2_splat(1);
            const v128_t odd      = wasm_i64x2_neg(wasm_v128_and(quadrant, one));
            const v128_t sign     = wasm_u64x2_splat(0x8000000000000000ULL);
            if (ComputeSin)
            {
                const v128_t value = wasm_v128_bitselect(cosT.val[i], sinT.val[i], odd);
                sinResult->val[i]  = wasm_v128_xor(value, wasm_v128_and(wasm_i64x2_shl(quadrant, 62), sign));
            }
            if (ComputeCos)
            {
                const v128_t value = wasm_v128_bitselect(sinT.val[i], cosT.val[i], odd);
                const v128_t next  = wasm_i64x2_add(quadrant, one);
                cosResult->val[i]  = wasm_v128_xor(value, wasm_v128_and(wasm_i64x2_shl(next, 62), sign));
            }
        }
#else // _XM_DOUBLE_AVX_INTRINSICS_
        const __m256d n = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(two_over_pi)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256d       t = XM256_FNMADD_PD(n, _mm256_set1_pd(half_pi_hi), x);
        t               = XM256_FNMADD_PD(n, _mm256_set1_pd(half_pi_mid), t);
        t               = XM256_FNMADD_PD(n, _mm256_set1_pd(half_pi_lo), t);

        const __m256d z    = _mm256_mul_pd(t, t);
        __m256d       p    = XM256_FMADD_PD(z, _mm256_set1_pd(sin_c6), _mm256_set1_pd(sin_c5));
        p                  = XM256_FMADD_PD(z, p, _mm256_set1_pd(sin_c4));
        p                  = XM256_FMADD_PD(z, p, _mm256_set1_pd(sin_c3));
        p                  = XM256_FMADD_PD(z, p, _mm256_set1_pd(sin_c2));
        p                  = XM256_FMADD_PD(z, p, _mm256_set1_pd(sin_c1));
        const __m256d sinT = XM256_FMADD_PD(_mm256_mul_pd(t, z), p, t);

        __m256d q    = XM256_FMADD_PD(z, _mm256_set1_pd(cos_c6), _mm256_set1_pd(cos_c5));
        q            = XM256_FMADD_PD(z, q, _mm256_set1_pd(cos_c4));
        q            = XM256_FMADD_PD(z, q, _mm256_set1_pd(cos_c3));
        q            = XM256_FMADD_PD(z, q, _mm256_set1_pd(cos_c2));
        q            = XM256_FMADD_PD(z, q, _mm256_set1_pd(cos_c1));
        __m256d cosT = XM256_FMADD_PD(z, _mm256_set1_pd(-0.5), _mm256_set1_pd(1.0));
        cosT         = XM256_FMADD_PD(_mm256_mul_pd(z, z), q, cosT);

        const __m128i quadrant = _mm256_cvttpd_epi32(n);
#if defined(_XM_DOUBLE_AVX2_INTRINSICS_)
        const __m256i wideQuadrant = _mm256_cvtepi32_epi64(quadrant);
        const __m256d oddMask      = _mm256_castsi256_pd(_mm256_slli_epi64(wideQuadrant, 63));
        const __m256d negateSin    = _mm256_castsi256_pd(_mm256_slli_epi64(wideQuadrant, 62));
        const __m256d negateCos    = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(wideQuadrant, _mm256_set1_epi64x(1)), 62));
#else
        // Move the quadrant's low two bits into blend/sign masks using AVX1.
        const __m256d oddMask   = _mm256_cvtepi32_pd(_mm_slli_epi32(quadrant, 31));
        const __m256d negateSin = _mm256_cvtepi32_pd(_mm_slli_epi32(quadrant, 30));
        const __m256d negateCos = _mm256_cvtepi32_pd(_mm_slli_epi32(_mm_add_epi32(quadrant, _mm_set1_epi32(1)), 30));
#endif

        const __m256d sinBase = _mm256_blendv_pd(sinT, cosT, oddMask);
        const __m256d cosBase = _mm256_blendv_pd(cosT, sinT, oddMask);
        if (ComputeSin)
            *sinResult = _mm256_xor_pd(sinBase, _mm256_and_pd(negateSin, g_XMDNegativeZero));
        if (ComputeCos)
            *cosResult = _mm256_xor_pd(cosBase, _mm256_and_pd(negateCos, g_XMDNegativeZero));
#endif
        // Arithmetic reduction can turn -0 into +0; sine preserves the input sign.
        if (ComputeSin)
            *sinResult = XMDVectorSelect(*sinResult, input, XMDVectorEqual(input, XMDVectorZero()));
        if (!mask_all_full(inRange))
        {
            for (size_t lane = 0; lane < 4; ++lane)
            {
                if (XMDVectorGetIntByIndex(inRange, lane) == 0)
                {
                    const double angle = XMDVectorGetByIndex(input, lane);
                    if (ComputeSin && ComputeCos)
                    {
                        double sine, cosine;
                        XMDScalarSinCos(&sine, &cosine, angle);
                        *sinResult = XMDVectorSetByIndex(*sinResult, sine, lane);
                        *cosResult = XMDVectorSetByIndex(*cosResult, cosine, lane);
                    }
                    else if (ComputeSin)
                        *sinResult = XMDVectorSetByIndex(*sinResult, XMDScalarSin(angle), lane);
                    else
                        *cosResult = XMDVectorSetByIndex(*cosResult, XMDScalarCos(angle), lane);
                }
            }
        }
    }
#endif // SIMD sin/cos kernel
} // namespace MathInternal
#endif

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorSin(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_sin_pd(V);
#elif defined(_XM_DOUBLE_NO_INTRINSICS_)
    return XMDVectorSet(XMDScalarSin(XMDVectorGetX(V)),
        XMDScalarSin(XMDVectorGetY(V)),
        XMDScalarSin(XMDVectorGetZ(V)),
        XMDScalarSin(XMDVectorGetW(V)));
#else
    XMDVECTOR Sin;
    MathInternal::sin_cos_f64x4<true, false>(&Sin, nullptr, V);
    return Sin;
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorCos(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_cos_pd(V);
#elif defined(_XM_DOUBLE_NO_INTRINSICS_)
    return XMDVectorSet(XMDScalarCos(XMDVectorGetX(V)),
        XMDScalarCos(XMDVectorGetY(V)),
        XMDScalarCos(XMDVectorGetZ(V)),
        XMDScalarCos(XMDVectorGetW(V)));
#else
    XMDVECTOR Cos;
    MathInternal::sin_cos_f64x4<false, true>(nullptr, &Cos, V);
    return Cos;
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorSinCos(XMDVECTOR* pSin, XMDVECTOR* pCos, FXMDVECTOR V) noexcept
{
    assert(pSin != nullptr);
    assert(pCos != nullptr);
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    alignas(32) __m256d cosResult;
    const __m256d       sinResult = _mm256_sincos_pd(&cosResult, V);
    *pSin                         = sinResult;
    *pCos                         = cosResult;
#elif defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 input, sine, cosine;
    input.v = V;
    for (size_t i = 0; i < 4; ++i)
        XMDScalarSinCos(&sine.f[i], &cosine.f[i], input.f[i]);
    *pSin = sine.v;
    *pCos = cosine.v;
#else
    MathInternal::sin_cos_f64x4<true, true>(pSin, pCos, V);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorTan(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_tan_pd(V);
#elif defined(_M_IX86)
    XMDVECTORF64 input, result;
    input.v = V;
    for (size_t i = 0; i < 4; ++i)
    {
        double         r;
        const unsigned quadrant = MathInternal::ReduceTrigArgument(input.f[i], r);
        const double   t        = tan(r);
        result.f[i]             = (quadrant & 1) ? -1.0 / t : t;
    }
    return result.v;
#else
    return XMDVectorSet(tan(XMDVectorGetX(V)), tan(XMDVectorGetY(V)), tan(XMDVectorGetZ(V)), tan(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorSinH(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_sinh_pd(V);
#else
    return XMDVectorSet(sinh(XMDVectorGetX(V)), sinh(XMDVectorGetY(V)), sinh(XMDVectorGetZ(V)), sinh(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorCosH(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_cosh_pd(V);
#else
    return XMDVectorSet(cosh(XMDVectorGetX(V)), cosh(XMDVectorGetY(V)), cosh(XMDVectorGetZ(V)), cosh(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorTanH(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_tanh_pd(V);
#else
    return XMDVectorSet(tanh(XMDVectorGetX(V)), tanh(XMDVectorGetY(V)), tanh(XMDVectorGetZ(V)), tanh(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorASin(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_asin_pd(V);
#else
    return XMDVectorSet(asin(XMDVectorGetX(V)), asin(XMDVectorGetY(V)), asin(XMDVectorGetZ(V)), asin(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorACos(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_acos_pd(V);
#else
    return XMDVectorSet(acos(XMDVectorGetX(V)), acos(XMDVectorGetY(V)), acos(XMDVectorGetZ(V)), acos(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorATan(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_atan_pd(V);
#else
    return XMDVectorSet(atan(XMDVectorGetX(V)), atan(XMDVectorGetY(V)), atan(XMDVectorGetZ(V)), atan(XMDVectorGetW(V)));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorATan2(FXMDVECTOR Y, FXMDVECTOR X) noexcept
{
    // Return the inverse tangent of Y / X in the range of -Pi to Pi with the following exceptions:

    //     Y == 0 and X is Negative         -> Pi with the sign of Y
    //     y == 0 and x is positive         -> 0 with the sign of y
    //     Y != 0 and X == 0                -> Pi / 2 with the sign of Y
    //     Y != 0 and X is Negative         -> atan(y/x) + (PI with the sign of Y)
    //     X == -Infinity and Finite Y      -> Pi with the sign of Y
    //     X == +Infinity and Finite Y      -> 0 with the sign of Y
    //     Y == Infinity and X is Finite    -> Pi / 2 with the sign of Y
    //     Y == Infinity and X == -Infinity -> 3Pi / 4 with the sign of Y
    //     Y == Infinity and X == +Infinity -> Pi / 4 with the sign of Y

#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
    return _mm256_atan2_pd(Y, X);
#else
    return XMDVectorSet(atan2(XMDVectorGetX(Y), XMDVectorGetX(X)),
        atan2(XMDVectorGetY(Y), XMDVectorGetY(X)),
        atan2(XMDVectorGetZ(Y), XMDVectorGetZ(X)),
        atan2(XMDVectorGetW(Y), XMDVectorGetW(X)));
#endif
}

//------------------------------------------------------------------------------
// Est variants: no faster double-precision approximation is available; these
// defer to the full-precision implementations.
inline XMDVECTOR XM_CALLCONV XMDVectorSinEst(FXMDVECTOR V) noexcept
{
    return XMDVectorSin(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorCosEst(FXMDVECTOR V) noexcept
{
    return XMDVectorCos(V);
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDVectorSinCosEst(XMDVECTOR* pSin, XMDVECTOR* pCos, FXMDVECTOR V) noexcept
{
    XMDVectorSinCos(pSin, pCos, V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorTanEst(FXMDVECTOR V) noexcept
{
    return XMDVectorTan(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorASinEst(FXMDVECTOR V) noexcept
{
    return XMDVectorASin(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorACosEst(FXMDVECTOR V) noexcept
{
    return XMDVectorACos(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorATanEst(FXMDVECTOR V) noexcept
{
    return XMDVectorATan(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorATan2Est(FXMDVECTOR Y, FXMDVECTOR X) noexcept
{
    return XMDVectorATan2(Y, X);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorLerp(FXMDVECTOR V0, FXMDVECTOR V1, double t) noexcept
{
    // V0 + t * (V1 - V0)

    XMDVECTOR Scale  = XMDVectorReplicate(t);
    XMDVECTOR Length = XMDVectorSubtract(V1, V0);
    return XMDVectorMultiplyAdd(Length, Scale, V0);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVectorLerpV(FXMDVECTOR V0, FXMDVECTOR V1, FXMDVECTOR T) noexcept
{
    // V0 + T * (V1 - V0)

    XMDVECTOR Length = XMDVectorSubtract(V1, V0);
    return XMDVectorMultiplyAdd(Length, T, V0);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV
XMDVectorHermite(FXMDVECTOR Position0, FXMDVECTOR Tangent0, FXMDVECTOR Position1, GXMDVECTOR Tangent1, double t) noexcept
{
    // Result = (2 * t^3 - 3 * t^2 + 1) * Position0 +
    //          (t^3 - 2 * t^2 + t) * Tangent0 +
    //          (-2 * t^3 + 3 * t^2) * Position1 +
    //          (t^3 - t^2) * Tangent1

    double t2 = t * t;
    double t3 = t * t2;

    XMDVECTOR P0 = XMDVectorReplicate(2.0 * t3 - 3.0 * t2 + 1.0);
    XMDVECTOR T0 = XMDVectorReplicate(t3 - 2.0 * t2 + t);
    XMDVECTOR P1 = XMDVectorReplicate(-2.0 * t3 + 3.0 * t2);
    XMDVECTOR T1 = XMDVectorReplicate(t3 - t2);

    XMDVECTOR Result = XMDVectorMultiply(P0, Position0);
    Result           = XMDVectorMultiplyAdd(T0, Tangent0, Result);
    Result           = XMDVectorMultiplyAdd(P1, Position1, Result);
    Result           = XMDVectorMultiplyAdd(T1, Tangent1, Result);

    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV
XMDVectorHermiteV(FXMDVECTOR Position0, FXMDVECTOR Tangent0, FXMDVECTOR Position1, GXMDVECTOR Tangent1, HXMDVECTOR T) noexcept
{
    // Result = (2 * t^3 - 3 * t^2 + 1) * Position0 +
    //          (t^3 - 2 * t^2 + t) * Tangent0 +
    //          (-2 * t^3 + 3 * t^2) * Position1 +
    //          (t^3 - t^2) * Tangent1

    static const XMDVECTORF64 CatMulT2 = { { { -3.0, -2.0, 3.0, -1.0 } } };
    static const XMDVECTORF64 CatMulT3 = { { { 2.0, 1.0, -2.0, 1.0 } } };

    XMDVECTOR T2 = XMDVectorMultiply(T, T);
    XMDVECTOR T3 = XMDVectorMultiply(T, T2);
    // Mul by the constants against t^2
    T2 = XMDVectorMultiply(T2, CatMulT2.v);
    // Mul by the constants against t^3
    T3 = XMDVectorMultiplyAdd(T3, CatMulT3.v, T2);
    // T3 now has the pre-result.
    // I need to add t.y only
    T2 = XMDVectorAndInt(T, g_XMDMaskY.v);
    T3 = XMDVectorAdd(T3, T2);
    // Add 1.0 to x
    T3 = XMDVectorAdd(T3, g_XMDIdentityR0.v);
    // Now, I have the constants created
    // Mul the x constant to Position0
    XMDVECTOR vResult = XMDVectorMultiply(XMDVectorSplatX(T3), Position0);
    // Mul the y constant to Tangent0
    vResult = XMDVectorMultiplyAdd(XMDVectorSplatY(T3), Tangent0, vResult);
    // Mul the z constant to Position1
    vResult = XMDVectorMultiplyAdd(XMDVectorSplatZ(T3), Position1, vResult);
    // Mul the w constant to Tangent1
    vResult = XMDVectorMultiplyAdd(XMDVectorSplatW(T3), Tangent1, vResult);
    return vResult;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV
XMDVectorCatmullRom(FXMDVECTOR Position0, FXMDVECTOR Position1, FXMDVECTOR Position2, GXMDVECTOR Position3, double t) noexcept
{
    // Result = ((-t^3 + 2 * t^2 - t) * Position0 +
    //           (3 * t^3 - 5 * t^2 + 2) * Position1 +
    //           (-3 * t^3 + 4 * t^2 + t) * Position2 +
    //           (t^3 - t^2) * Position3) * 0.5

    double t2 = t * t;
    double t3 = t * t2;

    XMDVECTOR P0 = XMDVectorReplicate((-t3 + 2.0 * t2 - t) * 0.5);
    XMDVECTOR P1 = XMDVectorReplicate((3.0 * t3 - 5.0 * t2 + 2.0) * 0.5);
    XMDVECTOR P2 = XMDVectorReplicate((-3.0 * t3 + 4.0 * t2 + t) * 0.5);
    XMDVECTOR P3 = XMDVectorReplicate((t3 - t2) * 0.5);

#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR Result = XMDVectorMultiply(P0, Position0);
    Result           = XMDVectorMultiplyAdd(P1, Position1, Result);
    Result           = XMDVectorMultiplyAdd(P2, Position2, Result);
    Result           = XMDVectorMultiplyAdd(P3, Position3, Result);

    return Result;
#else
    P0 = XMDVectorMultiplyAdd(Position0, P0, XMDVectorMultiply(Position1, P1));
    P2 = XMDVectorMultiplyAdd(Position2, P2, XMDVectorMultiply(Position3, P3));
    return XMDVectorAdd(P0, P2);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV
XMDVectorCatmullRomV(FXMDVECTOR Position0, FXMDVECTOR Position1, FXMDVECTOR Position2, GXMDVECTOR Position3, HXMDVECTOR T) noexcept
{
    static const XMDVECTORF64 Catmul2 = { { { 2.0, 2.0, 2.0, 2.0 } } };
    static const XMDVECTORF64 Catmul3 = { { { 3.0, 3.0, 3.0, 3.0 } } };
    static const XMDVECTORF64 Catmul4 = { { { 4.0, 4.0, 4.0, 4.0 } } };
    static const XMDVECTORF64 Catmul5 = { { { 5.0, 5.0, 5.0, 5.0 } } };
    // Cache T^2 and T^3
    XMDVECTOR T2 = XMDVectorMultiply(T, T);
    XMDVECTOR T3 = XMDVectorMultiply(T, T2);
    // Perform the Position0 term
    XMDVECTOR vResult = XMDVectorAdd(T2, T2);
    vResult           = XMDVectorSubtract(vResult, T);
    vResult           = XMDVectorSubtract(vResult, T3);
    vResult           = XMDVectorMultiply(vResult, Position0);
    // Perform the Position1 term and add
    XMDVECTOR vTemp = XMDVectorMultiply(T3, Catmul3.v);
    vTemp           = XMDVectorNegativeMultiplySubtract(T2, Catmul5.v, vTemp);
    vTemp           = XMDVectorAdd(vTemp, Catmul2.v);
    vResult         = XMDVectorMultiplyAdd(vTemp, Position1, vResult);
    // Perform the Position2 term and add
    vTemp   = XMDVectorMultiply(T2, Catmul4.v);
    vTemp   = XMDVectorNegativeMultiplySubtract(T3, Catmul3.v, vTemp);
    vTemp   = XMDVectorAdd(vTemp, T);
    vResult = XMDVectorMultiplyAdd(vTemp, Position2, vResult);
    // Position3 is the last term
    T3      = XMDVectorSubtract(T3, T2);
    vResult = XMDVectorMultiplyAdd(T3, Position3, vResult);
    // Multiply by 0.5 and return
    vResult = XMDVectorMultiply(vResult, g_XMDOneHalf.v);
    return vResult;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV
XMDVectorBaryCentric(FXMDVECTOR Position0, FXMDVECTOR Position1, FXMDVECTOR Position2, double f, double g) noexcept
{
    // Result = Position0 + f * (Position1 - Position0) + g * (Position2 - Position0)

    XMDVECTOR P10    = XMDVectorSubtract(Position1, Position0);
    XMDVECTOR ScaleF = XMDVectorReplicate(f);

    XMDVECTOR P20    = XMDVectorSubtract(Position2, Position0);
    XMDVECTOR ScaleG = XMDVectorReplicate(g);

    XMDVECTOR Result = XMDVectorMultiplyAdd(P10, ScaleF, Position0);
    Result           = XMDVectorMultiplyAdd(P20, ScaleG, Result);

    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV
XMDVectorBaryCentricV(FXMDVECTOR Position0, FXMDVECTOR Position1, FXMDVECTOR Position2, GXMDVECTOR F, HXMDVECTOR G) noexcept
{
    // Result = Position0 + f * (Position1 - Position0) + g * (Position2 - Position0)

    XMDVECTOR P10 = XMDVectorSubtract(Position1, Position0);
    XMDVECTOR P20 = XMDVectorSubtract(Position2, Position0);

    XMDVECTOR Result = XMDVectorMultiplyAdd(P10, F, Position0);
    Result           = XMDVectorMultiplyAdd(P20, G, Result);

    return Result;
}

/****************************************************************************
 *
 * 2D Vector
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
// Comparison operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2Equal(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] == V2.vector4_f64[0]) && (V1.vector4_f64[1] == V2.vector4_f64[1])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorEqual(V1, V2).val[0]) & 0x3) == 0x3;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR == 0xFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR == 0x3;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector2EqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    uint32_t CR = 0;
    if ((V1.vector4_f64[0] == V2.vector4_f64[0]) && (V1.vector4_f64[1] == V2.vector4_f64[1]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_f64[0] != V2.vector4_f64[0]) && (V1.vector4_f64[1] != V2.vector4_f64[1]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(wasm_i64x2_bitmask(XMDVectorEqual(V1, V2).val[0]), 0x3);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    if (CR == 0xFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    if (CR == 0x3)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2EqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_u64[0] == V2.vector4_u64[0]) && (V1.vector4_u64[1] == V2.vector4_u64[1])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorEqualInt(V1, V2).val[0]) & 0x3) == 0x3;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR == 0xFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR == 0x3;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector2EqualIntR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    uint32_t CR = 0;
    if ((V1.vector4_u64[0] == V2.vector4_u64[0]) && (V1.vector4_u64[1] == V2.vector4_u64[1]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_u64[0] != V2.vector4_u64[0]) && (V1.vector4_u64[1] != V2.vector4_u64[1]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(wasm_i64x2_bitmask(XMDVectorEqualInt(V1, V2).val[0]), 0x3);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    if (CR == 0xFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    if (CR == 0x3)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2NearEqual(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Epsilon) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    double dx = fabs(V1.vector4_f64[0] - V2.vector4_f64[0]);
    double dy = fabs(V1.vector4_f64[1] - V2.vector4_f64[1]);
    return ((dx <= Epsilon.vector4_f64[0]) && (dy <= Epsilon.vector4_f64[1]));
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorNearEqual(V1, V2, Epsilon).val[0]) & 0x3) == 0x3;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNearEqual(V1, V2, Epsilon);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR == 0xFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNearEqual(V1, V2, Epsilon);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR == 0x3;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2NotEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] != V2.vector4_f64[0]) || (V1.vector4_f64[1] != V2.vector4_f64[1])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorNotEqual(V1, V2).val[0]) & 0x3) != 0;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2NotEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_u64[0] != V2.vector4_u64[0]) || (V1.vector4_u64[1] != V2.vector4_u64[1])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorNotEqualInt(V1, V2).val[0]) & 0x3) != 0;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2Greater(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] > V2.vector4_f64[0]) && (V1.vector4_f64[1] > V2.vector4_f64[1])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorGreater(V1, V2).val[0]) & 0x3) == 0x3;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR == 0xFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR == 0x3;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector2GreaterR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    uint32_t CR = 0;
    if ((V1.vector4_f64[0] > V2.vector4_f64[0]) && (V1.vector4_f64[1] > V2.vector4_f64[1]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_f64[0] <= V2.vector4_f64[0]) && (V1.vector4_f64[1] <= V2.vector4_f64[1]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(wasm_i64x2_bitmask(XMDVectorGreater(V1, V2).val[0]), 0x3);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    if (CR == 0xFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    if (CR == 0x3)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2GreaterOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] >= V2.vector4_f64[0]) && (V1.vector4_f64[1] >= V2.vector4_f64[1])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorGreaterOrEqual(V1, V2).val[0]) & 0x3) == 0x3;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR == 0xFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR == 0x3;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector2GreaterOrEqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    uint32_t CR = 0;
    if ((V1.vector4_f64[0] >= V2.vector4_f64[0]) && (V1.vector4_f64[1] >= V2.vector4_f64[1]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_f64[0] < V2.vector4_f64[0]) && (V1.vector4_f64[1] < V2.vector4_f64[1]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(wasm_i64x2_bitmask(XMDVectorGreaterOrEqual(V1, V2).val[0]), 0x3);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    if (CR == 0xFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    if (CR == 0x3)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2Less(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] < V2.vector4_f64[0]) && (V1.vector4_f64[1] < V2.vector4_f64[1])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorLess(V1, V2).val[0]) & 0x3) == 0x3;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLess(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR == 0xFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLess(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR == 0x3;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2LessOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] <= V2.vector4_f64[0]) && (V1.vector4_f64[1] <= V2.vector4_f64[1])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorLessOrEqual(V1, V2).val[0]) & 0x3) == 0x3;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLessOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR == 0xFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLessOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR == 0x3;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2InBounds(FXMDVECTOR V, FXMDVECTOR Bounds) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V.vector4_f64[0] <= Bounds.vector4_f64[0] && V.vector4_f64[0] >= -Bounds.vector4_f64[0])
                && (V.vector4_f64[1] <= Bounds.vector4_f64[1] && V.vector4_f64[1] >= -Bounds.vector4_f64[1]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorInBounds(V, Bounds).val[0]) & 0x3) == 0x3;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorInBounds(V, Bounds);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR == 0xFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorInBounds(V, Bounds);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR == 0x3;
#endif
}

//------------------------------------------------------------------------------
#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(push)
#pragma float_control(precise, on)
#endif
inline bool XM_CALLCONV XMDVector2IsNaN(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const XMDVECTOR mask = XMDVectorIsNaN(V);
    return (mask.vector4_u64[0] | mask.vector4_u64[1]) != 0;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorIsNaN(V).val[0]) & 0x3) != 0;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsNaN(V);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsNaN(V);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR != 0;
#endif
}
#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(pop)
#endif

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector2IsInfinite(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const XMDVECTOR mask = XMDVectorIsInfinite(V);
    return (mask.vector4_u64[0] | mask.vector4_u64[1]) != 0;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (wasm_i64x2_bitmask(XMDVectorIsInfinite(V).val[0]) & 0x3) != 0;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsInfinite(V);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsInfinite(V);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x3;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
// Computation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVector2Dot(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result;
    Result.f[0] = Result.f[1] = Result.f[2] = Result.f[3] = V1.vector4_f64[0] * V2.vector4_f64[0] + V1.vector4_f64[1] * V2.vector4_f64[1];
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR product = XMDVectorMultiply(V1, V2);
    return XMDVectorReplicate(XMDVectorGetX(product) + XMDVectorGetY(product));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t product = vmulq_f64(V1.val[0], V2.val[0]);
    const float64x2_t sum     = vpaddq_f64(product, product);
    return XMDVECTOR{ { sum, sum } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128d product = _mm_mul_pd(_mm256_castpd256_pd128(V1), _mm256_castpd256_pd128(V2));
    const __m128d sum     = _mm_add_pd(product, _mm_shuffle_pd(product, product, 0x1));
    return MathInternal::replicate_m128d_to_m256d(sum);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2Cross(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    // [ V1.x*V2.y - V1.y*V2.x, V1.x*V2.y - V1.y*V2.x ]

#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    double       fCross = (V1.vector4_f64[0] * V2.vector4_f64[1]) - (V1.vector4_f64[1] * V2.vector4_f64[0]);
    XMDVECTORF64 vResult;
    vResult.f[0] = vResult.f[1] = vResult.f[2] = vResult.f[3] = fCross;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR product = XMDVectorMultiply(V1, XMDVectorSwizzle<1, 0, 3, 2>(V2));
    return XMDVectorReplicate(XMDVectorGetX(product) - XMDVectorGetY(product));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    // Swap x and y, then subtract the two products.
    const float64x2_t vTemp   = vmulq_f64(V1.val[0], vextq_f64(V2.val[0], V2.val[0], 1));
    const float64x1_t cross   = vsub_f64(vget_low_f64(vTemp), vget_high_f64(vTemp));
    const float64x2_t vResult = vdupq_lane_f64(cross, 0);
    return XMDVECTOR{ { vResult, vResult } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // Swap x and y
    const __m128d lo2     = _mm256_castpd256_pd128(V2);
    __m128d       vResult = _mm_shuffle_pd(lo2, lo2, 0x1);
    // Perform the muls
    vResult = _mm_mul_pd(vResult, _mm256_castpd256_pd128(V1));
    // Splat y
    const __m128d vTemp = _mm_unpackhi_pd(vResult, vResult);
    // Sub the values
    vResult = _mm_sub_sd(vResult, vTemp);
    // Splat the cross product
    vResult = _mm_shuffle_pd(vResult, vResult, 0x0);
    return MathInternal::replicate_m128d_to_m256d(vResult);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2LengthSq(FXMDVECTOR V) noexcept
{
    return XMDVector2Dot(V, V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2ReciprocalLengthEst(FXMDVECTOR V) noexcept
{
    return XMDVector2ReciprocalLength(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2ReciprocalLength(FXMDVECTOR V) noexcept
{
    return MathInternal::reciprocal_sqrt_replicated(XMDVector2LengthSq(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2LengthEst(FXMDVECTOR V) noexcept
{
    return XMDVector2Length(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2Length(FXMDVECTOR V) noexcept
{
    return MathInternal::sqrt_replicated(XMDVector2LengthSq(V));
}

//------------------------------------------------------------------------------
// XMDVector2NormalizeEst multiplies by the reciprocal length without guarding zero or infinity.

inline XMDVECTOR XM_CALLCONV XMDVector2NormalizeEst(FXMDVECTOR V) noexcept
{
    return XMDVectorMultiply(V, XMDVector2ReciprocalLengthEst(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2Normalize(FXMDVECTOR V) noexcept
{
    const XMDVECTOR lengthSq = XMDVector2LengthSq(V);
    XMDVECTOR       result   = XMDVectorDivide(V, MathInternal::sqrt_replicated(lengthSq));
    result                   = XMDVectorSelect(result, XMDVectorZero(), XMDVectorEqual(lengthSq, XMDVectorZero()));
    return XMDVectorSelect(result, XMDVectorSplatQNaN(), XMDVectorEqual(lengthSq, XMDVectorSplatInfinity()));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2ClampLength(FXMDVECTOR V, double LengthMin, double LengthMax) noexcept
{
    XMDVECTOR ClampMax = XMDVectorReplicate(LengthMax);
    XMDVECTOR ClampMin = XMDVectorReplicate(LengthMin);
    return XMDVector2ClampLengthV(V, ClampMin, ClampMax);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2ClampLengthV(FXMDVECTOR V, FXMDVECTOR LengthMin, FXMDVECTOR LengthMax) noexcept
{
    assert(XMDVectorGetY(LengthMin) == XMDVectorGetX(LengthMin));
    assert(XMDVectorGetY(LengthMax) == XMDVectorGetX(LengthMax));
    assert(XMDVector2GreaterOrEqual(LengthMin, XMDVectorZero()));
    assert(XMDVector2GreaterOrEqual(LengthMax, XMDVectorZero()));
    assert(XMDVector2GreaterOrEqual(LengthMax, LengthMin));
    return MathInternal::clamp_length(V, LengthMin, LengthMax, XMDVector2LengthSq(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2Reflect(FXMDVECTOR Incident, FXMDVECTOR Normal) noexcept
{
    // Result = Incident - (2 * dot(Incident, Normal)) * Normal

    XMDVECTOR Result;
    Result = XMDVector2Dot(Incident, Normal);
    Result = XMDVectorAdd(Result, Result);
    Result = XMDVectorNegativeMultiplySubtract(Result, Normal, Incident);
    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2Refract(FXMDVECTOR Incident, FXMDVECTOR Normal, double RefractionIndex) noexcept
{
    XMDVECTOR Index = XMDVectorReplicate(RefractionIndex);
    return XMDVector2RefractV(Incident, Normal, Index);
}

//------------------------------------------------------------------------------
// Return the refraction of a 2D vector
inline XMDVECTOR XM_CALLCONV XMDVector2RefractV(FXMDVECTOR Incident, FXMDVECTOR Normal, FXMDVECTOR RefractionIndex) noexcept
{
    // Result = RefractionIndex * Incident - Normal * (RefractionIndex * dot(Incident, Normal) +
    // sqrt(1 - RefractionIndex * RefractionIndex * (1 - dot(Incident, Normal) * dot(Incident, Normal))))

    const XMDVECTOR One   = XMDVectorReplicate(1.0);
    const XMDVECTOR IDotN = XMDVector2Dot(Incident, Normal);
    // R = 1.0 - RefractionIndex * RefractionIndex * (1.0 - IDotN * IDotN)
    XMDVECTOR R = XMDVectorNegativeMultiplySubtract(IDotN, IDotN, One);
    R           = XMDVectorMultiply(R, RefractionIndex);
    R           = XMDVectorNegativeMultiplySubtract(R, RefractionIndex, One);

    // Mask lanes with total internal reflection.
    const XMDVECTOR vMask = XMDVectorGreater(R, XMDVectorZero());
    // R = RefractionIndex * IDotN + sqrt(R)
    R = XMDVectorSqrt(R);
    R = XMDVectorMultiplyAdd(RefractionIndex, IDotN, R);

    // Result = RefractionIndex * Incident - Normal * R
    XMDVECTOR vResult = XMDVectorMultiply(RefractionIndex, Incident);
    vResult           = XMDVectorNegativeMultiplySubtract(Normal, R, vResult);
    return XMDVectorAndInt(vResult, vMask);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2Orthogonal(FXMDVECTOR V) noexcept
{
    const XMDVECTOR sign     = XMDVectorSetInt(0x8000000000000000ULL, 0, 0, 0);
    const XMDVECTOR swizzled = XMDVectorXorInt(XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_X, XM_SWIZZLE_Z, XM_SWIZZLE_W>(V), sign);
    return XMDVectorSelect(XMDVectorZero(), swizzled, g_XMDSelect1100.v);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2AngleBetweenNormalsEst(FXMDVECTOR N1, FXMDVECTOR N2) noexcept
{
    XMDVECTOR Result = XMDVector2Dot(N1, N2);
    Result           = XMDVectorClamp(Result, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));
    Result           = MathInternal::acos_replicated(Result);
    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2AngleBetweenNormals(FXMDVECTOR N1, FXMDVECTOR N2) noexcept
{
    XMDVECTOR Result = XMDVector2Dot(N1, N2);
    Result           = XMDVectorClamp(Result, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));
    Result           = MathInternal::acos_replicated(Result);
    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2AngleBetweenVectors(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    XMDVECTOR L1 = XMDVector2ReciprocalLength(V1);
    XMDVECTOR L2 = XMDVector2ReciprocalLength(V2);

    XMDVECTOR Dot = XMDVector2Dot(V1, V2);

    L1 = XMDVectorMultiply(L1, L2);

    XMDVECTOR CosAngle = XMDVectorMultiply(Dot, L1);
    CosAngle           = XMDVectorClamp(CosAngle, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));

    return MathInternal::acos_replicated(CosAngle);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2LinePointDistance(FXMDVECTOR LinePoint1, FXMDVECTOR LinePoint2, FXMDVECTOR Point) noexcept
{
    // Given a vector PointVector from LinePoint1 to Point and a vector
    // LineVector from LinePoint1 to LinePoint2, the scaled distance
    // PointProjectionScale from LinePoint1 to the perpendicular projection
    // of PointVector onto the line is defined as:
    //
    //     PointProjectionScale = dot(PointVector, LineVector) / LengthSq(LineVector)

    XMDVECTOR PointVector = XMDVectorSubtract(Point, LinePoint1);
    XMDVECTOR LineVector  = XMDVectorSubtract(LinePoint2, LinePoint1);

    XMDVECTOR LengthSq = XMDVector2LengthSq(LineVector);

    XMDVECTOR PointProjectionScale = XMDVector2Dot(PointVector, LineVector);
    PointProjectionScale           = MathInternal::divide_replicated(PointProjectionScale, LengthSq);

    XMDVECTOR DistanceVector = XMDVectorMultiply(LineVector, PointProjectionScale);
    DistanceVector           = XMDVectorSubtract(PointVector, DistanceVector);

    return XMDVector2Length(DistanceVector);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2IntersectLine(FXMDVECTOR Line1Point1,
    FXMDVECTOR                                                  Line1Point2,
    FXMDVECTOR                                                  Line2Point1,
    GXMDVECTOR                                                  Line2Point2) noexcept
{
    XMDVECTOR V1 = XMDVectorSubtract(Line1Point2, Line1Point1);
    XMDVECTOR V2 = XMDVectorSubtract(Line2Point2, Line2Point1);
    XMDVECTOR V3 = XMDVectorSubtract(Line1Point1, Line2Point1);

    XMDVECTOR C1 = XMDVector2Cross(V1, V2);
    XMDVECTOR C2 = XMDVector2Cross(V2, V3);

    // Both cross products are replicated. Avoid a divide for parallel lines.
    if (!(fabs(XMDVectorGetX(C1)) > DBL_EPSILON))
    {
        if (fabs(XMDVectorGetX(C2)) <= DBL_EPSILON)
            return XMDVectorSplatInfinity();
        return XMDVectorSplatQNaN();
    }

    XMDVECTOR Scale = MathInternal::divide_replicated(C2, C1);
    return XMDVectorMultiplyAdd(V1, Scale, Line1Point1);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2Transform(FXMDVECTOR V, FXMDMATRIX M) noexcept
{
    XMDVECTOR Y = XMDVectorSplatY(V);
    XMDVECTOR X = XMDVectorSplatX(V);

    XMDVECTOR Result = XMDVectorMultiplyAdd(Y, M.r[1], M.r[3]);
    Result           = XMDVectorMultiplyAdd(X, M.r[0], Result);

    return Result;
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDOUBLE4* XM_CALLCONV XMDVector2TransformStream(XMDOUBLE4* pOutputStream,
    size_t                                                                                OutputStride,
    const XMDOUBLE2*                                                                      pInputStream,
    size_t                                                                                InputStride,
    size_t                                                                                VectorCount,
    FXMDMATRIX                                                                            M) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE2));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE2));

    assert(OutputStride >= sizeof(XMDOUBLE4));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE4));

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

    const XMDVECTOR row0 = M.r[0];
    const XMDVECTOR row1 = M.r[1];
    const XMDVECTOR row3 = M.r[3];

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    if ((InputStride == sizeof(XMDOUBLE2)) && (OutputStride == sizeof(XMDOUBLE4)))
    {
        for (size_t j = VectorCount >> 1; j > 0; --j)
        {
            const float64x2x2_t V = vld2q_f64(reinterpret_cast<const double*>(pInputVector));
            pInputVector += sizeof(XMDOUBLE2) * 2;

            const float64x2_t X = V.val[0];
            const float64x2_t Y = V.val[1];

            float64x2x4_t R;
            R.val[0] = vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[0], 0), Y, row1.val[0], 0), X, row0.val[0], 0);
            R.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[0], 1), Y, row1.val[0], 1), X, row0.val[0], 1);
            R.val[2] = vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[1], 0), Y, row1.val[1], 0), X, row0.val[1], 0);
            R.val[3] = vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[1], 1), Y, row1.val[1], 1), X, row0.val[1], 1);
            vst4q_f64(reinterpret_cast<double*>(pOutputVector), R);
            pOutputVector += sizeof(XMDOUBLE4) * 2;
        }
        VectorCount &= 1;
    }
#endif

    for (size_t i = 0; i < VectorCount; i++)
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        XMDVECTOR Y = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 1);
        XMDVECTOR X = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 0);
#else
        XMDVECTOR V = XMDLoadDouble2(reinterpret_cast<const XMDOUBLE2*>(pInputVector));
        XMDVECTOR Y = XMDVectorSplatY(V);
        XMDVECTOR X = XMDVectorSplatX(V);
#endif

        XMDVECTOR Result = XMDVectorMultiplyAdd(Y, row1, row3);
        Result           = XMDVectorMultiplyAdd(X, row0, Result);

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015, "PREfast noise: Esp:1307")
#endif

        XMDStoreDouble4(reinterpret_cast<XMDOUBLE4*>(pOutputVector), Result);

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2TransformCoord(FXMDVECTOR V, FXMDMATRIX M) noexcept
{
    XMDVECTOR Y = XMDVectorSplatY(V);
    XMDVECTOR X = XMDVectorSplatX(V);

    XMDVECTOR Result = XMDVectorMultiplyAdd(Y, M.r[1], M.r[3]);
    Result           = XMDVectorMultiplyAdd(X, M.r[0], Result);

    XMDVECTOR W = XMDVectorSplatW(Result);
    return XMDVectorDivide(Result, W);
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDOUBLE2* XM_CALLCONV XMDVector2TransformCoordStream(XMDOUBLE2* pOutputStream,
    size_t                                                                                     OutputStride,
    const XMDOUBLE2*                                                                           pInputStream,
    size_t                                                                                     InputStride,
    size_t                                                                                     VectorCount,
    FXMDMATRIX                                                                                 M) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE2));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE2));

    assert(OutputStride >= sizeof(XMDOUBLE2));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE2));

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

    const XMDVECTOR row0 = M.r[0];
    const XMDVECTOR row1 = M.r[1];
    const XMDVECTOR row3 = M.r[3];

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    if ((InputStride == sizeof(XMDOUBLE2)) && (OutputStride == sizeof(XMDOUBLE2)))
    {
        for (size_t j = VectorCount >> 1; j > 0; --j)
        {
            const float64x2x2_t V = vld2q_f64(reinterpret_cast<const double*>(pInputVector));
            pInputVector += sizeof(XMDOUBLE2) * 2;

            const float64x2_t X = V.val[0];
            const float64x2_t Y = V.val[1];

            const float64x2_t vX = vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[0], 0), Y, row1.val[0], 0), X, row0.val[0], 0);
            const float64x2_t vY = vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[0], 1), Y, row1.val[0], 1), X, row0.val[0], 1);
            const float64x2_t vW = vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[1], 1), Y, row1.val[1], 1), X, row0.val[1], 1);

            float64x2x2_t R;
            R.val[0] = vdivq_f64(vX, vW);
            R.val[1] = vdivq_f64(vY, vW);
            vst2q_f64(reinterpret_cast<double*>(pOutputVector), R);
            pOutputVector += sizeof(XMDOUBLE2) * 2;
        }
        VectorCount &= 1;
    }
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    if ((InputStride == sizeof(XMDOUBLE2)) && (OutputStride == sizeof(XMDOUBLE2)))
    {
        const size_t four = VectorCount >> 2;
        if (four > 0)
        {
            const XMDVECTOR m00 = XMDVectorSplatX(row0);
            const XMDVECTOR m01 = XMDVectorSplatY(row0);
            const XMDVECTOR m03 = XMDVectorSplatW(row0);
            const XMDVECTOR m10 = XMDVectorSplatX(row1);
            const XMDVECTOR m11 = XMDVectorSplatY(row1);
            const XMDVECTOR m13 = XMDVectorSplatW(row1);
            const XMDVECTOR m30 = XMDVectorSplatX(row3);
            const XMDVECTOR m31 = XMDVectorSplatY(row3);
            const XMDVECTOR m33 = XMDVectorSplatW(row3);

            for (size_t j = four; j > 0; --j)
            {
                const __m256d L0 = _mm256_loadu_pd(reinterpret_cast<const double*>(pInputVector));
                const __m256d L1 = _mm256_loadu_pd(reinterpret_cast<const double*>(pInputVector) + 4);
                pInputVector += sizeof(XMDOUBLE2) * 4;

                const __m256d X = _mm256_unpacklo_pd(L0, L1);
                const __m256d Y = _mm256_unpackhi_pd(L0, L1);

                __m256d       vX = XM256_FMADD_PD(X, m00, XM256_FMADD_PD(Y, m10, m30));
                __m256d       vY = XM256_FMADD_PD(X, m01, XM256_FMADD_PD(Y, m11, m31));
                const __m256d vW = XM256_FMADD_PD(X, m03, XM256_FMADD_PD(Y, m13, m33));

                vX = _mm256_div_pd(vX, vW);
                vY = _mm256_div_pd(vY, vW);

                auto pOutput = reinterpret_cast<double*>(pOutputVector);
                _mm256_storeu_pd(pOutput, _mm256_unpacklo_pd(vX, vY));
                _mm256_storeu_pd(pOutput + 4, _mm256_unpackhi_pd(vX, vY));
                pOutputVector += sizeof(XMDOUBLE2) * 4;
            }
            VectorCount &= 3;
        }
    }
#endif

    for (size_t i = 0; i < VectorCount; i++)
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        XMDVECTOR Y = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 1);
        XMDVECTOR X = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 0);
#else
        XMDVECTOR V = XMDLoadDouble2(reinterpret_cast<const XMDOUBLE2*>(pInputVector));
        XMDVECTOR Y = XMDVectorSplatY(V);
        XMDVECTOR X = XMDVectorSplatX(V);
#endif

        XMDVECTOR Result = XMDVectorMultiplyAdd(Y, row1, row3);
        Result           = XMDVectorMultiplyAdd(X, row0, Result);

        XMDVECTOR W = XMDVectorSplatW(Result);

        Result = XMDVectorDivide(Result, W);

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015, "PREfast noise: Esp:1307")
#endif

        XMDStoreDouble2(reinterpret_cast<XMDOUBLE2*>(pOutputVector), Result);

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector2TransformNormal(FXMDVECTOR V, FXMDMATRIX M) noexcept
{
    XMDVECTOR Y = XMDVectorSplatY(V);
    XMDVECTOR X = XMDVectorSplatX(V);

    XMDVECTOR Result = XMDVectorMultiply(Y, M.r[1]);
    Result           = XMDVectorMultiplyAdd(X, M.r[0], Result);

    return Result;
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDOUBLE2* XM_CALLCONV XMDVector2TransformNormalStream(XMDOUBLE2* pOutputStream,
    size_t                                                                                      OutputStride,
    const XMDOUBLE2*                                                                            pInputStream,
    size_t                                                                                      InputStride,
    size_t                                                                                      VectorCount,
    FXMDMATRIX                                                                                  M) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE2));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE2));

    assert(OutputStride >= sizeof(XMDOUBLE2));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE2));

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

    const XMDVECTOR row0 = M.r[0];
    const XMDVECTOR row1 = M.r[1];

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    if ((InputStride == sizeof(XMDOUBLE2)) && (OutputStride == sizeof(XMDOUBLE2)))
    {
        for (size_t j = VectorCount >> 1; j > 0; --j)
        {
            const float64x2x2_t V = vld2q_f64(reinterpret_cast<const double*>(pInputVector));
            pInputVector += sizeof(XMDOUBLE2) * 2;

            const float64x2_t X = V.val[0];
            const float64x2_t Y = V.val[1];

            float64x2x2_t R;
            R.val[0] = vfmaq_laneq_f64(vmulq_laneq_f64(Y, row1.val[0], 0), X, row0.val[0], 0);
            R.val[1] = vfmaq_laneq_f64(vmulq_laneq_f64(Y, row1.val[0], 1), X, row0.val[0], 1);
            vst2q_f64(reinterpret_cast<double*>(pOutputVector), R);
            pOutputVector += sizeof(XMDOUBLE2) * 2;
        }
        VectorCount &= 1;
    }
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    if ((InputStride == sizeof(XMDOUBLE2)) && (OutputStride == sizeof(XMDOUBLE2)))
    {
        const size_t four = VectorCount >> 2;
        if (four > 0)
        {
            const XMDVECTOR m00 = XMDVectorSplatX(row0);
            const XMDVECTOR m01 = XMDVectorSplatY(row0);
            const XMDVECTOR m10 = XMDVectorSplatX(row1);
            const XMDVECTOR m11 = XMDVectorSplatY(row1);

            for (size_t j = four; j > 0; --j)
            {
                const __m256d L0 = _mm256_loadu_pd(reinterpret_cast<const double*>(pInputVector));
                const __m256d L1 = _mm256_loadu_pd(reinterpret_cast<const double*>(pInputVector) + 4);
                pInputVector += sizeof(XMDOUBLE2) * 4;

                const __m256d X = _mm256_unpacklo_pd(L0, L1);
                const __m256d Y = _mm256_unpackhi_pd(L0, L1);

                const __m256d vX = XM256_FMADD_PD(X, m00, _mm256_mul_pd(Y, m10));
                const __m256d vY = XM256_FMADD_PD(X, m01, _mm256_mul_pd(Y, m11));

                auto pOutput = reinterpret_cast<double*>(pOutputVector);
                _mm256_storeu_pd(pOutput, _mm256_unpacklo_pd(vX, vY));
                _mm256_storeu_pd(pOutput + 4, _mm256_unpackhi_pd(vX, vY));
                pOutputVector += sizeof(XMDOUBLE2) * 4;
            }
            VectorCount &= 3;
        }
    }
#endif

    for (size_t i = 0; i < VectorCount; i++)
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        XMDVECTOR Y = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 1);
        XMDVECTOR X = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 0);
#else
        XMDVECTOR V = XMDLoadDouble2(reinterpret_cast<const XMDOUBLE2*>(pInputVector));
        XMDVECTOR Y = XMDVectorSplatY(V);
        XMDVECTOR X = XMDVectorSplatX(V);
#endif

        XMDVECTOR Result = XMDVectorMultiply(Y, row1);
        Result           = XMDVectorMultiplyAdd(X, row0, Result);

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015, "PREfast noise: Esp:1307")
#endif

        XMDStoreDouble2(reinterpret_cast<XMDOUBLE2*>(pOutputVector), Result);

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

/****************************************************************************
 *
 * 3D Vector
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
// Comparison operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3Equal(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (
        ((V1.vector4_f64[0] == V2.vector4_f64[0]) && (V1.vector4_f64[1] == V2.vector4_f64[1]) && (V1.vector4_f64[2] == V2.vector4_f64[2]))
        != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorEqual(V1, V2)) & 0x7) == 0x7;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR == 0x7;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector3EqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t CR = 0;
    if ((V1.vector4_f64[0] == V2.vector4_f64[0]) && (V1.vector4_f64[1] == V2.vector4_f64[1]) && (V1.vector4_f64[2] == V2.vector4_f64[2]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_f64[0] != V2.vector4_f64[0]) && (V1.vector4_f64[1] != V2.vector4_f64[1])
             && (V1.vector4_f64[2] != V2.vector4_f64[2]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(MathInternal::XMDMaskBits(XMDVectorEqual(V1, V2)), 0x7);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    if (CR == 0xFFFFFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    if (CR == 0x7)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3EqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (
        ((V1.vector4_u64[0] == V2.vector4_u64[0]) && (V1.vector4_u64[1] == V2.vector4_u64[1]) && (V1.vector4_u64[2] == V2.vector4_u64[2]))
        != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorEqualInt(V1, V2)) & 0x7) == 0x7;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR == 0x7;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector3EqualIntR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t CR = 0;
    if ((V1.vector4_u64[0] == V2.vector4_u64[0]) && (V1.vector4_u64[1] == V2.vector4_u64[1]) && (V1.vector4_u64[2] == V2.vector4_u64[2]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_u64[0] != V2.vector4_u64[0]) && (V1.vector4_u64[1] != V2.vector4_u64[1])
             && (V1.vector4_u64[2] != V2.vector4_u64[2]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(MathInternal::XMDMaskBits(XMDVectorEqualInt(V1, V2)), 0x7);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    if (CR == 0xFFFFFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    if (CR == 0x7)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3NearEqual(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Epsilon) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    double dx, dy, dz;

    dx = fabs(V1.vector4_f64[0] - V2.vector4_f64[0]);
    dy = fabs(V1.vector4_f64[1] - V2.vector4_f64[1]);
    dz = fabs(V1.vector4_f64[2] - V2.vector4_f64[2]);
    return (((dx <= Epsilon.vector4_f64[0]) && (dy <= Epsilon.vector4_f64[1]) && (dz <= Epsilon.vector4_f64[2])) != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorNearEqual(V1, V2, Epsilon)) & 0x7) == 0x7;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNearEqual(V1, V2, Epsilon);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNearEqual(V1, V2, Epsilon);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR == 0x7;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3NotEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (
        ((V1.vector4_f64[0] != V2.vector4_f64[0]) || (V1.vector4_f64[1] != V2.vector4_f64[1]) || (V1.vector4_f64[2] != V2.vector4_f64[2]))
        != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorNotEqual(V1, V2)) & 0x7) != 0;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3NotEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (
        ((V1.vector4_u64[0] != V2.vector4_u64[0]) || (V1.vector4_u64[1] != V2.vector4_u64[1]) || (V1.vector4_u64[2] != V2.vector4_u64[2]))
        != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorNotEqualInt(V1, V2)) & 0x7) != 0;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3Greater(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] > V2.vector4_f64[0]) && (V1.vector4_f64[1] > V2.vector4_f64[1]) && (V1.vector4_f64[2] > V2.vector4_f64[2]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorGreater(V1, V2)) & 0x7) == 0x7;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR == 0x7;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector3GreaterR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t CR = 0;
    if ((V1.vector4_f64[0] > V2.vector4_f64[0]) && (V1.vector4_f64[1] > V2.vector4_f64[1]) && (V1.vector4_f64[2] > V2.vector4_f64[2]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_f64[0] <= V2.vector4_f64[0]) && (V1.vector4_f64[1] <= V2.vector4_f64[1])
             && (V1.vector4_f64[2] <= V2.vector4_f64[2]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(MathInternal::XMDMaskBits(XMDVectorGreater(V1, V2)), 0x7);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    if (CR == 0xFFFFFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    if (CR == 0x7)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3GreaterOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (
        ((V1.vector4_f64[0] >= V2.vector4_f64[0]) && (V1.vector4_f64[1] >= V2.vector4_f64[1]) && (V1.vector4_f64[2] >= V2.vector4_f64[2]))
        != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorGreaterOrEqual(V1, V2)) & 0x7) == 0x7;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR == 0x7;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector3GreaterOrEqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    uint32_t CR = 0;
    if ((V1.vector4_f64[0] >= V2.vector4_f64[0]) && (V1.vector4_f64[1] >= V2.vector4_f64[1]) && (V1.vector4_f64[2] >= V2.vector4_f64[2]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_f64[0] < V2.vector4_f64[0]) && (V1.vector4_f64[1] < V2.vector4_f64[1]) && (V1.vector4_f64[2] < V2.vector4_f64[2]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(MathInternal::XMDMaskBits(XMDVectorGreaterOrEqual(V1, V2)), 0x7);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    if (CR == 0xFFFFFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    if (CR == 0x7)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3Less(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] < V2.vector4_f64[0]) && (V1.vector4_f64[1] < V2.vector4_f64[1]) && (V1.vector4_f64[2] < V2.vector4_f64[2]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorLess(V1, V2)) & 0x7) == 0x7;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLess(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLess(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR == 0x7;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3LessOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (
        ((V1.vector4_f64[0] <= V2.vector4_f64[0]) && (V1.vector4_f64[1] <= V2.vector4_f64[1]) && (V1.vector4_f64[2] <= V2.vector4_f64[2]))
        != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorLessOrEqual(V1, V2)) & 0x7) == 0x7;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLessOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLessOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR == 0x7;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3InBounds(FXMDVECTOR V, FXMDVECTOR Bounds) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V.vector4_f64[0] <= Bounds.vector4_f64[0] && V.vector4_f64[0] >= -Bounds.vector4_f64[0])
                && (V.vector4_f64[1] <= Bounds.vector4_f64[1] && V.vector4_f64[1] >= -Bounds.vector4_f64[1])
                && (V.vector4_f64[2] <= Bounds.vector4_f64[2] && V.vector4_f64[2] >= -Bounds.vector4_f64[2]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorInBounds(V, Bounds)) & 0x7) == 0x7;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorInBounds(V, Bounds);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorInBounds(V, Bounds);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR == 0x7;
#endif
}

//------------------------------------------------------------------------------
#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(push)
#pragma float_control(precise, on)
#endif
inline bool XM_CALLCONV XMDVector3IsNaN(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const XMDVECTOR mask = XMDVectorIsNaN(V);
    return (mask.vector4_u64[0] | mask.vector4_u64[1] | mask.vector4_u64[2]) != 0;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorIsNaN(V)) & 0x7) != 0;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsNaN(V);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsNaN(V);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR != 0;
#endif
}
#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(pop)
#endif

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector3IsInfinite(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const XMDVECTOR mask = XMDVectorIsInfinite(V);
    return (mask.vector4_u64[0] | mask.vector4_u64[1] | mask.vector4_u64[2]) != 0;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return (MathInternal::XMDMaskBits(XMDVectorIsInfinite(V)) & 0x7) != 0;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsInfinite(V);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsInfinite(V);
    int       CR    = _mm256_movemask_pd(vTemp) & 0x7;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
// Computation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVector3Dot(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    double fValue = V1.vector4_f64[0] * V2.vector4_f64[0] + V1.vector4_f64[1] * V2.vector4_f64[1] + V1.vector4_f64[2] * V2.vector4_f64[2];
    XMDVECTORF64 vResult;
    vResult.f[0] = vResult.f[1] = vResult.f[2] = vResult.f[3] = fValue;
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR product = XMDVectorMultiply(V1, V2);
    return XMDVectorReplicate(XMDVectorGetX(product) + XMDVectorGetY(product) + XMDVectorGetZ(product));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    float64x2_t v1 = vmulq_f64(V1.val[0], V2.val[0]);
    float64x2_t v2 = vmulq_f64(V1.val[1], V2.val[1]);
    v1             = vpaddq_f64(v1, v1);
    v2             = vdupq_laneq_f64(v2, 0);
    v1             = vaddq_f64(v1, v2);
    return XMDVECTOR{ { v1, v1 } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d product = _mm256_mul_pd(V1, V2);
    const __m128d lo      = _mm256_castpd256_pd128(product);
    const __m128d hi      = _mm256_extractf128_pd(product, 1);
    const __m128d partial = _mm_add_sd(lo, _mm_unpackhi_pd(lo, lo));
    const __m128d sum     = _mm_add_sd(partial, hi);
    return MathInternal::replicate_m128d_to_m256d(_mm_unpacklo_pd(sum, sum));
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Cross(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 vResult = { { { (V1.vector4_f64[1] * V2.vector4_f64[2]) - (V1.vector4_f64[2] * V2.vector4_f64[1]),
        (V1.vector4_f64[2] * V2.vector4_f64[0]) - (V1.vector4_f64[0] * V2.vector4_f64[2]),
        (V1.vector4_f64[0] * V2.vector4_f64[1]) - (V1.vector4_f64[1] * V2.vector4_f64[0]),
        0.0 } } };
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR a     = XMDVectorSwizzle<1, 2, 0, 3>(V1);
    const XMDVECTOR b     = XMDVectorSwizzle<1, 2, 0, 3>(V2);
    const XMDVECTOR cross = XMDVectorNegativeMultiplySubtract(a, V2, XMDVectorMultiply(V1, b));
    return XMDVectorSetW(XMDVectorSwizzle<1, 2, 0, 3>(cross), 0.0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t v1yz = vextq_f64(V1.val[0], V1.val[1], 1);
    const float64x2_t v2yz = vextq_f64(V2.val[0], V2.val[1], 1);
    const float64x2_t v1zx = vzip1q_f64(V1.val[1], V1.val[0]);
    const float64x2_t v2zx = vzip1q_f64(V2.val[1], V2.val[0]);

    // [ V1.y*V2.z - V1.z*V2.y, V1.z*V2.x - V1.x*V2.z ]
    float64x2_t vResult = vmulq_f64(v1yz, v2zx);
    vResult             = vfmsq_f64(vResult, v1zx, v2yz);

    // [ V1.x*V2.y - V1.y*V2.x, 0 ]
    double z = vmuld_laneq_f64(vgetq_lane_f64(V1.val[0], 0), V2.val[0], 1);
    z        = vfmsd_laneq_f64(z, vgetq_lane_f64(V2.val[0], 0), V1.val[0], 1);
    return XMDVECTOR{ { vResult, vsetq_lane_f64(z, vdupq_n_f64(0.0), 0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // Three cross-lane permutes suffice when the result is rotated last.
    const XMDVECTOR vTemp1  = XMDVectorSwizzle<1, 2, 0, 3>(V1);
    const XMDVECTOR vTemp2  = XMDVectorSwizzle<1, 2, 0, 3>(V2);
    XMDVECTOR       vResult = XMDVectorNegativeMultiplySubtract(vTemp1, V2, XMDVectorMultiply(V1, vTemp2));
    vResult                 = XMDVectorSwizzle<1, 2, 0, 3>(vResult);
    return _mm256_blend_pd(vResult, _mm256_setzero_pd(), 8);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3LengthSq(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    // Keep (x + y) + z in one lane so length and reciprocal length can
    // compute the square root before broadcasting the result.
    const float64x2_t xy = vmulq_f64(V.val[0], V.val[0]);
    const float64x1_t z  = vget_low_f64(V.val[1]);
    return XMDVectorReplicate(vaddvq_f64(xy) + vget_lane_f64(vmul_f64(z, z), 0));
#else
    return XMDVector3Dot(V, V);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3ReciprocalLengthEst(FXMDVECTOR V) noexcept
{
    return XMDVector3ReciprocalLength(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3ReciprocalLength(FXMDVECTOR V) noexcept
{
    return MathInternal::reciprocal_sqrt_replicated(XMDVector3LengthSq(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3LengthEst(FXMDVECTOR V) noexcept
{
    return XMDVector3Length(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Length(FXMDVECTOR V) noexcept
{
    return MathInternal::sqrt_replicated(XMDVector3LengthSq(V));
}

//------------------------------------------------------------------------------
// XMDVector3NormalizeEst multiplies by the reciprocal length without guarding zero or infinity.

inline XMDVECTOR XM_CALLCONV XMDVector3NormalizeEst(FXMDVECTOR V) noexcept
{
    return XMDVectorMultiply(V, XMDVector3ReciprocalLengthEst(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Normalize(FXMDVECTOR V) noexcept
{
    const XMDVECTOR lengthSq = XMDVector3LengthSq(V);
    XMDVECTOR       result   = XMDVectorDivide(V, MathInternal::sqrt_replicated(lengthSq));
    result                   = XMDVectorSelect(result, XMDVectorZero(), XMDVectorEqual(lengthSq, XMDVectorZero()));
    return XMDVectorSelect(result, XMDVectorSplatQNaN(), XMDVectorEqual(lengthSq, XMDVectorSplatInfinity()));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3ClampLength(FXMDVECTOR V, double LengthMin, double LengthMax) noexcept
{
    XMDVECTOR ClampMax = XMDVectorReplicate(LengthMax);
    XMDVECTOR ClampMin = XMDVectorReplicate(LengthMin);

    return XMDVector3ClampLengthV(V, ClampMin, ClampMax);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3ClampLengthV(FXMDVECTOR V, FXMDVECTOR LengthMin, FXMDVECTOR LengthMax) noexcept
{
    assert((XMDVectorGetY(LengthMin) == XMDVectorGetX(LengthMin)) && (XMDVectorGetZ(LengthMin) == XMDVectorGetX(LengthMin)));
    assert((XMDVectorGetY(LengthMax) == XMDVectorGetX(LengthMax)) && (XMDVectorGetZ(LengthMax) == XMDVectorGetX(LengthMax)));
    assert(XMDVector3GreaterOrEqual(LengthMin, XMDVectorZero()));
    assert(XMDVector3GreaterOrEqual(LengthMax, XMDVectorZero()));
    assert(XMDVector3GreaterOrEqual(LengthMax, LengthMin));
    return MathInternal::clamp_length(V, LengthMin, LengthMax, XMDVector3LengthSq(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Reflect(FXMDVECTOR Incident, FXMDVECTOR Normal) noexcept
{
    // Result = Incident - (2 * dot(Incident, Normal)) * Normal

    XMDVECTOR Result = XMDVector3Dot(Incident, Normal);
    Result           = XMDVectorAdd(Result, Result);
    Result           = XMDVectorNegativeMultiplySubtract(Result, Normal, Incident);

    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Refract(FXMDVECTOR Incident, FXMDVECTOR Normal, double RefractionIndex) noexcept
{
    XMDVECTOR Index = XMDVectorReplicate(RefractionIndex);
    return XMDVector3RefractV(Incident, Normal, Index);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3RefractV(FXMDVECTOR Incident, FXMDVECTOR Normal, FXMDVECTOR RefractionIndex) noexcept
{
    // Result = RefractionIndex * Incident - Normal * (RefractionIndex * dot(Incident, Normal) +
    // sqrt(1 - RefractionIndex * RefractionIndex * (1 - dot(Incident, Normal) * dot(Incident, Normal))))

    const XMDVECTOR Zero = XMDVectorZero();
    const XMDVECTOR One  = XMDVectorReplicate(1.0);

    XMDVECTOR IDotN = XMDVector3Dot(Incident, Normal);

    // R = 1.0 - RefractionIndex * RefractionIndex * (1.0 - IDotN * IDotN)
    XMDVECTOR R = XMDVectorNegativeMultiplySubtract(IDotN, IDotN, One);
    R           = XMDVectorMultiply(R, RefractionIndex);
    R           = XMDVectorNegativeMultiplySubtract(R, RefractionIndex, One);

    if (XMDVector4LessOrEqual(R, Zero))
    {
        // Total internal reflection
        return Zero;
    }
    else
    {
        // R = RefractionIndex * IDotN + sqrt(R)
        R = XMDVectorSqrt(R);
        R = XMDVectorMultiplyAdd(RefractionIndex, IDotN, R);

        // Result = RefractionIndex * Incident - Normal * R
        XMDVECTOR Result = XMDVectorMultiply(RefractionIndex, Incident);
        Result           = XMDVectorNegativeMultiplySubtract(Normal, R, Result);

        return Result;
    }
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Orthogonal(FXMDVECTOR V) noexcept
{
    XMDVECTOR Zero = XMDVectorZero();
    XMDVECTOR Z    = XMDVectorSplatZ(V);
    XMDVECTOR YZYY = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(V);

    XMDVECTOR NegativeV = XMDVectorSubtract(Zero, V);

    XMDVECTOR ZIsNegative    = XMDVectorLess(Z, Zero);
    XMDVECTOR YZYYIsNegative = XMDVectorLess(YZYY, Zero);

    XMDVECTOR S = XMDVectorAdd(YZYY, Z);
    XMDVECTOR D = XMDVectorSubtract(YZYY, Z);

    XMDVECTOR Select = XMDVectorEqualInt(ZIsNegative, YZYYIsNegative);

    XMDVECTOR R0 = XMDVectorPermute<XM_PERMUTE_1X, XM_PERMUTE_0X, XM_PERMUTE_0X, XM_PERMUTE_0X>(NegativeV, S);
    XMDVECTOR R1 = XMDVectorPermute<XM_PERMUTE_1X, XM_PERMUTE_0X, XM_PERMUTE_0X, XM_PERMUTE_0X>(V, D);

    return XMDVectorSelect(R1, R0, Select);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3AngleBetweenNormalsEst(FXMDVECTOR N1, FXMDVECTOR N2) noexcept
{
    XMDVECTOR Result = XMDVector3Dot(N1, N2);
    Result           = XMDVectorClamp(Result, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));
    Result           = MathInternal::acos_replicated(Result);
    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3AngleBetweenNormals(FXMDVECTOR N1, FXMDVECTOR N2) noexcept
{
    XMDVECTOR Result = XMDVector3Dot(N1, N2);
    Result           = XMDVectorClamp(Result, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));
    Result           = MathInternal::acos_replicated(Result);
    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3AngleBetweenVectors(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    XMDVECTOR L1 = XMDVector3ReciprocalLength(V1);
    XMDVECTOR L2 = XMDVector3ReciprocalLength(V2);

    XMDVECTOR Dot = XMDVector3Dot(V1, V2);

    L1 = XMDVectorMultiply(L1, L2);

    XMDVECTOR CosAngle = XMDVectorMultiply(Dot, L1);
    CosAngle           = XMDVectorClamp(CosAngle, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));

    return MathInternal::acos_replicated(CosAngle);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3LinePointDistance(FXMDVECTOR LinePoint1, FXMDVECTOR LinePoint2, FXMDVECTOR Point) noexcept
{
    // Given a vector PointVector from LinePoint1 to Point and a vector
    // LineVector from LinePoint1 to LinePoint2, the scaled distance
    // PointProjectionScale from LinePoint1 to the perpendicular projection
    // of PointVector onto the line is defined as:
    //
    //     PointProjectionScale = dot(PointVector, LineVector) / LengthSq(LineVector)

    XMDVECTOR PointVector = XMDVectorSubtract(Point, LinePoint1);
    XMDVECTOR LineVector  = XMDVectorSubtract(LinePoint2, LinePoint1);

    XMDVECTOR LengthSq = XMDVector3LengthSq(LineVector);

    XMDVECTOR PointProjectionScale = XMDVector3Dot(PointVector, LineVector);
    PointProjectionScale           = MathInternal::divide_replicated(PointProjectionScale, LengthSq);

    XMDVECTOR DistanceVector = XMDVectorMultiply(LineVector, PointProjectionScale);
    DistanceVector           = XMDVectorSubtract(PointVector, DistanceVector);

    return XMDVector3Length(DistanceVector);
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDVector3ComponentsFromNormal(XMDVECTOR* pParallel,
    XMDVECTOR*                                                                           pPerpendicular,
    FXMDVECTOR                                                                           V,
    FXMDVECTOR                                                                           Normal) noexcept
{
    assert(pParallel != nullptr);
    assert(pPerpendicular != nullptr);

    XMDVECTOR Scale = XMDVector3Dot(V, Normal);

    XMDVECTOR Parallel = XMDVectorMultiply(Normal, Scale);

    *pParallel      = Parallel;
    *pPerpendicular = XMDVectorSubtract(V, Parallel);
}

//------------------------------------------------------------------------------
// Transform a vector using a rotation expressed as a unit quaternion
inline XMDVECTOR XM_CALLCONV XMDVector3Rotate(FXMDVECTOR V, FXMDVECTOR RotationQuaternion) noexcept
{
    XMDVECTOR A      = XMDVectorSelect(g_XMDSelect1110.v, V, g_XMDSelect1110.v);
    XMDVECTOR Q      = XMDQuaternionConjugate(RotationQuaternion);
    XMDVECTOR Result = XMDQuaternionMultiply(Q, A);
    return XMDQuaternionMultiply(Result, RotationQuaternion);
}

//------------------------------------------------------------------------------
// Transform a vector using the inverse of a rotation expressed as a unit quaternion
inline XMDVECTOR XM_CALLCONV XMDVector3InverseRotate(FXMDVECTOR V, FXMDVECTOR RotationQuaternion) noexcept
{
    XMDVECTOR A      = XMDVectorSelect(g_XMDSelect1110.v, V, g_XMDSelect1110.v);
    XMDVECTOR Result = XMDQuaternionMultiply(RotationQuaternion, A);
    XMDVECTOR Q      = XMDQuaternionConjugate(RotationQuaternion);
    return XMDQuaternionMultiply(Result, Q);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Transform(FXMDVECTOR V, FXMDMATRIX M) noexcept
{
    XMDVECTOR Z = XMDVectorSplatZ(V);
    XMDVECTOR Y = XMDVectorSplatY(V);
    XMDVECTOR X = XMDVectorSplatX(V);

    XMDVECTOR Result = XMDVectorMultiplyAdd(Z, M.r[2], M.r[3]);
    Result           = XMDVectorMultiplyAdd(Y, M.r[1], Result);
    Result           = XMDVectorMultiplyAdd(X, M.r[0], Result);

    return Result;
}

//------------------------------------------------------------------------------

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015 26019, "PREfast noise: Esp:1307")
#endif

_Use_decl_annotations_ inline XMDOUBLE4* XM_CALLCONV XMDVector3TransformStream(XMDOUBLE4* pOutputStream,
    size_t                                                                                OutputStride,
    const XMDOUBLE3*                                                                      pInputStream,
    size_t                                                                                InputStride,
    size_t                                                                                VectorCount,
    FXMDMATRIX                                                                            M) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE3));
    assert(OutputStride >= sizeof(XMDOUBLE4));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE4));

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

    const XMDVECTOR row0 = M.r[0];
    const XMDVECTOR row1 = M.r[1];
    const XMDVECTOR row2 = M.r[2];
    const XMDVECTOR row3 = M.r[3];

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    if ((InputStride == sizeof(XMDOUBLE3)) && (OutputStride == sizeof(XMDOUBLE4)))
    {
        for (size_t j = VectorCount >> 1; j > 0; --j)
        {
            const float64x2x3_t V = vld3q_f64(reinterpret_cast<const double*>(pInputVector));
            pInputVector += sizeof(XMDOUBLE3) * 2;

            const float64x2_t X = V.val[0];
            const float64x2_t Y = V.val[1];
            const float64x2_t Z = V.val[2];

            float64x2x4_t R;
            R.val[0]
                = vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[0], 0), Z, row2.val[0], 0), Y, row1.val[0], 0),
                    X,
                    row0.val[0],
                    0);
            R.val[1]
                = vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[0], 1), Z, row2.val[0], 1), Y, row1.val[0], 1),
                    X,
                    row0.val[0],
                    1);
            R.val[2]
                = vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[1], 0), Z, row2.val[1], 0), Y, row1.val[1], 0),
                    X,
                    row0.val[1],
                    0);
            R.val[3]
                = vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[1], 1), Z, row2.val[1], 1), Y, row1.val[1], 1),
                    X,
                    row0.val[1],
                    1);
            vst4q_f64(reinterpret_cast<double*>(pOutputVector), R);
            pOutputVector += sizeof(XMDOUBLE4) * 2;
        }
        VectorCount &= 1;
    }
#endif

    for (size_t i = 0; i < VectorCount; i++)
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        XMDVECTOR Z = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 2);
        XMDVECTOR Y = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 1);
        XMDVECTOR X = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 0);
#else
        XMDVECTOR V = XMDLoadDouble3(reinterpret_cast<const XMDOUBLE3*>(pInputVector));
        XMDVECTOR Z = XMDVectorSplatZ(V);
        XMDVECTOR Y = XMDVectorSplatY(V);
        XMDVECTOR X = XMDVectorSplatX(V);
#endif

        XMDVECTOR Result = XMDVectorMultiplyAdd(Z, row2, row3);
        Result           = XMDVectorMultiplyAdd(Y, row1, Result);
        Result           = XMDVectorMultiplyAdd(X, row0, Result);

        XMDStoreDouble4(reinterpret_cast<XMDOUBLE4*>(pOutputVector), Result);

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3TransformCoord(FXMDVECTOR V, FXMDMATRIX M) noexcept
{
    XMDVECTOR Z = XMDVectorSplatZ(V);
    XMDVECTOR Y = XMDVectorSplatY(V);
    XMDVECTOR X = XMDVectorSplatX(V);

    XMDVECTOR Result = XMDVectorMultiplyAdd(Z, M.r[2], M.r[3]);
    Result           = XMDVectorMultiplyAdd(Y, M.r[1], Result);
    Result           = XMDVectorMultiplyAdd(X, M.r[0], Result);

    XMDVECTOR W = XMDVectorSplatW(Result);
    return XMDVectorDivide(Result, W);
}

//------------------------------------------------------------------------------

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015 26019, "PREfast noise: Esp:1307")
#endif

namespace MathInternal
{
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // The low and high halves handle the same positions in two pairs of packed XYZ points.
    inline void LoadFourXYZ(const double* p, __m256d& X, __m256d& Y, __m256d& Z) noexcept
    {
        const __m256d xy = _mm256_loadu2_m128d(p + 6, p);
        const __m256d zx = _mm256_loadu2_m128d(p + 8, p + 2);
        const __m256d yz = _mm256_loadu2_m128d(p + 10, p + 4);
        X                = _mm256_blend_pd(xy, zx, 0xA);
        Y                = _mm256_shuffle_pd(xy, yz, 0x5);
        Z                = _mm256_blend_pd(zx, yz, 0xA);
    }

    inline void XM_CALLCONV StoreFourXYZ(double* p, FXMDVECTOR X, FXMDVECTOR Y, FXMDVECTOR Z) noexcept
    {
        const __m256d xy = _mm256_unpacklo_pd(X, Y);
        const __m256d zx = _mm256_blend_pd(Z, X, 0xA);
        const __m256d yz = _mm256_unpackhi_pd(Y, Z);
        _mm256_storeu_pd(p, _mm256_permute2f128_pd(xy, zx, 0x20));
        _mm256_storeu_pd(p + 4, _mm256_blend_pd(yz, xy, 0xC));
        _mm256_storeu_pd(p + 8, _mm256_permute2f128_pd(zx, yz, 0x31));
    }
#endif

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_AVX_INTRINSICS_)
    enum class ViewportTransform
    {
        None,
        Project,
        Unproject
    };
#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    constexpr size_t Packed3Count = 2;
#else
    constexpr size_t Packed3Count = 4;
#endif

    // Scale screen coordinates before unprojecting. Projection scales after the homogeneous divide.
    template<ViewportTransform Mode>
    inline size_t XM_CALLCONV TransformPacked3(uint8_t* pOutputVector,
        const uint8_t*                                  pInputVector,
        size_t                                          VectorCount,
        FXMDMATRIX                                      M,
        FXMDVECTOR                                      Scale,
        FXMDVECTOR                                      Offset) noexcept
    {
        const XMDVECTOR row0 = M.r[0];
        const XMDVECTOR row1 = M.r[1];
        const XMDVECTOR row2 = M.r[2];
        const XMDVECTOR row3 = M.r[3];
#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
        for (size_t j = VectorCount >> 1; j > 0; --j)
        {
            const float64x2x3_t V = vld3q_f64(reinterpret_cast<const double*>(pInputVector));
            pInputVector += sizeof(XMDOUBLE3) * 2;

            float64x2_t X = V.val[0];
            float64x2_t Y = V.val[1];
            float64x2_t Z = V.val[2];
            if (Mode == ViewportTransform::Unproject)
            {
                X = vfmaq_laneq_f64(vdupq_laneq_f64(Offset.val[0], 0), X, Scale.val[0], 0);
                Y = vfmaq_laneq_f64(vdupq_laneq_f64(Offset.val[0], 1), Y, Scale.val[0], 1);
                Z = vfmaq_laneq_f64(vdupq_laneq_f64(Offset.val[1], 0), Z, Scale.val[1], 0);
            }

            float64x2_t vX = vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[0], 0), Z, row2.val[0], 0);
            vX             = vfmaq_laneq_f64(vX, Y, row1.val[0], 0);
            vX             = vfmaq_laneq_f64(vX, X, row0.val[0], 0);

            float64x2_t vY = vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[0], 1), Z, row2.val[0], 1);
            vY             = vfmaq_laneq_f64(vY, Y, row1.val[0], 1);
            vY             = vfmaq_laneq_f64(vY, X, row0.val[0], 1);

            float64x2_t vZ = vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[1], 0), Z, row2.val[1], 0);
            vZ             = vfmaq_laneq_f64(vZ, Y, row1.val[1], 0);
            vZ             = vfmaq_laneq_f64(vZ, X, row0.val[1], 0);

            float64x2_t vW = vfmaq_laneq_f64(vdupq_laneq_f64(row3.val[1], 1), Z, row2.val[1], 1);
            vW             = vfmaq_laneq_f64(vW, Y, row1.val[1], 1);
            vW             = vfmaq_laneq_f64(vW, X, row0.val[1], 1);

            float64x2x3_t R;
            R.val[0] = vdivq_f64(vX, vW);
            R.val[1] = vdivq_f64(vY, vW);
            R.val[2] = vdivq_f64(vZ, vW);
            if (Mode == ViewportTransform::Project)
            {
                R.val[0] = vfmaq_laneq_f64(vdupq_laneq_f64(Offset.val[0], 0), R.val[0], Scale.val[0], 0);
                R.val[1] = vfmaq_laneq_f64(vdupq_laneq_f64(Offset.val[0], 1), R.val[1], Scale.val[0], 1);
                R.val[2] = vfmaq_laneq_f64(vdupq_laneq_f64(Offset.val[1], 0), R.val[2], Scale.val[1], 0);
            }
            vst3q_f64(reinterpret_cast<double*>(pOutputVector), R);
            pOutputVector += sizeof(XMDOUBLE3) * 2;
        }
        return VectorCount - (VectorCount & 1);
#else
        const XMDVECTOR m00 = XMDVectorSplatX(row0);
        const XMDVECTOR m01 = XMDVectorSplatY(row0);
        const XMDVECTOR m02 = XMDVectorSplatZ(row0);
        const XMDVECTOR m10 = XMDVectorSplatX(row1);
        const XMDVECTOR m11 = XMDVectorSplatY(row1);
        const XMDVECTOR m12 = XMDVectorSplatZ(row1);
        const XMDVECTOR m20 = XMDVectorSplatX(row2);
        const XMDVECTOR m21 = XMDVectorSplatY(row2);
        const XMDVECTOR m22 = XMDVectorSplatZ(row2);
        const XMDVECTOR m03 = XMDVectorSplatW(row0);
        const XMDVECTOR m13 = XMDVectorSplatW(row1);
        const XMDVECTOR m23 = XMDVectorSplatW(row2);
        const XMDVECTOR m30 = XMDVectorSplatX(row3);
        const XMDVECTOR m31 = XMDVectorSplatY(row3);
        const XMDVECTOR m32 = XMDVectorSplatZ(row3);
        const XMDVECTOR m33 = XMDVectorSplatW(row3);

        for (size_t j = VectorCount >> 2; j > 0; --j)
        {
            __m256d X, Y, Z;
            LoadFourXYZ(reinterpret_cast<const double*>(pInputVector), X, Y, Z);
            pInputVector += sizeof(XMDOUBLE3) * 4;

            if (Mode == ViewportTransform::Unproject)
            {
                X = XM256_FMADD_PD(X, XMDVectorSplatX(Scale), XMDVectorSplatX(Offset));
                Y = XM256_FMADD_PD(Y, XMDVectorSplatY(Scale), XMDVectorSplatY(Offset));
                Z = XM256_FMADD_PD(Z, XMDVectorSplatZ(Scale), XMDVectorSplatZ(Offset));
            }

            __m256d vX = XM256_FMADD_PD(Z, m20, m30);
            __m256d vY = XM256_FMADD_PD(Z, m21, m31);
            __m256d vZ = XM256_FMADD_PD(Z, m22, m32);
            __m256d vW = XM256_FMADD_PD(Z, m23, m33);

            vX = XM256_FMADD_PD(Y, m10, vX);
            vY = XM256_FMADD_PD(Y, m11, vY);
            vZ = XM256_FMADD_PD(Y, m12, vZ);
            vW = XM256_FMADD_PD(Y, m13, vW);

            vX = XM256_FMADD_PD(X, m00, vX);
            vY = XM256_FMADD_PD(X, m01, vY);
            vZ = XM256_FMADD_PD(X, m02, vZ);
            vW = XM256_FMADD_PD(X, m03, vW);

            vX = _mm256_div_pd(vX, vW);
            vY = _mm256_div_pd(vY, vW);
            vZ = _mm256_div_pd(vZ, vW);

            if (Mode == ViewportTransform::Project)
            {
                vX = XM256_FMADD_PD(vX, XMDVectorSplatX(Scale), XMDVectorSplatX(Offset));
                vY = XM256_FMADD_PD(vY, XMDVectorSplatY(Scale), XMDVectorSplatY(Offset));
                vZ = XM256_FMADD_PD(vZ, XMDVectorSplatZ(Scale), XMDVectorSplatZ(Offset));
            }
            StoreFourXYZ(reinterpret_cast<double*>(pOutputVector), vX, vY, vZ);
            pOutputVector += sizeof(XMDOUBLE3) * 4;
        }
        return VectorCount - (VectorCount & 3);
#endif
    }
#endif
} // namespace MathInternal

_Use_decl_annotations_ inline XMDOUBLE3* XM_CALLCONV XMDVector3TransformCoordStream(XMDOUBLE3* pOutputStream,
    size_t                                                                                     OutputStride,
    const XMDOUBLE3*                                                                           pInputStream,
    size_t                                                                                     InputStride,
    size_t                                                                                     VectorCount,
    FXMDMATRIX                                                                                 M) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE3));
    assert(OutputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE3));

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

    const XMDVECTOR row0 = M.r[0];
    const XMDVECTOR row1 = M.r[1];
    const XMDVECTOR row2 = M.r[2];
    const XMDVECTOR row3 = M.r[3];

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_AVX_INTRINSICS_)
    if (VectorCount >= MathInternal::Packed3Count && InputStride == sizeof(XMDOUBLE3) && OutputStride == sizeof(XMDOUBLE3))
    {
        const size_t processed = MathInternal::TransformPacked3<MathInternal::ViewportTransform::None>(pOutputVector,
            pInputVector,
            VectorCount,
            M,
            g_XMDZero.v,
            g_XMDZero.v);
        pInputVector += processed * sizeof(XMDOUBLE3);
        pOutputVector += processed * sizeof(XMDOUBLE3);
        VectorCount -= processed;
    }
#endif

    for (size_t i = 0; i < VectorCount; i++)
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        XMDVECTOR Z = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 2);
        XMDVECTOR Y = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 1);
        XMDVECTOR X = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 0);
#else
        XMDVECTOR V = XMDLoadDouble3(reinterpret_cast<const XMDOUBLE3*>(pInputVector));
        XMDVECTOR Z = XMDVectorSplatZ(V);
        XMDVECTOR Y = XMDVectorSplatY(V);
        XMDVECTOR X = XMDVectorSplatX(V);
#endif

        XMDVECTOR Result = XMDVectorMultiplyAdd(Z, row2, row3);
        Result           = XMDVectorMultiplyAdd(Y, row1, Result);
        Result           = XMDVectorMultiplyAdd(X, row0, Result);

        XMDVECTOR W = XMDVectorSplatW(Result);

        Result = XMDVectorDivide(Result, W);

        XMDStoreDouble3(reinterpret_cast<XMDOUBLE3*>(pOutputVector), Result);

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3TransformNormal(FXMDVECTOR V, FXMDMATRIX M) noexcept
{
    XMDVECTOR Z = XMDVectorSplatZ(V);
    XMDVECTOR Y = XMDVectorSplatY(V);
    XMDVECTOR X = XMDVectorSplatX(V);

    XMDVECTOR Result = XMDVectorMultiply(Z, M.r[2]);
    Result           = XMDVectorMultiplyAdd(Y, M.r[1], Result);
    Result           = XMDVectorMultiplyAdd(X, M.r[0], Result);

    return Result;
}

//------------------------------------------------------------------------------

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015 26019, "PREfast noise: Esp:1307")
#endif

_Use_decl_annotations_ inline XMDOUBLE3* XM_CALLCONV XMDVector3TransformNormalStream(XMDOUBLE3* pOutputStream,
    size_t                                                                                      OutputStride,
    const XMDOUBLE3*                                                                            pInputStream,
    size_t                                                                                      InputStride,
    size_t                                                                                      VectorCount,
    FXMDMATRIX                                                                                  M) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE3));
    assert(OutputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE3));

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

    const XMDVECTOR row0 = M.r[0];
    const XMDVECTOR row1 = M.r[1];
    const XMDVECTOR row2 = M.r[2];

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    if ((InputStride == sizeof(XMDOUBLE3)) && (OutputStride == sizeof(XMDOUBLE3)))
    {
        for (size_t j = VectorCount >> 1; j > 0; --j)
        {
            const float64x2x3_t V = vld3q_f64(reinterpret_cast<const double*>(pInputVector));
            pInputVector += sizeof(XMDOUBLE3) * 2;

            const float64x2_t X = V.val[0];
            const float64x2_t Y = V.val[1];
            const float64x2_t Z = V.val[2];

            float64x2x3_t R;
            R.val[0] = vfmaq_laneq_f64(vfmaq_laneq_f64(vmulq_laneq_f64(Z, row2.val[0], 0), Y, row1.val[0], 0), X, row0.val[0], 0);
            R.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(vmulq_laneq_f64(Z, row2.val[0], 1), Y, row1.val[0], 1), X, row0.val[0], 1);
            R.val[2] = vfmaq_laneq_f64(vfmaq_laneq_f64(vmulq_laneq_f64(Z, row2.val[1], 0), Y, row1.val[1], 0), X, row0.val[1], 0);
            vst3q_f64(reinterpret_cast<double*>(pOutputVector), R);
            pOutputVector += sizeof(XMDOUBLE3) * 2;
        }
        VectorCount &= 1;
    }
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    if ((InputStride == sizeof(XMDOUBLE3)) && (OutputStride == sizeof(XMDOUBLE3)))
    {
        const size_t four = VectorCount >> 2;
        if (four > 0)
        {
            const XMDVECTOR m00 = XMDVectorSplatX(row0);
            const XMDVECTOR m01 = XMDVectorSplatY(row0);
            const XMDVECTOR m02 = XMDVectorSplatZ(row0);
            const XMDVECTOR m10 = XMDVectorSplatX(row1);
            const XMDVECTOR m11 = XMDVectorSplatY(row1);
            const XMDVECTOR m12 = XMDVectorSplatZ(row1);
            const XMDVECTOR m20 = XMDVectorSplatX(row2);
            const XMDVECTOR m21 = XMDVectorSplatY(row2);
            const XMDVECTOR m22 = XMDVectorSplatZ(row2);

            for (size_t j = four; j > 0; --j)
            {
                __m256d X, Y, Z;
                MathInternal::LoadFourXYZ(reinterpret_cast<const double*>(pInputVector), X, Y, Z);
                pInputVector += sizeof(XMDOUBLE3) * 4;

                const __m256d vX = XM256_FMADD_PD(X, m00, XM256_FMADD_PD(Y, m10, _mm256_mul_pd(Z, m20)));
                const __m256d vY = XM256_FMADD_PD(X, m01, XM256_FMADD_PD(Y, m11, _mm256_mul_pd(Z, m21)));
                const __m256d vZ = XM256_FMADD_PD(X, m02, XM256_FMADD_PD(Y, m12, _mm256_mul_pd(Z, m22)));

                MathInternal::StoreFourXYZ(reinterpret_cast<double*>(pOutputVector), vX, vY, vZ);
                pOutputVector += sizeof(XMDOUBLE3) * 4;
            }
            VectorCount &= 3;
        }
    }
#endif

    for (size_t i = 0; i < VectorCount; i++)
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        XMDVECTOR Z = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 2);
        XMDVECTOR Y = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 1);
        XMDVECTOR X = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 0);
#else
        XMDVECTOR V = XMDLoadDouble3(reinterpret_cast<const XMDOUBLE3*>(pInputVector));
        XMDVECTOR Z = XMDVectorSplatZ(V);
        XMDVECTOR Y = XMDVectorSplatY(V);
        XMDVECTOR X = XMDVectorSplatX(V);
#endif

        XMDVECTOR Result = XMDVectorMultiply(Z, row2);
        Result           = XMDVectorMultiplyAdd(Y, row1, Result);
        Result           = XMDVectorMultiplyAdd(X, row0, Result);

        XMDStoreDouble3(reinterpret_cast<XMDOUBLE3*>(pOutputVector), Result);

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Project(FXMDVECTOR V,
    double                                                ViewportX,
    double                                                ViewportY,
    double                                                ViewportWidth,
    double                                                ViewportHeight,
    double                                                ViewportMinZ,
    double                                                ViewportMaxZ,
    FXMDMATRIX                                            Projection,
    CXMDMATRIX                                            View,
    CXMDMATRIX                                            World) noexcept
{
    const double HalfViewportWidth  = ViewportWidth * 0.5;
    const double HalfViewportHeight = ViewportHeight * 0.5;

    XMDVECTOR Scale  = XMDVectorSet(HalfViewportWidth, -HalfViewportHeight, ViewportMaxZ - ViewportMinZ, 0.0);
    XMDVECTOR Offset = XMDVectorSet(ViewportX + HalfViewportWidth, ViewportY + HalfViewportHeight, ViewportMinZ, 0.0);

    XMDMATRIX Transform = XMDMatrixMultiply(World, View);
    Transform           = XMDMatrixMultiply(Transform, Projection);

    XMDVECTOR Result = XMDVector3TransformCoord(V, Transform);

    Result = XMDVectorMultiplyAdd(Result, Scale, Offset);

    return Result;
}

//------------------------------------------------------------------------------

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015 26019, "PREfast noise: Esp:1307")
#endif

_Use_decl_annotations_ inline XMDOUBLE3* XM_CALLCONV XMDVector3ProjectStream(XMDOUBLE3* pOutputStream,
    size_t                                                                              OutputStride,
    const XMDOUBLE3*                                                                    pInputStream,
    size_t                                                                              InputStride,
    size_t                                                                              VectorCount,
    double                                                                              ViewportX,
    double                                                                              ViewportY,
    double                                                                              ViewportWidth,
    double                                                                              ViewportHeight,
    double                                                                              ViewportMinZ,
    double                                                                              ViewportMaxZ,
    FXMDMATRIX                                                                          Projection,
    CXMDMATRIX                                                                          View,
    CXMDMATRIX                                                                          World) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE3));

    assert(OutputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE3));

    const double HalfViewportWidth  = ViewportWidth * 0.5;
    const double HalfViewportHeight = ViewportHeight * 0.5;

    XMDVECTOR Scale  = XMDVectorSet(HalfViewportWidth, -HalfViewportHeight, ViewportMaxZ - ViewportMinZ, 1.0);
    XMDVECTOR Offset = XMDVectorSet(ViewportX + HalfViewportWidth, ViewportY + HalfViewportHeight, ViewportMinZ, 0.0);

    XMDMATRIX Transform = XMDMatrixMultiply(World, View);
    Transform           = XMDMatrixMultiply(Transform, Projection);

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_AVX_INTRINSICS_)
    if (VectorCount >= MathInternal::Packed3Count && InputStride == sizeof(XMDOUBLE3) && OutputStride == sizeof(XMDOUBLE3))
    {
        const size_t processed = MathInternal::TransformPacked3<MathInternal::ViewportTransform::Project>(pOutputVector,
            pInputVector,
            VectorCount,
            Transform,
            Scale,
            Offset);
        pInputVector += processed * sizeof(XMDOUBLE3);
        pOutputVector += processed * sizeof(XMDOUBLE3);
        VectorCount -= processed;
    }
#endif

    for (size_t i = 0; i < VectorCount; i++)
    {
        XMDVECTOR V = XMDLoadDouble3(reinterpret_cast<const XMDOUBLE3*>(pInputVector));

        XMDVECTOR Result = XMDVector3TransformCoord(V, Transform);
        Result           = XMDVectorMultiplyAdd(Result, Scale, Offset);

        XMDStoreDouble3(reinterpret_cast<XMDOUBLE3*>(pOutputVector), Result);

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector3Unproject(FXMDVECTOR V,
    double                                                  ViewportX,
    double                                                  ViewportY,
    double                                                  ViewportWidth,
    double                                                  ViewportHeight,
    double                                                  ViewportMinZ,
    double                                                  ViewportMaxZ,
    FXMDMATRIX                                              Projection,
    CXMDMATRIX                                              View,
    CXMDMATRIX                                              World) noexcept
{
    static const XMDVECTORF64 D = { { { -1.0, 1.0, 0.0, 0.0 } } };

    XMDVECTOR Scale = XMDVectorSet(ViewportWidth * 0.5, -ViewportHeight * 0.5, ViewportMaxZ - ViewportMinZ, 1.0);
    Scale           = XMDVectorReciprocal(Scale);

    XMDVECTOR Offset = XMDVectorSet(-ViewportX, -ViewportY, -ViewportMinZ, 0.0);
    Offset           = XMDVectorMultiplyAdd(Scale, Offset, D.v);

    XMDMATRIX Transform = XMDMatrixMultiply(World, View);
    Transform           = XMDMatrixMultiply(Transform, Projection);
    Transform           = XMDMatrixInverse(nullptr, Transform);

    XMDVECTOR Result = XMDVectorMultiplyAdd(V, Scale, Offset);

    return XMDVector3TransformCoord(Result, Transform);
}

//------------------------------------------------------------------------------

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015 26019, "PREfast noise: Esp:1307")
#endif

_Use_decl_annotations_ inline XMDOUBLE3* XM_CALLCONV XMDVector3UnprojectStream(XMDOUBLE3* pOutputStream,
    size_t                                                                                OutputStride,
    const XMDOUBLE3*                                                                      pInputStream,
    size_t                                                                                InputStride,
    size_t                                                                                VectorCount,
    double                                                                                ViewportX,
    double                                                                                ViewportY,
    double                                                                                ViewportWidth,
    double                                                                                ViewportHeight,
    double                                                                                ViewportMinZ,
    double                                                                                ViewportMaxZ,
    FXMDMATRIX                                                                            Projection,
    CXMDMATRIX                                                                            View,
    CXMDMATRIX                                                                            World) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE3));

    assert(OutputStride >= sizeof(XMDOUBLE3));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE3));

    static const XMDVECTORF64 D = { { { -1.0, 1.0, 0.0, 0.0 } } };

    XMDVECTOR Scale = XMDVectorSet(ViewportWidth * 0.5, -ViewportHeight * 0.5, ViewportMaxZ - ViewportMinZ, 1.0);
    Scale           = XMDVectorReciprocal(Scale);

    XMDVECTOR Offset = XMDVectorSet(-ViewportX, -ViewportY, -ViewportMinZ, 0.0);
    Offset           = XMDVectorMultiplyAdd(Scale, Offset, D.v);

    XMDMATRIX Transform = XMDMatrixMultiply(World, View);
    Transform           = XMDMatrixMultiply(Transform, Projection);
    Transform           = XMDMatrixInverse(nullptr, Transform);

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_AVX_INTRINSICS_)
    if (VectorCount >= MathInternal::Packed3Count && InputStride == sizeof(XMDOUBLE3) && OutputStride == sizeof(XMDOUBLE3))
    {
        const size_t processed = MathInternal::TransformPacked3<MathInternal::ViewportTransform::Unproject>(pOutputVector,
            pInputVector,
            VectorCount,
            Transform,
            Scale,
            Offset);
        pInputVector += processed * sizeof(XMDOUBLE3);
        pOutputVector += processed * sizeof(XMDOUBLE3);
        VectorCount -= processed;
    }
#endif

    for (size_t i = 0; i < VectorCount; i++)
    {
        XMDVECTOR V = XMDLoadDouble3(reinterpret_cast<const XMDOUBLE3*>(pInputVector));

        XMDVECTOR Result = XMDVectorMultiplyAdd(V, Scale, Offset);

        Result = XMDVector3TransformCoord(Result, Transform);

        XMDStoreDouble3(reinterpret_cast<XMDOUBLE3*>(pOutputVector), Result);

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

/****************************************************************************
 *
 * 4D Vector
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
// Comparison operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4Equal(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] == V2.vector4_f64[0]) && (V1.vector4_f64[1] == V2.vector4_f64[1])
                && (V1.vector4_f64[2] == V2.vector4_f64[2]) && (V1.vector4_f64[3] == V2.vector4_f64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_all_full(XMDVectorEqual(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR == 0xF;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector4EqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    uint32_t CR = 0;

    if ((V1.vector4_f64[0] == V2.vector4_f64[0]) && (V1.vector4_f64[1] == V2.vector4_f64[1]) && (V1.vector4_f64[2] == V2.vector4_f64[2])
        && (V1.vector4_f64[3] == V2.vector4_f64[3]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_f64[0] != V2.vector4_f64[0]) && (V1.vector4_f64[1] != V2.vector4_f64[1])
             && (V1.vector4_f64[2] != V2.vector4_f64[2]) && (V1.vector4_f64[3] != V2.vector4_f64[3]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(MathInternal::XMDMaskBits(XMDVectorEqual(V1, V2)), 0xF);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    if (CR == 0xFFFFFFFFFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    if (CR == 0xF)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4EqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_u64[0] == V2.vector4_u64[0]) && (V1.vector4_u64[1] == V2.vector4_u64[1])
                && (V1.vector4_u64[2] == V2.vector4_u64[2]) && (V1.vector4_u64[3] == V2.vector4_u64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_all_full(XMDVectorEqualInt(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR == 0xF;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector4EqualIntR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t CR = 0;
    if (V1.vector4_u64[0] == V2.vector4_u64[0] && V1.vector4_u64[1] == V2.vector4_u64[1] && V1.vector4_u64[2] == V2.vector4_u64[2]
        && V1.vector4_u64[3] == V2.vector4_u64[3])
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if (V1.vector4_u64[0] != V2.vector4_u64[0] && V1.vector4_u64[1] != V2.vector4_u64[1] && V1.vector4_u64[2] != V2.vector4_u64[2]
             && V1.vector4_u64[3] != V2.vector4_u64[3])
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(MathInternal::XMDMaskBits(XMDVectorEqualInt(V1, V2)), 0xF);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    if (CR == 0xFFFFFFFFFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    if (CR == 0xF)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4NearEqual(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Epsilon) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    double dx, dy, dz, dw;

    dx = fabs(V1.vector4_f64[0] - V2.vector4_f64[0]);
    dy = fabs(V1.vector4_f64[1] - V2.vector4_f64[1]);
    dz = fabs(V1.vector4_f64[2] - V2.vector4_f64[2]);
    dw = fabs(V1.vector4_f64[3] - V2.vector4_f64[3]);
    return (((dx <= Epsilon.vector4_f64[0]) && (dy <= Epsilon.vector4_f64[1]) && (dz <= Epsilon.vector4_f64[2])
                && (dw <= Epsilon.vector4_f64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_all_full(XMDVectorNearEqual(V1, V2, Epsilon));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNearEqual(V1, V2, Epsilon);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNearEqual(V1, V2, Epsilon);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR == 0xF;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4NotEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] != V2.vector4_f64[0]) || (V1.vector4_f64[1] != V2.vector4_f64[1])
                || (V1.vector4_f64[2] != V2.vector4_f64[2]) || (V1.vector4_f64[3] != V2.vector4_f64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_any_full(XMDVectorNotEqual(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4NotEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_u64[0] != V2.vector4_u64[0]) || (V1.vector4_u64[1] != V2.vector4_u64[1])
                || (V1.vector4_u64[2] != V2.vector4_u64[2]) || (V1.vector4_u64[3] != V2.vector4_u64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_any_full(XMDVectorNotEqualInt(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqualInt(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorNotEqualInt(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4Greater(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] > V2.vector4_f64[0]) && (V1.vector4_f64[1] > V2.vector4_f64[1]) && (V1.vector4_f64[2] > V2.vector4_f64[2])
                && (V1.vector4_f64[3] > V2.vector4_f64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_all_full(XMDVectorGreater(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR == 0xF;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector4GreaterR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t CR = 0;
    if (V1.vector4_f64[0] > V2.vector4_f64[0] && V1.vector4_f64[1] > V2.vector4_f64[1] && V1.vector4_f64[2] > V2.vector4_f64[2]
        && V1.vector4_f64[3] > V2.vector4_f64[3])
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if (V1.vector4_f64[0] <= V2.vector4_f64[0] && V1.vector4_f64[1] <= V2.vector4_f64[1] && V1.vector4_f64[2] <= V2.vector4_f64[2]
             && V1.vector4_f64[3] <= V2.vector4_f64[3])
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(MathInternal::XMDMaskBits(XMDVectorGreater(V1, V2)), 0xF);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    if (CR == 0xFFFFFFFFFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreater(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    if (CR == 0xF)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4GreaterOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] >= V2.vector4_f64[0]) && (V1.vector4_f64[1] >= V2.vector4_f64[1])
                && (V1.vector4_f64[2] >= V2.vector4_f64[2]) && (V1.vector4_f64[3] >= V2.vector4_f64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_all_full(XMDVectorGreaterOrEqual(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR == 0xF;
#endif
}

//------------------------------------------------------------------------------
inline uint32_t XM_CALLCONV XMDVector4GreaterOrEqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t CR = 0;
    if ((V1.vector4_f64[0] >= V2.vector4_f64[0]) && (V1.vector4_f64[1] >= V2.vector4_f64[1]) && (V1.vector4_f64[2] >= V2.vector4_f64[2])
        && (V1.vector4_f64[3] >= V2.vector4_f64[3]))
    {
        CR = XM_CRMASK_CR6TRUE;
    }
    else if ((V1.vector4_f64[0] < V2.vector4_f64[0]) && (V1.vector4_f64[1] < V2.vector4_f64[1]) && (V1.vector4_f64[2] < V2.vector4_f64[2])
             && (V1.vector4_f64[3] < V2.vector4_f64[3]))
    {
        CR = XM_CRMASK_CR6FALSE;
    }
    return CR;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::XMComparisonRecord(MathInternal::XMDMaskBits(XMDVectorGreaterOrEqual(V1, V2)), 0xF);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    if (CR == 0xFFFFFFFFFFFFFFFFULL)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorGreaterOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    if (CR == 0xF)
        return XM_CRMASK_CR6TRUE;
    if (CR == 0)
        return XM_CRMASK_CR6FALSE;
    return 0;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4Less(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] < V2.vector4_f64[0]) && (V1.vector4_f64[1] < V2.vector4_f64[1]) && (V1.vector4_f64[2] < V2.vector4_f64[2])
                && (V1.vector4_f64[3] < V2.vector4_f64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_all_full(XMDVectorLess(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLess(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLess(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR == 0xF;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4LessOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V1.vector4_f64[0] <= V2.vector4_f64[0]) && (V1.vector4_f64[1] <= V2.vector4_f64[1])
                && (V1.vector4_f64[2] <= V2.vector4_f64[2]) && (V1.vector4_f64[3] <= V2.vector4_f64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_all_full(XMDVectorLessOrEqual(V1, V2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLessOrEqual(V1, V2);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorLessOrEqual(V1, V2);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR == 0xF;
#endif
}

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4InBounds(FXMDVECTOR V, FXMDVECTOR Bounds) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return (((V.vector4_f64[0] <= Bounds.vector4_f64[0] && V.vector4_f64[0] >= -Bounds.vector4_f64[0])
                && (V.vector4_f64[1] <= Bounds.vector4_f64[1] && V.vector4_f64[1] >= -Bounds.vector4_f64[1])
                && (V.vector4_f64[2] <= Bounds.vector4_f64[2] && V.vector4_f64[2] >= -Bounds.vector4_f64[2])
                && (V.vector4_f64[3] <= Bounds.vector4_f64[3] && V.vector4_f64[3] >= -Bounds.vector4_f64[3]))
            != 0);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_all_full(XMDVectorInBounds(V, Bounds));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorInBounds(V, Bounds);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR == 0xFFFFFFFFFFFFFFFFULL;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorInBounds(V, Bounds);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR == 0xF;
#endif
}

//------------------------------------------------------------------------------
#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(push)
#pragma float_control(precise, on)
#endif
inline bool XM_CALLCONV XMDVector4IsNaN(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const XMDVECTOR mask = XMDVectorIsNaN(V);
    return (mask.vector4_u64[0] | mask.vector4_u64[1] | mask.vector4_u64[2] | mask.vector4_u64[3]) != 0;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_any_full(XMDVectorIsNaN(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsNaN(V);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsNaN(V);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR != 0;
#endif
}
#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(pop)
#endif

//------------------------------------------------------------------------------
inline bool XM_CALLCONV XMDVector4IsInfinite(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const XMDVECTOR mask = XMDVectorIsInfinite(V);
    return (mask.vector4_u64[0] | mask.vector4_u64[1] | mask.vector4_u64[2] | mask.vector4_u64[3]) != 0;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return MathInternal::mask_any_full(XMDVectorIsInfinite(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsInfinite(V);
    uint64_t  CR    = MathInternal::XMDPackComparisonMask(vTemp) & 0xFFFFFFFFFFFFFFFFULL;
    return CR != 0;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDVECTOR vTemp = XMDVectorIsInfinite(V);
    int       CR    = _mm256_movemask_pd(vTemp) & 0xF;
    return CR != 0;
#endif
}

//------------------------------------------------------------------------------
// Computation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDVector4Dot(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result;
    Result.f[0] = Result.f[1] = Result.f[2] = Result.f[3] = V1.vector4_f64[0] * V2.vector4_f64[0] + V1.vector4_f64[1] * V2.vector4_f64[1]
                                                            + V1.vector4_f64[2] * V2.vector4_f64[2] + V1.vector4_f64[3] * V2.vector4_f64[3];
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR product = XMDVectorMultiply(V1, V2);
    const v128_t    pairs   = wasm_f64x2_add(product.val[0], product.val[1]);
    const v128_t    sum     = wasm_f64x2_add(pairs, wasm_i64x2_shuffle(pairs, pairs, 1, 0));
    return XMDVECTOR{ { sum, sum } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const float64x2_t lo      = vmulq_f64(V1.val[0], V2.val[0]);
    const float64x2_t hi      = vmulq_f64(V1.val[1], V2.val[1]);
    const float64x2_t partial = vaddq_f64(lo, hi);
    const float64x2_t sum     = vpaddq_f64(partial, partial);
    return XMDVECTOR{ { sum, sum } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d product = _mm256_mul_pd(V1, V2);
    const __m128d partial = _mm_add_pd(_mm256_castpd256_pd128(product), _mm256_extractf128_pd(product, 1));
    const __m128d sum     = _mm_add_pd(partial, _mm_shuffle_pd(partial, partial, 0x1));
    return MathInternal::replicate_m128d_to_m256d(sum);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4Cross(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR V3) noexcept
{
    // [ ((v2.z*v3.w-v2.w*v3.z)*v1.y)-((v2.y*v3.w-v2.w*v3.y)*v1.z)+((v2.y*v3.z-v2.z*v3.y)*v1.w),
    //   ((v2.w*v3.z-v2.z*v3.w)*v1.x)-((v2.w*v3.x-v2.x*v3.w)*v1.z)+((v2.z*v3.x-v2.x*v3.z)*v1.w),
    //   ((v2.y*v3.w-v2.w*v3.y)*v1.x)-((v2.x*v3.w-v2.w*v3.x)*v1.y)+((v2.x*v3.y-v2.y*v3.x)*v1.w),
    //   ((v2.z*v3.y-v2.y*v3.z)*v1.x)-((v2.z*v3.x-v2.x*v3.z)*v1.y)+((v2.y*v3.x-v2.x*v3.y)*v1.z) ]

#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTORF64 Result = { { {
        (((V2.vector4_f64[2] * V3.vector4_f64[3]) - (V2.vector4_f64[3] * V3.vector4_f64[2])) * V1.vector4_f64[1])
            - (((V2.vector4_f64[1] * V3.vector4_f64[3]) - (V2.vector4_f64[3] * V3.vector4_f64[1])) * V1.vector4_f64[2])
            + (((V2.vector4_f64[1] * V3.vector4_f64[2]) - (V2.vector4_f64[2] * V3.vector4_f64[1])) * V1.vector4_f64[3]),
        (((V2.vector4_f64[3] * V3.vector4_f64[2]) - (V2.vector4_f64[2] * V3.vector4_f64[3])) * V1.vector4_f64[0])
            - (((V2.vector4_f64[3] * V3.vector4_f64[0]) - (V2.vector4_f64[0] * V3.vector4_f64[3])) * V1.vector4_f64[2])
            + (((V2.vector4_f64[2] * V3.vector4_f64[0]) - (V2.vector4_f64[0] * V3.vector4_f64[2])) * V1.vector4_f64[3]),
        (((V2.vector4_f64[1] * V3.vector4_f64[3]) - (V2.vector4_f64[3] * V3.vector4_f64[1])) * V1.vector4_f64[0])
            - (((V2.vector4_f64[0] * V3.vector4_f64[3]) - (V2.vector4_f64[3] * V3.vector4_f64[0])) * V1.vector4_f64[1])
            + (((V2.vector4_f64[0] * V3.vector4_f64[1]) - (V2.vector4_f64[1] * V3.vector4_f64[0])) * V1.vector4_f64[3]),
        (((V2.vector4_f64[2] * V3.vector4_f64[1]) - (V2.vector4_f64[1] * V3.vector4_f64[2])) * V1.vector4_f64[0])
            - (((V2.vector4_f64[2] * V3.vector4_f64[0]) - (V2.vector4_f64[0] * V3.vector4_f64[2])) * V1.vector4_f64[1])
            + (((V2.vector4_f64[1] * V3.vector4_f64[0]) - (V2.vector4_f64[0] * V3.vector4_f64[1])) * V1.vector4_f64[2]),
    } } };
    return Result.v;

#else
    XMDVECTOR result = XMDVectorMultiply(XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Y, XM_SWIZZLE_Z>(V2),
        XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Y>(V3));
    result           = XMDVectorNegativeMultiplySubtract(XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Y>(V2),
        XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Y, XM_SWIZZLE_Z>(V3),
        result);
    result           = XMDVectorMultiply(result, XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_X>(V1));

    XMDVECTOR term = XMDVectorMultiply(XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_Z>(V2),
        XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_W, XM_SWIZZLE_X>(V3));
    term           = XMDVectorNegativeMultiplySubtract(XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_W, XM_SWIZZLE_X>(V2),
        XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_Z>(V3),
        term);
    result = XMDVectorNegativeMultiplySubtract(XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(V1), term, result);

    term = XMDVectorMultiply(XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y>(V2),
        XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_X>(V3));
    term = XMDVectorNegativeMultiplySubtract(XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_X>(V2),
        XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y>(V3),
        term);
    return XMDVectorMultiplyAdd(term, XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_Z>(V1), result);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4LengthSq(FXMDVECTOR V) noexcept
{
    return XMDVector4Dot(V, V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4ReciprocalLengthEst(FXMDVECTOR V) noexcept
{
    return XMDVector4ReciprocalLength(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4ReciprocalLength(FXMDVECTOR V) noexcept
{
    return MathInternal::reciprocal_sqrt_replicated(XMDVector4LengthSq(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4LengthEst(FXMDVECTOR V) noexcept
{
    return XMDVector4Length(V);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4Length(FXMDVECTOR V) noexcept
{
    return MathInternal::sqrt_replicated(XMDVector4LengthSq(V));
}

//------------------------------------------------------------------------------
// XMDVector4NormalizeEst multiplies by the reciprocal length without guarding zero or infinity.

inline XMDVECTOR XM_CALLCONV XMDVector4NormalizeEst(FXMDVECTOR V) noexcept
{
    return XMDVectorMultiply(V, XMDVector4ReciprocalLengthEst(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4Normalize(FXMDVECTOR V) noexcept
{
    const XMDVECTOR lengthSq = XMDVector4LengthSq(V);
    XMDVECTOR       result   = XMDVectorDivide(V, MathInternal::sqrt_replicated(lengthSq));
    result                   = XMDVectorSelect(result, XMDVectorZero(), XMDVectorEqual(lengthSq, XMDVectorZero()));
    return XMDVectorSelect(result, XMDVectorSplatQNaN(), XMDVectorEqual(lengthSq, XMDVectorSplatInfinity()));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4ClampLength(FXMDVECTOR V, double LengthMin, double LengthMax) noexcept
{
    XMDVECTOR ClampMax = XMDVectorReplicate(LengthMax);
    XMDVECTOR ClampMin = XMDVectorReplicate(LengthMin);

    return XMDVector4ClampLengthV(V, ClampMin, ClampMax);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4ClampLengthV(FXMDVECTOR V, FXMDVECTOR LengthMin, FXMDVECTOR LengthMax) noexcept
{
    assert((XMDVectorGetY(LengthMin) == XMDVectorGetX(LengthMin)) && (XMDVectorGetZ(LengthMin) == XMDVectorGetX(LengthMin))
           && (XMDVectorGetW(LengthMin) == XMDVectorGetX(LengthMin)));
    assert((XMDVectorGetY(LengthMax) == XMDVectorGetX(LengthMax)) && (XMDVectorGetZ(LengthMax) == XMDVectorGetX(LengthMax))
           && (XMDVectorGetW(LengthMax) == XMDVectorGetX(LengthMax)));
    assert(XMDVector4GreaterOrEqual(LengthMin, XMDVectorZero()));
    assert(XMDVector4GreaterOrEqual(LengthMax, XMDVectorZero()));
    assert(XMDVector4GreaterOrEqual(LengthMax, LengthMin));
    return MathInternal::clamp_length(V, LengthMin, LengthMax, XMDVector4LengthSq(V));
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4Reflect(FXMDVECTOR Incident, FXMDVECTOR Normal) noexcept
{
    // Result = Incident - (2 * dot(Incident, Normal)) * Normal

    XMDVECTOR Result = XMDVector4Dot(Incident, Normal);
    Result           = XMDVectorAdd(Result, Result);
    Result           = XMDVectorNegativeMultiplySubtract(Result, Normal, Incident);

    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4Refract(FXMDVECTOR Incident, FXMDVECTOR Normal, double RefractionIndex) noexcept
{
    XMDVECTOR Index = XMDVectorReplicate(RefractionIndex);
    return XMDVector4RefractV(Incident, Normal, Index);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4RefractV(FXMDVECTOR Incident, FXMDVECTOR Normal, FXMDVECTOR RefractionIndex) noexcept
{
    XMDVECTOR       IDotN;
    XMDVECTOR       R;
    const XMDVECTOR Zero = XMDVectorZero();
    const XMDVECTOR One  = XMDVectorReplicate(1.0);

    // Result = RefractionIndex * Incident - Normal * (RefractionIndex * dot(Incident, Normal) +
    // sqrt(1 - RefractionIndex * RefractionIndex * (1 - dot(Incident, Normal) * dot(Incident, Normal))))

    IDotN = XMDVector4Dot(Incident, Normal);

    // R = 1.0 - RefractionIndex * RefractionIndex * (1.0 - IDotN * IDotN)
    R = XMDVectorNegativeMultiplySubtract(IDotN, IDotN, One);
    R = XMDVectorMultiply(R, RefractionIndex);
    R = XMDVectorNegativeMultiplySubtract(R, RefractionIndex, One);

    if (XMDVector4LessOrEqual(R, Zero))
    {
        // Total internal reflection
        return Zero;
    }
    else
    {
        XMDVECTOR Result;

        // R = RefractionIndex * IDotN + sqrt(R)
        R = XMDVectorSqrt(R);
        R = XMDVectorMultiplyAdd(RefractionIndex, IDotN, R);

        // Result = RefractionIndex * Incident - Normal * R
        Result = XMDVectorMultiply(RefractionIndex, Incident);
        Result = XMDVectorNegativeMultiplySubtract(Normal, R, Result);

        return Result;
    }
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4Orthogonal(FXMDVECTOR V) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { V.vector4_f64[2], V.vector4_f64[3], -V.vector4_f64[0], -V.vector4_f64[1] } } };
    return Result.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorPermute<2, 3, 4, 5>(V, XMDVectorNegate(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { V.val[1], vnegq_f64(V.val[0]) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    static const XMDVECTORU64 Sign   = { { { 0, 0, 0x8000000000000000ULL, 0x8000000000000000ULL } } };
    XMDVECTOR                 Result = _mm256_permute2f128_pd(V, V, 0x01);
    return _mm256_xor_pd(Result, Sign.v);
#endif
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4AngleBetweenNormalsEst(FXMDVECTOR N1, FXMDVECTOR N2) noexcept
{
    XMDVECTOR Result = XMDVector4Dot(N1, N2);
    Result           = XMDVectorClamp(Result, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));
    Result           = MathInternal::acos_replicated(Result);
    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4AngleBetweenNormals(FXMDVECTOR N1, FXMDVECTOR N2) noexcept
{
    XMDVECTOR Result = XMDVector4Dot(N1, N2);
    Result           = XMDVectorClamp(Result, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));
    Result           = MathInternal::acos_replicated(Result);
    return Result;
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4AngleBetweenVectors(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    XMDVECTOR L1 = XMDVector4ReciprocalLength(V1);
    XMDVECTOR L2 = XMDVector4ReciprocalLength(V2);

    XMDVECTOR Dot = XMDVector4Dot(V1, V2);

    L1 = XMDVectorMultiply(L1, L2);

    XMDVECTOR CosAngle = XMDVectorMultiply(Dot, L1);
    CosAngle           = XMDVectorClamp(CosAngle, XMDVectorReplicate(-1.0), XMDVectorReplicate(1.0));

    return MathInternal::acos_replicated(CosAngle);
}

//------------------------------------------------------------------------------
inline XMDVECTOR XM_CALLCONV XMDVector4Transform(FXMDVECTOR V, FXMDMATRIX M) noexcept
{
    XMDVECTOR W = XMDVectorSplatW(V);
    XMDVECTOR Z = XMDVectorSplatZ(V);
    XMDVECTOR Y = XMDVectorSplatY(V);
    XMDVECTOR X = XMDVectorSplatX(V);

    XMDVECTOR Result = XMDVectorMultiply(W, M.r[3]);
    Result           = XMDVectorMultiplyAdd(Z, M.r[2], Result);
    Result           = XMDVectorMultiplyAdd(Y, M.r[1], Result);
    Result           = XMDVectorMultiplyAdd(X, M.r[0], Result);
    return Result;
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDOUBLE4* XM_CALLCONV XMDVector4TransformStream(XMDOUBLE4* pOutputStream,
    size_t                                                                                OutputStride,
    const XMDOUBLE4*                                                                      pInputStream,
    size_t                                                                                InputStride,
    size_t                                                                                VectorCount,
    FXMDMATRIX                                                                            M) noexcept
{
    assert(pOutputStream != nullptr);
    assert(pInputStream != nullptr);

    assert(InputStride >= sizeof(XMDOUBLE4));
    _Analysis_assume_(InputStride >= sizeof(XMDOUBLE4));
    assert(OutputStride >= sizeof(XMDOUBLE4));
    _Analysis_assume_(OutputStride >= sizeof(XMDOUBLE4));

    auto pInputVector  = reinterpret_cast<const uint8_t*>(pInputStream);
    auto pOutputVector = reinterpret_cast<uint8_t*>(pOutputStream);

    const XMDVECTOR row0 = M.r[0];
    const XMDVECTOR row1 = M.r[1];
    const XMDVECTOR row2 = M.r[2];
    const XMDVECTOR row3 = M.r[3];

    for (size_t i = 0; i < VectorCount; i++)
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        XMDVECTOR W = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 3);
        XMDVECTOR Z = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 2);
        XMDVECTOR Y = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 1);
        XMDVECTOR X = _mm256_broadcast_sd(reinterpret_cast<const double*>(pInputVector) + 0);
#else
        XMDVECTOR V = XMDLoadDouble4(reinterpret_cast<const XMDOUBLE4*>(pInputVector));
        XMDVECTOR W = XMDVectorSplatW(V);
        XMDVECTOR Z = XMDVectorSplatZ(V);
        XMDVECTOR Y = XMDVectorSplatY(V);
        XMDVECTOR X = XMDVectorSplatX(V);
#endif

        XMDVECTOR Result = XMDVectorMultiply(W, row3);
        Result           = XMDVectorMultiplyAdd(Z, row2, Result);
        Result           = XMDVectorMultiplyAdd(Y, row1, Result);
        Result           = XMDVectorMultiplyAdd(X, row0, Result);

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 26015, "PREfast noise: Esp:1307")
#endif

        XMDStoreDouble4(reinterpret_cast<XMDOUBLE4*>(pOutputVector), Result);

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

        pInputVector += InputStride;
        pOutputVector += OutputStride;
    }

    return pOutputStream;
}

/****************************************************************************
 *
 * XMDVECTOR operators
 *
 ****************************************************************************/

#ifndef _XM_DOUBLE_NO_XMDVECTOR_OVERLOADS_

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator+(FXMDVECTOR V) noexcept
{
    return V;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator-(FXMDVECTOR V) noexcept
{
    return XMDVectorNegate(V);
}

//------------------------------------------------------------------------------

inline XMDVECTOR& XM_CALLCONV operator+=(XMDVECTOR& V1, FXMDVECTOR V2) noexcept
{
    V1 = XMDVectorAdd(V1, V2);
    return V1;
}

//------------------------------------------------------------------------------

inline XMDVECTOR& XM_CALLCONV operator-=(XMDVECTOR& V1, FXMDVECTOR V2) noexcept
{
    V1 = XMDVectorSubtract(V1, V2);
    return V1;
}

//------------------------------------------------------------------------------

inline XMDVECTOR& XM_CALLCONV operator*=(XMDVECTOR& V1, FXMDVECTOR V2) noexcept
{
    V1 = XMDVectorMultiply(V1, V2);
    return V1;
}

//------------------------------------------------------------------------------

inline XMDVECTOR& XM_CALLCONV operator/=(XMDVECTOR& V1, FXMDVECTOR V2) noexcept
{
    V1 = XMDVectorDivide(V1, V2);
    return V1;
}

//------------------------------------------------------------------------------

inline XMDVECTOR& operator*=(XMDVECTOR& V, const double S) noexcept
{
    V = XMDVectorScale(V, S);
    return V;
}

//------------------------------------------------------------------------------

inline XMDVECTOR& operator/=(XMDVECTOR& V, const double S) noexcept
{
    XMDVECTOR vS = XMDVectorReplicate(S);
    V            = XMDVectorDivide(V, vS);
    return V;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator+(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    return XMDVectorAdd(V1, V2);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator-(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    return XMDVectorSubtract(V1, V2);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator*(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    return XMDVectorMultiply(V1, V2);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator/(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    return XMDVectorDivide(V1, V2);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator*(FXMDVECTOR V, const double S) noexcept
{
    return XMDVectorScale(V, S);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator/(FXMDVECTOR V, const double S) noexcept
{
    XMDVECTOR vS = XMDVectorReplicate(S);
    return XMDVectorDivide(V, vS);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV operator*(double S, FXMDVECTOR V) noexcept
{
    return XMDVectorScale(V, S);
}
#endif // !_XM_DOUBLE_NO_XMDVECTOR_OVERLOADS_
