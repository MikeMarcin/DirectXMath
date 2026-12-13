//-------------------------------------------------------------------------------------
// DirectXMathDoubleConvert.inl -- Double-precision extension for SIMD C++ Math library
//
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
//
// https://go.microsoft.com/fwlink/?LinkID=615560
//-------------------------------------------------------------------------------------

#pragma once

/****************************************************************************
 *
 * Data conversion
 *
 ****************************************************************************/

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDConvertVectorFloatToDouble(FXMVECTOR VFloat) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return XMDVectorSet(static_cast<double>(XMVectorGetX(VFloat)),
        static_cast<double>(XMVectorGetY(VFloat)),
        static_cast<double>(XMVectorGetZ(VFloat)),
        static_cast<double>(XMVectorGetW(VFloat)));
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const v128_t high = wasm_i32x4_shuffle(VFloat, VFloat, 2, 3, 2, 3);
    return XMDVECTOR{ { wasm_f64x2_promote_low_f32x4(VFloat), wasm_f64x2_promote_low_f32x4(high) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vcvt_f64_f32(vget_low_f32(VFloat)), vcvt_f64_f32(vget_high_f32(VFloat)) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_cvtps_pd(VFloat);
#endif
}

//------------------------------------------------------------------------------

inline XMVECTOR XM_CALLCONV XMConvertVectorDoubleToFloat(FXMDVECTOR VDouble) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return XMVectorSet(static_cast<float>(XMDVectorGetX(VDouble)),
        static_cast<float>(XMDVectorGetY(VDouble)),
        static_cast<float>(XMDVectorGetZ(VDouble)),
        static_cast<float>(XMDVectorGetW(VDouble)));
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const v128_t low  = wasm_f32x4_demote_f64x2_zero(VDouble.val[0]);
    const v128_t high = wasm_f32x4_demote_f64x2_zero(VDouble.val[1]);
    return wasm_i32x4_shuffle(low, high, 0, 1, 4, 5);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return vcombine_f32(vcvt_f32_f64(VDouble.val[0]), vcvt_f32_f64(VDouble.val[1]));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_cvtpd_ps(VDouble);
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDConvertMatrixFloatToDouble(FXMMATRIX MFloat) noexcept
{
    return XMDMATRIX{ XMDConvertVectorFloatToDouble(MFloat.r[0]),
        XMDConvertVectorFloatToDouble(MFloat.r[1]),
        XMDConvertVectorFloatToDouble(MFloat.r[2]),
        XMDConvertVectorFloatToDouble(MFloat.r[3]) };
}

//------------------------------------------------------------------------------

inline XMMATRIX XM_CALLCONV XMConvertMatrixDoubleToFloat(FXMDMATRIX MDouble) noexcept
{
    return XMMATRIX{ XMConvertVectorDoubleToFloat(MDouble.r[0]),
        XMConvertVectorDoubleToFloat(MDouble.r[1]),
        XMConvertVectorDoubleToFloat(MDouble.r[2]),
        XMConvertVectorDoubleToFloat(MDouble.r[3]) };
}

//------------------------------------------------------------------------------

namespace MathInternal
{
    inline int64_t truncate_s64_scalar(double value) noexcept
    {
        constexpr double limit = 9223372036854775808.0; // 2^63
        // Unordered inputs use the x86 conversion's indefinite integer result.
        if (!(value > -limit))
            return INT64_MIN;
        if (value >= limit)
            return INT64_MAX;
        return static_cast<int64_t>(value);
    }

    inline uint64_t truncate_u64_scalar(double value) noexcept
    {
        constexpr double limit = 18446744073709551616.0; // 2^64
        // Clamp negative and unordered inputs before the C++ integer conversion.
        if (!(value > 0.0))
            return 0;
        if (value >= limit)
            return UINT64_MAX;
        return static_cast<uint64_t>(value);
    }

#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
    inline __m256i XM_CALLCONV truncate_s64_avx_m256d(__m256d value) noexcept
    {
#if defined(_M_X64) || defined(__x86_64__)
        const __m128d low  = _mm256_castpd256_pd128(value);
        const __m128d high = _mm256_extractf128_pd(value, 1);
        // No packed conversion from double to 64-bit integers until AVX-512
        return _mm256_set_epi64x(_mm_cvttsd_si64(_mm_unpackhi_pd(high, high)),
            _mm_cvttsd_si64(high),
            _mm_cvttsd_si64(_mm_unpackhi_pd(low, low)),
            _mm_cvttsd_si64(low));
#else
        XM_ALIGNED_DATA(32) double  dTemp[4];
        XM_ALIGNED_DATA(32) int64_t iTemp[4];
        _mm256_store_pd(dTemp, value);
        for (size_t index = 0; index < 4; ++index)
        {
            iTemp[index] = truncate_s64_scalar(dTemp[index]);
        }
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(iTemp));
#endif
    }

    // AVX has no packed double-to-int64 conversion. Convert exactly the two requested lanes.
    inline __m128i XM_CALLCONV truncate_s64_pair(__m128d value) noexcept
    {
#if defined(_M_X64) || defined(__x86_64__)
        return _mm_set_epi64x(_mm_cvttsd_si64(_mm_unpackhi_pd(value, value)), _mm_cvttsd_si64(value));
#else
        return _mm_set_epi64x(truncate_s64_scalar(_mm_cvtsd_f64(_mm_unpackhi_pd(value, value))), truncate_s64_scalar(_mm_cvtsd_f64(value)));
#endif
    }

    inline __m128i XM_CALLCONV convert_s64_pair(__m128d value) noexcept
    {
        const __m128d overflow = _mm_cmp_pd(value, _mm_set1_pd(9223372036854775808.0), _CMP_GE_OQ);
        return _mm_castpd_si128(_mm_blendv_pd(_mm_castsi128_pd(truncate_s64_pair(value)), _mm256_castpd256_pd128(g_XMDAbsMask), overflow));
    }

    inline __m128i XM_CALLCONV convert_u64_pair(__m128d value) noexcept
    {
        value                  = _mm_max_pd(value, _mm_setzero_pd());
        const __m128d overflow = _mm_cmp_pd(value, _mm_set1_pd(18446744073709551616.0), _CMP_GE_OQ);
        const __m128d bias     = _mm_set1_pd(9223372036854775808.0);
        const __m128d highBit  = _mm_cmpge_pd(value, bias);
        const __m128d biased   = _mm_sub_pd(value, _mm_and_pd(highBit, bias));
        const __m128d result
            = _mm_xor_pd(_mm_castsi128_pd(truncate_s64_pair(biased)), _mm_and_pd(highBit, _mm256_castpd256_pd128(g_XMDNegativeZero)));
        return _mm_castpd_si128(_mm_or_pd(result, overflow));
    }

    inline __m256d XM_CALLCONV XMDConvertInt64ToDouble(__m256i Bits) noexcept
    {
        const __m256 V    = _mm256_castsi256_ps(Bits);
        const __m256 Low  = _mm256_blend_ps(_mm256_castsi256_ps(_mm256_set1_epi64x(0x4330000000000000)), V, 0x55);
        __m256       High = _mm256_blend_ps(_mm256_setzero_ps(), _mm256_permute_ps(V, _MM_SHUFFLE(3, 3, 1, 1)), 0x55);
        High              = _mm256_xor_ps(High, _mm256_castsi256_ps(_mm256_set1_epi64x(0x4530000080000000)));
        return _mm256_add_pd(_mm256_sub_pd(_mm256_castps_pd(High), _mm256_castsi256_pd(_mm256_set1_epi64x(0x4530000080100000))),
            _mm256_castps_pd(Low));
    }

    inline __m256d XM_CALLCONV XMDConvertUInt64ToDouble(__m256i Bits) noexcept
    {
        const __m256 V    = _mm256_castsi256_ps(Bits);
        const __m256 Low  = _mm256_blend_ps(_mm256_castsi256_ps(_mm256_set1_epi64x(0x4330000000000000)), V, 0x55);
        const __m256 High = _mm256_blend_ps(_mm256_castsi256_ps(_mm256_set1_epi64x(0x4530000000000000)),
            _mm256_permute_ps(V, _MM_SHUFFLE(3, 3, 1, 1)),
            0x55);
        return _mm256_add_pd(_mm256_sub_pd(_mm256_castps_pd(High), _mm256_castsi256_pd(_mm256_set1_epi64x(0x4530000000100000))),
            _mm256_castps_pd(Low));
    }

#endif // _XM_DOUBLE_AVX_INTRINSICS_
} // namespace MathInternal

//------------------------------------------------------------------------------

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4701)
// C4701: false positives
#endif

inline XMDVECTOR XM_CALLCONV XMDConvertVectorIntToDouble(FXMDVECTOR VInt, uint32_t DivExponent) noexcept
{
    assert(DivExponent < 64);
    const double dScale = MathInternal::XMDConversionScale<true>(DivExponent);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t  ElementIndex = 0;
    XMDVECTOR Result;
    do
    {
        auto iTemp                       = static_cast<int64_t>(VInt.vector4_u64[ElementIndex]);
        Result.vector4_f64[ElementIndex] = static_cast<double>(iTemp) * dScale;
    } while (++ElementIndex < 4);
    return Result;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR value = XMDVectorSet(static_cast<double>(static_cast<int64_t>(XMDVectorGetIntX(VInt))),
        static_cast<double>(static_cast<int64_t>(XMDVectorGetIntY(VInt))),
        static_cast<double>(static_cast<int64_t>(XMDVectorGetIntZ(VInt))),
        static_cast<double>(static_cast<int64_t>(XMDVectorGetIntW(VInt))));
    return XMDVectorScale(value, dScale);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    float64x2_t vResultLow  = vcvtq_f64_s64(vreinterpretq_s64_f64(VInt.val[0]));
    float64x2_t vResultHigh = vcvtq_f64_s64(vreinterpretq_s64_f64(VInt.val[1]));
    return XMDVECTOR{ { vmulq_n_f64(vResultLow, dScale), vmulq_n_f64(vResultHigh, dScale) } };
#else // _XM_DOUBLE_AVX_INTRINSICS_
    // Convert to doubles
    XMDVECTOR vResult = MathInternal::XMDConvertInt64ToDouble(_mm256_castpd_si256(VInt));

    return _mm256_mul_pd(vResult, _mm256_set1_pd(dScale));
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDConvertVectorDoubleToInt(FXMDVECTOR VDouble, uint32_t MulExponent) noexcept
{
    assert(MulExponent < 64);
    const double dScale = MathInternal::XMDConversionScale<false>(MulExponent);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t  ElementIndex = 0;
    XMDVECTOR Result;
    do
    {
        const double  dTemp              = VDouble.vector4_f64[ElementIndex] * dScale;
        const int64_t iResult            = MathInternal::truncate_s64_scalar(dTemp);
        Result.vector4_u64[ElementIndex] = static_cast<uint64_t>(iResult);
    } while (++ElementIndex < 4);
    return Result;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR value = XMDVectorScale(VDouble, dScale);
    return XMDVectorSetInt(static_cast<uint64_t>(MathInternal::truncate_s64_scalar(XMDVectorGetX(value))),
        static_cast<uint64_t>(MathInternal::truncate_s64_scalar(XMDVectorGetY(value))),
        static_cast<uint64_t>(MathInternal::truncate_s64_scalar(XMDVectorGetZ(value))),
        static_cast<uint64_t>(MathInternal::truncate_s64_scalar(XMDVectorGetW(value))));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    float64x2_t vScale      = vdupq_n_f64(dScale);
    float64x2_t vResultLow  = vmulq_f64(VDouble.val[0], vScale);
    float64x2_t vResultHigh = vmulq_f64(VDouble.val[1], vScale);
    // AArch64 FCVTZS already saturates both signed overflow directions.
    return XMDVECTOR{ { vreinterpretq_f64_s64(vcvtq_s64_f64(vResultLow)), vreinterpretq_f64_s64(vcvtq_s64_f64(vResultHigh)) } };
#else // _XM_DOUBLE_AVX_INTRINSICS_
    XMDVECTOR vResult = _mm256_set1_pd(dScale);
    vResult           = _mm256_mul_pd(vResult, VDouble);
    // In case of positive overflow, detect it
    XMDVECTOR vOverflow = _mm256_cmp_pd(vResult, g_XMDMaxInt, _CMP_GT_OQ);
    // Double to int conversion
    __m256i vResulti = MathInternal::truncate_s64_avx_m256d(vResult);
    // If there was positive overflow, set to 0x7FFFFFFFFFFFFFFF
    vResult   = _mm256_and_pd(vOverflow, g_XMDAbsMask);
    vOverflow = _mm256_andnot_pd(vOverflow, _mm256_castsi256_pd(vResulti));
    vOverflow = _mm256_or_pd(vOverflow, vResult);
    return vOverflow;
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDConvertVectorUIntToDouble(FXMDVECTOR VUInt, uint32_t DivExponent) noexcept
{
    assert(DivExponent < 64);
    const double dScale = MathInternal::XMDConversionScale<true>(DivExponent);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t  ElementIndex = 0;
    XMDVECTOR Result;
    do
    {
        Result.vector4_f64[ElementIndex] = static_cast<double>(VUInt.vector4_u64[ElementIndex]) * dScale;
    } while (++ElementIndex < 4);
    return Result;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR value = XMDVectorSet(static_cast<double>(XMDVectorGetIntX(VUInt)),
        static_cast<double>(XMDVectorGetIntY(VUInt)),
        static_cast<double>(XMDVectorGetIntZ(VUInt)),
        static_cast<double>(XMDVectorGetIntW(VUInt)));
    return XMDVectorScale(value, dScale);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    float64x2_t vResultLow  = vcvtq_f64_u64(vreinterpretq_u64_f64(VUInt.val[0]));
    float64x2_t vResultHigh = vcvtq_f64_u64(vreinterpretq_u64_f64(VUInt.val[1]));
    return XMDVECTOR{ { vmulq_n_f64(vResultLow, dScale), vmulq_n_f64(vResultHigh, dScale) } };
#else // _XM_DOUBLE_AVX_INTRINSICS_
    // Convert to doubles
    XMDVECTOR vResult = MathInternal::XMDConvertUInt64ToDouble(_mm256_castpd_si256(VUInt));

    return _mm256_mul_pd(vResult, _mm256_set1_pd(dScale));
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDConvertVectorDoubleToUInt(FXMDVECTOR VDouble, uint32_t MulExponent) noexcept
{
    assert(MulExponent < 64);
    const double dScale = MathInternal::XMDConversionScale<false>(MulExponent);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    uint32_t  ElementIndex = 0;
    XMDVECTOR Result;
    do
    {
        const double   dTemp             = VDouble.vector4_f64[ElementIndex] * dScale;
        const uint64_t uResult           = MathInternal::truncate_u64_scalar(dTemp);
        Result.vector4_u64[ElementIndex] = uResult;
    } while (++ElementIndex < 4);
    return Result;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR value = XMDVectorScale(VDouble, dScale);
    return XMDVectorSetInt(MathInternal::truncate_u64_scalar(XMDVectorGetX(value)),
        MathInternal::truncate_u64_scalar(XMDVectorGetY(value)),
        MathInternal::truncate_u64_scalar(XMDVectorGetZ(value)),
        MathInternal::truncate_u64_scalar(XMDVectorGetW(value)));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    float64x2_t vScale      = vdupq_n_f64(dScale);
    float64x2_t vResultLow  = vmulq_f64(VDouble.val[0], vScale);
    float64x2_t vResultHigh = vmulq_f64(VDouble.val[1], vScale);
    // AArch64 FCVTZU saturates overflow and maps negative/NaN inputs to zero.
    return XMDVECTOR{ { vreinterpretq_f64_u64(vcvtq_u64_f64(vResultLow)), vreinterpretq_f64_u64(vcvtq_u64_f64(vResultHigh)) } };
#else // _XM_DOUBLE_AVX_INTRINSICS_
    XMDVECTOR vResult = _mm256_set1_pd(dScale);
    vResult           = _mm256_mul_pd(vResult, VDouble);
    // Clamp to >=0
    vResult = _mm256_max_pd(vResult, g_XMDZero);
    // Any numbers that are too big, set to 0xFFFFFFFFFFFFFFFFU
    XMDVECTOR vOverflow = _mm256_cmp_pd(vResult, g_XMDMaxUInt, _CMP_GT_OQ);
    XMDVECTOR vValue    = g_XMDUnsignedFix;
    // Too large for a signed integer?
    XMDVECTOR vMask = _mm256_cmp_pd(vResult, vValue, _CMP_GE_OQ);
    // Zero for numbers lower than 0x8000000000000000, 2^63 otherwise
    vValue = _mm256_and_pd(vValue, vMask);
    // Perform fixup only on numbers too large (Keeps low bit precision)
    vResult          = _mm256_sub_pd(vResult, vValue);
    __m256i vResulti = MathInternal::truncate_s64_avx_m256d(vResult);
    // Convert from signed to unsigned only if greater than 0x8000000000000000
    vMask   = _mm256_and_pd(vMask, g_XMDNegativeZero);
    vResult = _mm256_xor_pd(_mm256_castsi256_pd(vResulti), vMask);
    // On those that are too large, set to 0xFFFFFFFFFFFFFFFF
    vResult = _mm256_or_pd(vResult, vOverflow);
    return vResult;
#endif
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif

/****************************************************************************
 *
 * Vector and matrix load operations
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadLongLong(const uint64_t* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_u64[0] = *pSource;
    V.vector4_u64[1] = 0;
    V.vector4_u64[2] = 0;
    V.vector4_u64[3] = 0;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_load64_zero(pSource), wasm_i64x2_splat(0) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const uint64x2_t low = vld1q_lane_u64(pSource, vdupq_n_u64(0), 0);
    return XMDVECTOR{ { vreinterpretq_f64_u64(low), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pSource));
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_castsi128_pd(low)), _mm_setzero_pd(), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadDouble(const double* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = *pSource;
    V.vector4_f64[1] = 0.;
    V.vector4_f64[2] = 0.;
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_load64_zero(pSource), wasm_i64x2_splat(0) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vld1q_lane_f64(pSource, vdupq_n_f64(0.0), 0), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128d low = _mm_load_sd(pSource);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(low), _mm_setzero_pd(), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadLongLong2(const uint64_t* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_u64[0] = pSource[0];
    V.vector4_u64[1] = pSource[1];
    V.vector4_u64[2] = 0;
    V.vector4_u64[3] = 0;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_load(pSource), wasm_i64x2_splat(0) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vld1q_u64(pSource)), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pSource));
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_castsi128_pd(low)), _mm_setzero_pd(), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadLongLong2A(const uint64_t* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_u64[0] = pSource[0];
    V.vector4_u64[1] = pSource[1];
    V.vector4_u64[2] = 0;
    V.vector4_u64[3] = 0;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDLoadLongLong2(pSource);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vld1q_u64(pSource)), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low = _mm_load_si128(reinterpret_cast<const __m128i*>(pSource));
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_castsi128_pd(low)), _mm_setzero_pd(), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadDouble2(const XMDOUBLE2* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = pSource->x;
    V.vector4_f64[1] = pSource->y;
    V.vector4_f64[2] = 0.;
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_load(pSource), wasm_i64x2_splat(0) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vld1q_f64(&pSource->x), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128d low = _mm_loadu_pd(&pSource->x);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(low), _mm_setzero_pd(), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadDouble2A(const XMDOUBLE2A* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = pSource->x;
    V.vector4_f64[1] = pSource->y;
    V.vector4_f64[2] = 0.;
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDLoadDouble2(pSource);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vld1q_f64(&pSource->x), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128d low = _mm_load_pd(&pSource->x);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(low), _mm_setzero_pd(), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadSLongLong2(const XMLONGLONG2* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = static_cast<double>(pSource->x);
    V.vector4_f64[1] = static_cast<double>(pSource->y);
    V.vector4_f64[2] = 0.;
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorSet(static_cast<double>(pSource->x), static_cast<double>(pSource->y), 0.0, 0.0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    int64x2_t x = vld1q_s64(reinterpret_cast<const int64_t*>(pSource));
    return XMDVECTOR{ { vcvtq_f64_s64(x), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pSource));
    const __m256i bits = _mm256_insertf128_si256(_mm256_castsi128_si256(low), _mm_setzero_si128(), 1);
    return MathInternal::XMDConvertInt64ToDouble(bits);

#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadULongLong2(const XMULONGLONG2* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = static_cast<double>(pSource->x);
    V.vector4_f64[1] = static_cast<double>(pSource->y);
    V.vector4_f64[2] = 0.;
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorSet(static_cast<double>(pSource->x), static_cast<double>(pSource->y), 0.0, 0.0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    uint64x2_t x = vld1q_u64(reinterpret_cast<const uint64_t*>(pSource));
    return XMDVECTOR{ { vcvtq_f64_u64(x), vdupq_n_f64(0.0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pSource));
    const __m256i bits = _mm256_insertf128_si256(_mm256_castsi128_si256(low), _mm_setzero_si128(), 1);
    return MathInternal::XMDConvertUInt64ToDouble(bits);

#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadLongLong3(const uint64_t* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_u64[0] = pSource[0];
    V.vector4_u64[1] = pSource[1];
    V.vector4_u64[2] = pSource[2];
    V.vector4_u64[3] = 0;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_load(pSource), wasm_v128_load64_zero(pSource + 2) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const uint64x2_t high = vld1q_lane_u64(pSource + 2, vdupq_n_u64(0), 0);
    return XMDVECTOR{ { vreinterpretq_f64_u64(vld1q_u64(pSource)), vreinterpretq_f64_u64(high) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pSource));
    const __m128i high = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pSource + 2));
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_castsi128_pd(low)), _mm_castsi128_pd(high), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadLongLong3A(const uint64_t* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_u64[0] = pSource[0];
    V.vector4_u64[1] = pSource[1];
    V.vector4_u64[2] = pSource[2];
    V.vector4_u64[3] = 0;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDLoadLongLong3(pSource);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    const uint64x2_t high = vld1q_lane_u64(pSource + 2, vdupq_n_u64(0), 0);
    return XMDVECTOR{ { vreinterpretq_f64_u64(vld1q_u64(pSource)), vreinterpretq_f64_u64(high) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low  = _mm_load_si128(reinterpret_cast<const __m128i*>(pSource));
    const __m128i high = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pSource + 2));
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_castsi128_pd(low)), _mm_castsi128_pd(high), 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadDouble3(const XMDOUBLE3* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = pSource->x;
    V.vector4_f64[1] = pSource->y;
    V.vector4_f64[2] = pSource->z;
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_load(pSource), wasm_v128_load64_zero(&pSource->z) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vld1q_f64(&pSource->x), vld1q_lane_f64(&pSource->z, vdupq_n_f64(0.0), 0) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128d low  = _mm_loadu_pd(&pSource->x);
    const __m128d high = _mm_load_sd(&pSource->z);
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(low), high, 1);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadDouble3A(const XMDOUBLE3A* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = pSource->x;
    V.vector4_f64[1] = pSource->y;
    V.vector4_f64[2] = pSource->z;
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDLoadDouble3(pSource);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    // Reads an extra element which is zero'd
    float64x2_t zw = vld1q_f64(&pSource->z);
    return XMDVECTOR{ { vld1q_f64(&pSource->x), vsetq_lane_f64(0.0, zw, 1) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // Reads an extra element which is zero'd
    XMDVECTOR V = _mm256_load_pd(&pSource->x);
    return _mm256_and_pd(V, g_XMDMask3);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadSLongLong3(const XMLONGLONG3* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = static_cast<double>(pSource->x);
    V.vector4_f64[1] = static_cast<double>(pSource->y);
    V.vector4_f64[2] = static_cast<double>(pSource->z);
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorSet(static_cast<double>(pSource->x), static_cast<double>(pSource->y), static_cast<double>(pSource->z), 0.0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    int64x2_t x = vld1q_s64(reinterpret_cast<const int64_t*>(pSource));
    int64x2_t z = vld1q_lane_s64(&pSource->z, vdupq_n_s64(0), 0);
    return XMDVECTOR{ { vcvtq_f64_s64(x), vcvtq_f64_s64(z) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pSource));
    const __m128i high = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&pSource->z));
    const __m256i bits = _mm256_insertf128_si256(_mm256_castsi128_si256(low), high, 1);
    return MathInternal::XMDConvertInt64ToDouble(bits);

#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadULongLong3(const XMULONGLONG3* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = static_cast<double>(pSource->x);
    V.vector4_f64[1] = static_cast<double>(pSource->y);
    V.vector4_f64[2] = static_cast<double>(pSource->z);
    V.vector4_f64[3] = 0.;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorSet(static_cast<double>(pSource->x), static_cast<double>(pSource->y), static_cast<double>(pSource->z), 0.0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    uint64x2_t x = vld1q_u64(reinterpret_cast<const uint64_t*>(pSource));
    uint64x2_t z = vld1q_lane_u64(&pSource->z, vdupq_n_u64(0), 0);
    return XMDVECTOR{ { vcvtq_f64_u64(x), vcvtq_f64_u64(z) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i low  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pSource));
    const __m128i high = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&pSource->z));
    const __m256i bits = _mm256_insertf128_si256(_mm256_castsi128_si256(low), high, 1);
    return MathInternal::XMDConvertUInt64ToDouble(bits);

#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadLongLong4(const uint64_t* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDVECTOR V;
    V.vector4_u64[0] = pSource[0];
    V.vector4_u64[1] = pSource[1];
    V.vector4_u64[2] = pSource[2];
    V.vector4_u64[3] = pSource[3];
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_load(pSource), wasm_v128_load(pSource + 2) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vld1q_u64(pSource)), vreinterpretq_f64_u64(vld1q_u64(pSource + 2)) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_castsi256_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pSource)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadLongLong4A(const uint64_t* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_u64[0] = pSource[0];
    V.vector4_u64[1] = pSource[1];
    V.vector4_u64[2] = pSource[2];
    V.vector4_u64[3] = pSource[3];
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDLoadLongLong4(pSource);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vreinterpretq_f64_u64(vld1q_u64(pSource)), vreinterpretq_f64_u64(vld1q_u64(pSource + 2)) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_castsi256_pd(_mm256_load_si256(reinterpret_cast<const __m256i*>(pSource)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadDouble4(const XMDOUBLE4* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = pSource->x;
    V.vector4_f64[1] = pSource->y;
    V.vector4_f64[2] = pSource->z;
    V.vector4_f64[3] = pSource->w;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVECTOR{ { wasm_v128_load(pSource), wasm_v128_load(&pSource->z) } };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vld1q_f64(&pSource->x), vld1q_f64(&pSource->z) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_loadu_pd(&pSource->x);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadDouble4A(const XMDOUBLE4A* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = pSource->x;
    V.vector4_f64[1] = pSource->y;
    V.vector4_f64[2] = pSource->z;
    V.vector4_f64[3] = pSource->w;
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDLoadDouble4(pSource);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDVECTOR{ { vld1q_f64(&pSource->x), vld1q_f64(&pSource->z) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    return _mm256_load_pd(&pSource->x);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadSLongLong4(const XMLONGLONG4* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = static_cast<double>(pSource->x);
    V.vector4_f64[1] = static_cast<double>(pSource->y);
    V.vector4_f64[2] = static_cast<double>(pSource->z);
    V.vector4_f64[3] = static_cast<double>(pSource->w);
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorSet(static_cast<double>(pSource->x),
        static_cast<double>(pSource->y),
        static_cast<double>(pSource->z),
        static_cast<double>(pSource->w));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    int64x2_t x = vld1q_s64(reinterpret_cast<const int64_t*>(pSource));
    int64x2_t z = vld1q_s64(reinterpret_cast<const int64_t*>(pSource) + 2);
    return XMDVECTOR{ { vcvtq_f64_s64(x), vcvtq_f64_s64(z) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pSource));
    return MathInternal::XMDConvertInt64ToDouble(bits);

#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDVECTOR XM_CALLCONV XMDLoadULongLong4(const XMULONGLONG4* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTOR V;
    V.vector4_f64[0] = static_cast<double>(pSource->x);
    V.vector4_f64[1] = static_cast<double>(pSource->y);
    V.vector4_f64[2] = static_cast<double>(pSource->z);
    V.vector4_f64[3] = static_cast<double>(pSource->w);
    return V;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDVectorSet(static_cast<double>(pSource->x),
        static_cast<double>(pSource->y),
        static_cast<double>(pSource->z),
        static_cast<double>(pSource->w));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    uint64x2_t x = vld1q_u64(reinterpret_cast<const uint64_t*>(pSource));
    uint64x2_t z = vld1q_u64(reinterpret_cast<const uint64_t*>(pSource) + 2);
    return XMDVECTOR{ { vcvtq_f64_u64(x), vcvtq_f64_u64(z) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pSource));
    return MathInternal::XMDConvertUInt64ToDouble(bits);

#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDMATRIX XM_CALLCONV XMDLoadDouble3x3(const XMDOUBLE3X3* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDMATRIX M;
    M.r[0].vector4_f64[0] = pSource->m[0][0];
    M.r[0].vector4_f64[1] = pSource->m[0][1];
    M.r[0].vector4_f64[2] = pSource->m[0][2];
    M.r[0].vector4_f64[3] = 0.0;

    M.r[1].vector4_f64[0] = pSource->m[1][0];
    M.r[1].vector4_f64[1] = pSource->m[1][1];
    M.r[1].vector4_f64[2] = pSource->m[1][2];
    M.r[1].vector4_f64[3] = 0.0;

    M.r[2].vector4_f64[0] = pSource->m[2][0];
    M.r[2].vector4_f64[1] = pSource->m[2][1];
    M.r[2].vector4_f64[2] = pSource->m[2][2];
    M.r[2].vector4_f64[3] = 0.0;
    M.r[3].vector4_f64[0] = 0.0;
    M.r[3].vector4_f64[1] = 0.0;
    M.r[3].vector4_f64[2] = 0.0;
    M.r[3].vector4_f64[3] = 1.0;
    return M;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = XMDVECTOR{ { wasm_v128_load(pSource->m[0]), wasm_v128_load64_zero(&pSource->m[0][2]) } };
    M.r[1] = XMDVECTOR{ { wasm_v128_load(pSource->m[1]), wasm_v128_load64_zero(&pSource->m[1][2]) } };
    M.r[2] = XMDVECTOR{ { wasm_v128_load(pSource->m[2]), wasm_v128_load64_zero(&pSource->m[2][2]) } };
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return M;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = XMDVECTOR{ { vld1q_f64(&pSource->m[0][0]), vld1q_lane_f64(&pSource->m[0][2], vdupq_n_f64(0.0), 0) } };
    M.r[1] = XMDVECTOR{ { vld1q_f64(&pSource->m[1][0]), vld1q_lane_f64(&pSource->m[1][2], vdupq_n_f64(0.0), 0) } };
    M.r[2] = XMDVECTOR{ { vld1q_f64(&pSource->m[2][0]), vld1q_lane_f64(&pSource->m[2][2], vdupq_n_f64(0.0), 0) } };
    M.r[3] = g_XMDIdentityR3.v;
    return M;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = _mm256_blend_pd(_mm256_loadu_pd(&pSource->m[0][0]), _mm256_setzero_pd(), 8);
    M.r[1] = _mm256_blend_pd(_mm256_loadu_pd(&pSource->m[1][0]), _mm256_setzero_pd(), 8);
    M.r[2] = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&pSource->m[2][0])), _mm_load_sd(&pSource->m[2][2]), 1);
    M.r[3] = g_XMDIdentityR3.v;
    return M;
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDMATRIX XM_CALLCONV XMDLoadDouble4x3(const XMDOUBLE4X3* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDMATRIX M;
    M.r[0].vector4_f64[0] = pSource->m[0][0];
    M.r[0].vector4_f64[1] = pSource->m[0][1];
    M.r[0].vector4_f64[2] = pSource->m[0][2];
    M.r[0].vector4_f64[3] = 0.0;

    M.r[1].vector4_f64[0] = pSource->m[1][0];
    M.r[1].vector4_f64[1] = pSource->m[1][1];
    M.r[1].vector4_f64[2] = pSource->m[1][2];
    M.r[1].vector4_f64[3] = 0.0;

    M.r[2].vector4_f64[0] = pSource->m[2][0];
    M.r[2].vector4_f64[1] = pSource->m[2][1];
    M.r[2].vector4_f64[2] = pSource->m[2][2];
    M.r[2].vector4_f64[3] = 0.0;

    M.r[3].vector4_f64[0] = pSource->m[3][0];
    M.r[3].vector4_f64[1] = pSource->m[3][1];
    M.r[3].vector4_f64[2] = pSource->m[3][2];
    M.r[3].vector4_f64[3] = 1.0;
    return M;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = XMDVECTOR{ { wasm_v128_load(pSource->m[0]), wasm_v128_load64_zero(&pSource->m[0][2]) } };
    M.r[1] = XMDVECTOR{ { wasm_v128_load(pSource->m[1]), wasm_v128_load64_zero(&pSource->m[1][2]) } };
    M.r[2] = XMDVECTOR{ { wasm_v128_load(pSource->m[2]), wasm_v128_load64_zero(&pSource->m[2][2]) } };
    M.r[3] = XMDVectorSetW(XMDVECTOR{ { wasm_v128_load(pSource->m[3]), wasm_v128_load64_zero(&pSource->m[3][2]) } }, 1.0);
    return M;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = XMDVECTOR{ { vld1q_f64(&pSource->m[0][0]), vld1q_lane_f64(&pSource->m[0][2], vdupq_n_f64(0.0), 0) } };
    M.r[1] = XMDVECTOR{ { vld1q_f64(&pSource->m[1][0]), vld1q_lane_f64(&pSource->m[1][2], vdupq_n_f64(0.0), 0) } };
    M.r[2] = XMDVECTOR{ { vld1q_f64(&pSource->m[2][0]), vld1q_lane_f64(&pSource->m[2][2], vdupq_n_f64(0.0), 0) } };
    M.r[3] = XMDVECTOR{ { vld1q_f64(&pSource->m[3][0]), vld1q_lane_f64(&pSource->m[3][2], vdupq_n_f64(1.0), 0) } };
    return M;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = _mm256_blend_pd(_mm256_loadu_pd(&pSource->m[0][0]), _mm256_setzero_pd(), 8);
    M.r[1] = _mm256_blend_pd(_mm256_loadu_pd(&pSource->m[1][0]), _mm256_setzero_pd(), 8);
    M.r[2] = _mm256_blend_pd(_mm256_loadu_pd(&pSource->m[2][0]), _mm256_setzero_pd(), 8);
    M.r[3] = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(&pSource->m[3][0])),
        _mm_unpacklo_pd(_mm_load_sd(&pSource->m[3][2]), _mm_set_sd(1.0)),
        1);
    return M;
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDMATRIX XM_CALLCONV XMDLoadDouble4x3A(const XMDOUBLE4X3A* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
    return XMDLoadDouble4x3(pSource);
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDMATRIX XM_CALLCONV XMDLoadDouble3x4(const XMDOUBLE3X4* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDMATRIX M;
    M.r[0].vector4_f64[0] = pSource->m[0][0];
    M.r[0].vector4_f64[1] = pSource->m[1][0];
    M.r[0].vector4_f64[2] = pSource->m[2][0];
    M.r[0].vector4_f64[3] = 0.0;

    M.r[1].vector4_f64[0] = pSource->m[0][1];
    M.r[1].vector4_f64[1] = pSource->m[1][1];
    M.r[1].vector4_f64[2] = pSource->m[2][1];
    M.r[1].vector4_f64[3] = 0.0;

    M.r[2].vector4_f64[0] = pSource->m[0][2];
    M.r[2].vector4_f64[1] = pSource->m[1][2];
    M.r[2].vector4_f64[2] = pSource->m[2][2];
    M.r[2].vector4_f64[3] = 0.0;

    M.r[3].vector4_f64[0] = pSource->m[0][3];
    M.r[3].vector4_f64[1] = pSource->m[1][3];
    M.r[3].vector4_f64[2] = pSource->m[2][3];
    M.r[3].vector4_f64[3] = 1.0;
    return M;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = XMDVECTOR{ { wasm_v128_load(pSource->m[0]), wasm_v128_load(&pSource->m[0][2]) } };
    M.r[1] = XMDVECTOR{ { wasm_v128_load(pSource->m[1]), wasm_v128_load(&pSource->m[1][2]) } };
    M.r[2] = XMDVECTOR{ { wasm_v128_load(pSource->m[2]), wasm_v128_load(&pSource->m[2][2]) } };
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return XMDMatrixTranspose(M);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    float64x2_t a0 = vld1q_f64(&pSource->_11);
    float64x2_t a1 = vld1q_f64(&pSource->_13);
    float64x2_t b0 = vld1q_f64(&pSource->_21);
    float64x2_t b1 = vld1q_f64(&pSource->_23);
    float64x2_t c0 = vld1q_f64(&pSource->_31);
    float64x2_t c1 = vld1q_f64(&pSource->_33);
    float64x2_t d0 = vdupq_n_f64(0.0);
    float64x2_t d1 = vsetq_lane_f64(1.0, vdupq_n_f64(0.0), 1);

    XMDMATRIX M;
    M.r[0] = XMDVECTOR{ { vzip1q_f64(a0, b0), vzip1q_f64(c0, d0) } };
    M.r[1] = XMDVECTOR{ { vzip2q_f64(a0, b0), vzip2q_f64(c0, d0) } };
    M.r[2] = XMDVECTOR{ { vzip1q_f64(a1, b1), vzip1q_f64(c1, d1) } };
    M.r[3] = XMDVECTOR{ { vzip2q_f64(a1, b1), vzip2q_f64(c1, d1) } };
    return M;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = _mm256_loadu_pd(&pSource->_11);
    M.r[1] = _mm256_loadu_pd(&pSource->_21);
    M.r[2] = _mm256_loadu_pd(&pSource->_31);
    M.r[3] = g_XMDIdentityR3;

    // x.x,y.x,x.z,y.z
    XMDVECTOR vTemp1 = _mm256_unpacklo_pd(M.r[0], M.r[1]);
    // x.y,y.y,x.w,y.w
    XMDVECTOR vTemp3 = _mm256_unpackhi_pd(M.r[0], M.r[1]);
    // z.x,w.x,z.z,w.z
    XMDVECTOR vTemp2 = _mm256_unpacklo_pd(M.r[2], M.r[3]);
    // z.y,w.y,z.w,w.w
    XMDVECTOR vTemp4 = _mm256_unpackhi_pd(M.r[2], M.r[3]);
    XMDMATRIX mResult;

    // x.x,y.x,z.x,w.x
    mResult.r[0] = _mm256_permute2f128_pd(vTemp1, vTemp2, 0x20);
    // x.y,y.y,z.y,w.y
    mResult.r[1] = _mm256_permute2f128_pd(vTemp3, vTemp4, 0x20);
    // x.z,y.z,z.z,w.z
    mResult.r[2] = _mm256_permute2f128_pd(vTemp1, vTemp2, 0x31);
    // x.w,y.w,z.w,w.w
    mResult.r[3] = _mm256_permute2f128_pd(vTemp3, vTemp4, 0x31);
    return mResult;
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDMATRIX XM_CALLCONV XMDLoadDouble3x4A(const XMDOUBLE3X4A* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = _mm256_load_pd(&pSource->_11);
    M.r[1] = _mm256_load_pd(&pSource->_21);
    M.r[2] = _mm256_load_pd(&pSource->_31);
    M.r[3] = g_XMDIdentityR3;

    // x.x,y.x,x.z,y.z
    XMDVECTOR vTemp1 = _mm256_unpacklo_pd(M.r[0], M.r[1]);
    // x.y,y.y,x.w,y.w
    XMDVECTOR vTemp3 = _mm256_unpackhi_pd(M.r[0], M.r[1]);
    // z.x,w.x,z.z,w.z
    XMDVECTOR vTemp2 = _mm256_unpacklo_pd(M.r[2], M.r[3]);
    // z.y,w.y,z.w,w.w
    XMDVECTOR vTemp4 = _mm256_unpackhi_pd(M.r[2], M.r[3]);
    XMDMATRIX mResult;

    // x.x,y.x,z.x,w.x
    mResult.r[0] = _mm256_permute2f128_pd(vTemp1, vTemp2, 0x20);
    // x.y,y.y,z.y,w.y
    mResult.r[1] = _mm256_permute2f128_pd(vTemp3, vTemp4, 0x20);
    // x.z,y.z,z.z,w.z
    mResult.r[2] = _mm256_permute2f128_pd(vTemp1, vTemp2, 0x31);
    // x.w,y.w,z.w,w.w
    mResult.r[3] = _mm256_permute2f128_pd(vTemp3, vTemp4, 0x31);
    return mResult;
#else
    return XMDLoadDouble3x4(static_cast<const XMDOUBLE3X4*>(pSource));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDMATRIX XM_CALLCONV XMDLoadDouble4x4(const XMDOUBLE4X4* pSource) noexcept
{
    assert(pSource);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDMATRIX M;
    M.r[0].vector4_f64[0] = pSource->m[0][0];
    M.r[0].vector4_f64[1] = pSource->m[0][1];
    M.r[0].vector4_f64[2] = pSource->m[0][2];
    M.r[0].vector4_f64[3] = pSource->m[0][3];

    M.r[1].vector4_f64[0] = pSource->m[1][0];
    M.r[1].vector4_f64[1] = pSource->m[1][1];
    M.r[1].vector4_f64[2] = pSource->m[1][2];
    M.r[1].vector4_f64[3] = pSource->m[1][3];

    M.r[2].vector4_f64[0] = pSource->m[2][0];
    M.r[2].vector4_f64[1] = pSource->m[2][1];
    M.r[2].vector4_f64[2] = pSource->m[2][2];
    M.r[2].vector4_f64[3] = pSource->m[2][3];

    M.r[3].vector4_f64[0] = pSource->m[3][0];
    M.r[3].vector4_f64[1] = pSource->m[3][1];
    M.r[3].vector4_f64[2] = pSource->m[3][2];
    M.r[3].vector4_f64[3] = pSource->m[3][3];
    return M;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = XMDVECTOR{ { wasm_v128_load(pSource->m[0]), wasm_v128_load(&pSource->m[0][2]) } };
    M.r[1] = XMDVECTOR{ { wasm_v128_load(pSource->m[1]), wasm_v128_load(&pSource->m[1][2]) } };
    M.r[2] = XMDVECTOR{ { wasm_v128_load(pSource->m[2]), wasm_v128_load(&pSource->m[2][2]) } };
    M.r[3] = XMDVECTOR{ { wasm_v128_load(pSource->m[3]), wasm_v128_load(&pSource->m[3][2]) } };
    return M;
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = XMDVECTOR{ { vld1q_f64(&pSource->_11), vld1q_f64(&pSource->_13) } };
    M.r[1] = XMDVECTOR{ { vld1q_f64(&pSource->_21), vld1q_f64(&pSource->_23) } };
    M.r[2] = XMDVECTOR{ { vld1q_f64(&pSource->_31), vld1q_f64(&pSource->_33) } };
    M.r[3] = XMDVECTOR{ { vld1q_f64(&pSource->_41), vld1q_f64(&pSource->_43) } };
    return M;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = _mm256_loadu_pd(&pSource->_11);
    M.r[1] = _mm256_loadu_pd(&pSource->_21);
    M.r[2] = _mm256_loadu_pd(&pSource->_31);
    M.r[3] = _mm256_loadu_pd(&pSource->_41);
    return M;
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDMATRIX XM_CALLCONV XMDLoadDouble4x4A(const XMDOUBLE4X4A* pSource) noexcept
{
    assert(pSource);
    assert((reinterpret_cast<uintptr_t>(pSource) & 0x1F) == 0);
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = _mm256_load_pd(&pSource->_11);
    M.r[1] = _mm256_load_pd(&pSource->_21);
    M.r[2] = _mm256_load_pd(&pSource->_31);
    M.r[3] = _mm256_load_pd(&pSource->_41);
    return M;
#else
    return XMDLoadDouble4x4(static_cast<const XMDOUBLE4X4*>(pSource));
#endif
}

/****************************************************************************
 *
 * Vector and matrix store operations
 *
 ****************************************************************************/
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreLongLong(uint64_t* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *pDestination = XMDVectorGetIntX(V);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(pDestination, V.val[0], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_u64(pDestination, vreinterpretq_u64_f64(V.val[0]), 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storel_epi64(reinterpret_cast<__m128i*>(pDestination), _mm_castpd_si128(_mm256_castpd256_pd128(V)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble(double* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    *pDestination = XMDVectorGetX(V);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store64_lane(pDestination, V.val[0], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_lane_f64(pDestination, V.val[0], 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_sd(pDestination, _mm256_castpd256_pd128(V));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreLongLong2(uint64_t* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination[0] = V.vector4_u64[0];
    pDestination[1] = V.vector4_u64[1];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination, V.val[0]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_u64(pDestination, vreinterpretq_u64_f64(V.val[0]));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(pDestination), _mm_castpd_si128(_mm256_castpd256_pd128(V)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreLongLong2A(uint64_t* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination[0] = V.vector4_u64[0];
    pDestination[1] = V.vector4_u64[1];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDStoreLongLong2(pDestination, V);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_u64(pDestination, vreinterpretq_u64_f64(V.val[0]));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_si128(reinterpret_cast<__m128i*>(pDestination), _mm_castpd_si128(_mm256_castpd256_pd128(V)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble2(XMDOUBLE2* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = V.vector4_f64[0];
    pDestination->y = V.vector4_f64[1];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination, V.val[0]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->x, V.val[0]);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storeu_pd(&pDestination->x, _mm256_castpd256_pd128(V));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble2A(XMDOUBLE2A* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = V.vector4_f64[0];
    pDestination->y = V.vector4_f64[1];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDStoreDouble2(pDestination, V);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->x, V.val[0]);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_pd(&pDestination->x, _mm256_castpd256_pd128(V));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreSLongLong2(XMLONGLONG2* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = MathInternal::truncate_s64_scalar(V.vector4_f64[0]);
    pDestination->y = MathInternal::truncate_s64_scalar(V.vector4_f64[1]);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    pDestination->x = MathInternal::truncate_s64_scalar(XMDVectorGetX(V));
    pDestination->y = MathInternal::truncate_s64_scalar(XMDVectorGetY(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    int64x2_t iv = vcvtq_s64_f64(V.val[0]);
    vst1q_s64(reinterpret_cast<int64_t*>(pDestination), iv);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i xy = MathInternal::convert_s64_pair(_mm256_castpd256_pd128(V));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(pDestination), xy);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreULongLong2(XMULONGLONG2* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = MathInternal::truncate_u64_scalar(V.vector4_f64[0]);
    pDestination->y = MathInternal::truncate_u64_scalar(V.vector4_f64[1]);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    pDestination->x = MathInternal::truncate_u64_scalar(XMDVectorGetX(V));
    pDestination->y = MathInternal::truncate_u64_scalar(XMDVectorGetY(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    uint64x2_t iv = vcvtq_u64_f64(V.val[0]);
    vst1q_u64(reinterpret_cast<uint64_t*>(pDestination), iv);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i xy = MathInternal::convert_u64_pair(_mm256_castpd256_pd128(V));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(pDestination), xy);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreLongLong3(uint64_t* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination[0] = V.vector4_u64[0];
    pDestination[1] = V.vector4_u64[1];
    pDestination[2] = V.vector4_u64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination, V.val[0]);
    wasm_v128_store64_lane(pDestination + 2, V.val[1], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_u64(pDestination, vreinterpretq_u64_f64(V.val[0]));
    vst1q_lane_u64(pDestination + 2, vreinterpretq_u64_f64(V.val[1]), 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(pDestination), _mm_castpd_si128(_mm256_castpd256_pd128(V)));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(pDestination + 2), _mm_castpd_si128(_mm256_extractf128_pd(V, 1)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreLongLong3A(uint64_t* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination[0] = V.vector4_u64[0];
    pDestination[1] = V.vector4_u64[1];
    pDestination[2] = V.vector4_u64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDStoreLongLong3(pDestination, V);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_u64(pDestination, vreinterpretq_u64_f64(V.val[0]));
    vst1q_lane_u64(pDestination + 2, vreinterpretq_u64_f64(V.val[1]), 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_si128(reinterpret_cast<__m128i*>(pDestination), _mm_castpd_si128(_mm256_castpd256_pd128(V)));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(pDestination + 2), _mm_castpd_si128(_mm256_extractf128_pd(V, 1)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble3(XMDOUBLE3* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = V.vector4_f64[0];
    pDestination->y = V.vector4_f64[1];
    pDestination->z = V.vector4_f64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination, V.val[0]);
    wasm_v128_store64_lane(&pDestination->z, V.val[1], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->x, V.val[0]);
    vst1q_lane_f64(&pDestination->z, V.val[1], 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_storeu_pd(&pDestination->x, _mm256_castpd256_pd128(V));
    _mm_store_sd(&pDestination->z, _mm256_extractf128_pd(V, 1));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble3A(XMDOUBLE3A* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = V.vector4_f64[0];
    pDestination->y = V.vector4_f64[1];
    pDestination->z = V.vector4_f64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDStoreDouble3(pDestination, V);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->x, V.val[0]);
    vst1q_lane_f64(&pDestination->z, V.val[1], 0);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm_store_pd(&pDestination->x, _mm256_castpd256_pd128(V));
    _mm_store_sd(&pDestination->z, _mm256_extractf128_pd(V, 1));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreSLongLong3(XMLONGLONG3* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = MathInternal::truncate_s64_scalar(V.vector4_f64[0]);
    pDestination->y = MathInternal::truncate_s64_scalar(V.vector4_f64[1]);
    pDestination->z = MathInternal::truncate_s64_scalar(V.vector4_f64[2]);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    pDestination->x = MathInternal::truncate_s64_scalar(XMDVectorGetX(V));
    pDestination->y = MathInternal::truncate_s64_scalar(XMDVectorGetY(V));
    pDestination->z = MathInternal::truncate_s64_scalar(XMDVectorGetZ(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    int64x2_t iv = vcvtq_s64_f64(V.val[0]);
    vst1q_s64(reinterpret_cast<int64_t*>(pDestination), iv);
    pDestination->z = vcvtd_s64_f64(vgetq_lane_f64(V.val[1], 0));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i xy = MathInternal::convert_s64_pair(_mm256_castpd256_pd128(V));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(pDestination), xy);
    pDestination->z = MathInternal::truncate_s64_scalar(_mm_cvtsd_f64(_mm256_extractf128_pd(V, 1)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreULongLong3(XMULONGLONG3* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = MathInternal::truncate_u64_scalar(V.vector4_f64[0]);
    pDestination->y = MathInternal::truncate_u64_scalar(V.vector4_f64[1]);
    pDestination->z = MathInternal::truncate_u64_scalar(V.vector4_f64[2]);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    pDestination->x = MathInternal::truncate_u64_scalar(XMDVectorGetX(V));
    pDestination->y = MathInternal::truncate_u64_scalar(XMDVectorGetY(V));
    pDestination->z = MathInternal::truncate_u64_scalar(XMDVectorGetZ(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    uint64x2_t iv = vcvtq_u64_f64(V.val[0]);
    vst1q_u64(reinterpret_cast<uint64_t*>(pDestination), iv);
    pDestination->z = vcvtd_u64_f64(vgetq_lane_f64(V.val[1], 0));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m128i xy = MathInternal::convert_u64_pair(_mm256_castpd256_pd128(V));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(pDestination), xy);
    pDestination->z = MathInternal::truncate_u64_scalar(_mm_cvtsd_f64(_mm256_extractf128_pd(V, 1)));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreLongLong4(uint64_t* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination[0] = V.vector4_u64[0];
    pDestination[1] = V.vector4_u64[1];
    pDestination[2] = V.vector4_u64[2];
    pDestination[3] = V.vector4_u64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination, V.val[0]);
    wasm_v128_store(pDestination + 2, V.val[1]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_u64(pDestination, vreinterpretq_u64_f64(V.val[0]));
    vst1q_u64(pDestination + 2, vreinterpretq_u64_f64(V.val[1]));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pDestination), _mm256_castpd_si256(V));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreLongLong4A(uint64_t* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination[0] = V.vector4_u64[0];
    pDestination[1] = V.vector4_u64[1];
    pDestination[2] = V.vector4_u64[2];
    pDestination[3] = V.vector4_u64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDStoreLongLong4(pDestination, V);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_u64(pDestination, vreinterpretq_u64_f64(V.val[0]));
    vst1q_u64(pDestination + 2, vreinterpretq_u64_f64(V.val[1]));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm256_store_si256(reinterpret_cast<__m256i*>(pDestination), _mm256_castpd_si256(V));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble4(XMDOUBLE4* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = V.vector4_f64[0];
    pDestination->y = V.vector4_f64[1];
    pDestination->z = V.vector4_f64[2];
    pDestination->w = V.vector4_f64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination, V.val[0]);
    wasm_v128_store(&pDestination->z, V.val[1]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->x, V.val[0]);
    vst1q_f64(&pDestination->z, V.val[1]);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm256_storeu_pd(&pDestination->x, V);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble4A(XMDOUBLE4A* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = V.vector4_f64[0];
    pDestination->y = V.vector4_f64[1];
    pDestination->z = V.vector4_f64[2];
    pDestination->w = V.vector4_f64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XMDStoreDouble4(pDestination, V);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->x, V.val[0]);
    vst1q_f64(&pDestination->z, V.val[1]);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm256_store_pd(&pDestination->x, V);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreSLongLong4(XMLONGLONG4* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = MathInternal::truncate_s64_scalar(V.vector4_f64[0]);
    pDestination->y = MathInternal::truncate_s64_scalar(V.vector4_f64[1]);
    pDestination->z = MathInternal::truncate_s64_scalar(V.vector4_f64[2]);
    pDestination->w = MathInternal::truncate_s64_scalar(V.vector4_f64[3]);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    pDestination->x = MathInternal::truncate_s64_scalar(XMDVectorGetX(V));
    pDestination->y = MathInternal::truncate_s64_scalar(XMDVectorGetY(V));
    pDestination->z = MathInternal::truncate_s64_scalar(XMDVectorGetZ(V));
    pDestination->w = MathInternal::truncate_s64_scalar(XMDVectorGetW(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    int64x2_t ivLow  = vcvtq_s64_f64(V.val[0]);
    int64x2_t ivHigh = vcvtq_s64_f64(V.val[1]);
    vst1q_s64(reinterpret_cast<int64_t*>(pDestination), ivLow);
    vst1q_s64(reinterpret_cast<int64_t*>(pDestination) + 2, ivHigh);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // In case of positive overflow, detect it
    XMDVECTOR vOverflow = _mm256_cmp_pd(V, g_XMDMaxInt, _CMP_GT_OQ);
    // Double to int conversion
    __m256i vResulti = MathInternal::truncate_s64_avx_m256d(V);
    // If there was positive overflow, set to 0x7FFFFFFFFFFFFFFF
    XMDVECTOR vResult = _mm256_and_pd(vOverflow, g_XMDAbsMask);
    vOverflow         = _mm256_andnot_pd(vOverflow, _mm256_castsi256_pd(vResulti));
    vOverflow         = _mm256_or_pd(vOverflow, vResult);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pDestination), _mm256_castpd_si256(vOverflow));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreULongLong4(XMULONGLONG4* pDestination, FXMDVECTOR V) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->x = MathInternal::truncate_u64_scalar(V.vector4_f64[0]);
    pDestination->y = MathInternal::truncate_u64_scalar(V.vector4_f64[1]);
    pDestination->z = MathInternal::truncate_u64_scalar(V.vector4_f64[2]);
    pDestination->w = MathInternal::truncate_u64_scalar(V.vector4_f64[3]);
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    pDestination->x = MathInternal::truncate_u64_scalar(XMDVectorGetX(V));
    pDestination->y = MathInternal::truncate_u64_scalar(XMDVectorGetY(V));
    pDestination->z = MathInternal::truncate_u64_scalar(XMDVectorGetZ(V));
    pDestination->w = MathInternal::truncate_u64_scalar(XMDVectorGetW(V));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    uint64x2_t ivLow  = vcvtq_u64_f64(V.val[0]);
    uint64x2_t ivHigh = vcvtq_u64_f64(V.val[1]);
    vst1q_u64(reinterpret_cast<uint64_t*>(pDestination), ivLow);
    vst1q_u64(reinterpret_cast<uint64_t*>(pDestination) + 2, ivHigh);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // Clamp to >=0
    XMDVECTOR vResult = _mm256_max_pd(V, g_XMDZero);
    // Any numbers that are too big, set to 0xFFFFFFFFFFFFFFFFU
    XMDVECTOR vOverflow = _mm256_cmp_pd(vResult, g_XMDMaxUInt, _CMP_GT_OQ);
    XMDVECTOR vValue    = g_XMDUnsignedFix;
    // Too large for a signed integer?
    XMDVECTOR vMask = _mm256_cmp_pd(vResult, vValue, _CMP_GE_OQ);
    // Zero for numbers lower than 0x8000000000000000, 2^63 otherwise
    vValue = _mm256_and_pd(vValue, vMask);
    // Perform fixup only on numbers too large (Keeps low bit precision)
    vResult          = _mm256_sub_pd(vResult, vValue);
    __m256i vResulti = MathInternal::truncate_s64_avx_m256d(vResult);
    // Convert from signed to unsigned only if greater than 0x8000000000000000
    vMask   = _mm256_and_pd(vMask, g_XMDNegativeZero);
    vResult = _mm256_xor_pd(_mm256_castsi256_pd(vResulti), vMask);
    // On those that are too large, set to 0xFFFFFFFFFFFFFFFF
    vResult = _mm256_or_pd(vResult, vOverflow);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pDestination), _mm256_castpd_si256(vResult));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble3x3(XMDOUBLE3X3* pDestination, FXMDMATRIX M) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->m[0][0] = M.r[0].vector4_f64[0];
    pDestination->m[0][1] = M.r[0].vector4_f64[1];
    pDestination->m[0][2] = M.r[0].vector4_f64[2];

    pDestination->m[1][0] = M.r[1].vector4_f64[0];
    pDestination->m[1][1] = M.r[1].vector4_f64[1];
    pDestination->m[1][2] = M.r[1].vector4_f64[2];

    pDestination->m[2][0] = M.r[2].vector4_f64[0];
    pDestination->m[2][1] = M.r[2].vector4_f64[1];
    pDestination->m[2][2] = M.r[2].vector4_f64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination->m[0], M.r[0].val[0]);
    wasm_v128_store64_lane(&pDestination->m[0][2], M.r[0].val[1], 0);
    wasm_v128_store(pDestination->m[1], M.r[1].val[0]);
    wasm_v128_store64_lane(&pDestination->m[1][2], M.r[1].val[1], 0);
    wasm_v128_store(pDestination->m[2], M.r[2].val[0]);
    wasm_v128_store64_lane(&pDestination->m[2][2], M.r[2].val[1], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->m[0][0], M.r[0].val[0]);
    vst1_f64(&pDestination->m[0][2], vget_low_f64(M.r[0].val[1]));
    vst1q_f64(&pDestination->m[1][0], M.r[1].val[0]);
    vst1_f64(&pDestination->m[1][2], vget_low_f64(M.r[1].val[1]));
    vst1q_f64(&pDestination->m[2][0], M.r[2].val[0]);
    vst1_f64(&pDestination->m[2][2], vget_low_f64(M.r[2].val[1]));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm256_storeu_pd(&pDestination->m[0][0], M.r[0]);
    _mm256_storeu_pd(&pDestination->m[1][0], M.r[1]);
    _mm_storeu_pd(&pDestination->m[2][0], _mm256_castpd256_pd128(M.r[2]));
    _mm_store_sd(&pDestination->m[2][2], _mm256_extractf128_pd(M.r[2], 1));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble4x3(XMDOUBLE4X3* pDestination, FXMDMATRIX M) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->m[0][0] = M.r[0].vector4_f64[0];
    pDestination->m[0][1] = M.r[0].vector4_f64[1];
    pDestination->m[0][2] = M.r[0].vector4_f64[2];

    pDestination->m[1][0] = M.r[1].vector4_f64[0];
    pDestination->m[1][1] = M.r[1].vector4_f64[1];
    pDestination->m[1][2] = M.r[1].vector4_f64[2];

    pDestination->m[2][0] = M.r[2].vector4_f64[0];
    pDestination->m[2][1] = M.r[2].vector4_f64[1];
    pDestination->m[2][2] = M.r[2].vector4_f64[2];

    pDestination->m[3][0] = M.r[3].vector4_f64[0];
    pDestination->m[3][1] = M.r[3].vector4_f64[1];
    pDestination->m[3][2] = M.r[3].vector4_f64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination->m[0], M.r[0].val[0]);
    wasm_v128_store64_lane(&pDestination->m[0][2], M.r[0].val[1], 0);
    wasm_v128_store(pDestination->m[1], M.r[1].val[0]);
    wasm_v128_store64_lane(&pDestination->m[1][2], M.r[1].val[1], 0);
    wasm_v128_store(pDestination->m[2], M.r[2].val[0]);
    wasm_v128_store64_lane(&pDestination->m[2][2], M.r[2].val[1], 0);
    wasm_v128_store(pDestination->m[3], M.r[3].val[0]);
    wasm_v128_store64_lane(&pDestination->m[3][2], M.r[3].val[1], 0);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->m[0][0], M.r[0].val[0]);
    vst1_f64(&pDestination->m[0][2], vget_low_f64(M.r[0].val[1]));
    vst1q_f64(&pDestination->m[1][0], M.r[1].val[0]);
    vst1_f64(&pDestination->m[1][2], vget_low_f64(M.r[1].val[1]));
    vst1q_f64(&pDestination->m[2][0], M.r[2].val[0]);
    vst1_f64(&pDestination->m[2][2], vget_low_f64(M.r[2].val[1]));
    vst1q_f64(&pDestination->m[3][0], M.r[3].val[0]);
    vst1_f64(&pDestination->m[3][2], vget_low_f64(M.r[3].val[1]));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm256_storeu_pd(&pDestination->m[0][0], M.r[0]);
    _mm256_storeu_pd(&pDestination->m[1][0], M.r[1]);
    _mm256_storeu_pd(&pDestination->m[2][0], M.r[2]);
    _mm_storeu_pd(&pDestination->m[3][0], _mm256_castpd256_pd128(M.r[3]));
    _mm_store_sd(&pDestination->m[3][2], _mm256_extractf128_pd(M.r[3], 1));
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble4x3A(XMDOUBLE4X3A* pDestination, FXMDMATRIX M) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
    XMDStoreDouble4x3(pDestination, M);
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble3x4(XMDOUBLE3X4* pDestination, FXMDMATRIX M) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->m[0][0] = M.r[0].vector4_f64[0];
    pDestination->m[0][1] = M.r[1].vector4_f64[0];
    pDestination->m[0][2] = M.r[2].vector4_f64[0];
    pDestination->m[0][3] = M.r[3].vector4_f64[0];

    pDestination->m[1][0] = M.r[0].vector4_f64[1];
    pDestination->m[1][1] = M.r[1].vector4_f64[1];
    pDestination->m[1][2] = M.r[2].vector4_f64[1];
    pDestination->m[1][3] = M.r[3].vector4_f64[1];

    pDestination->m[2][0] = M.r[0].vector4_f64[2];
    pDestination->m[2][1] = M.r[1].vector4_f64[2];
    pDestination->m[2][2] = M.r[2].vector4_f64[2];
    pDestination->m[2][3] = M.r[3].vector4_f64[2];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDMATRIX transpose = XMDMatrixTranspose(M);
    wasm_v128_store(pDestination->m[0], transpose.r[0].val[0]);
    wasm_v128_store(&pDestination->m[0][2], transpose.r[0].val[1]);
    wasm_v128_store(pDestination->m[1], transpose.r[1].val[0]);
    wasm_v128_store(&pDestination->m[1][2], transpose.r[1].val[1]);
    wasm_v128_store(pDestination->m[2], transpose.r[2].val[0]);
    wasm_v128_store(&pDestination->m[2][2], transpose.r[2].val[1]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->m[0][0], vzip1q_f64(M.r[0].val[0], M.r[1].val[0]));
    vst1q_f64(&pDestination->m[0][2], vzip1q_f64(M.r[2].val[0], M.r[3].val[0]));
    vst1q_f64(&pDestination->m[1][0], vzip2q_f64(M.r[0].val[0], M.r[1].val[0]));
    vst1q_f64(&pDestination->m[1][2], vzip2q_f64(M.r[2].val[0], M.r[3].val[0]));
    vst1q_f64(&pDestination->m[2][0], vzip1q_f64(M.r[0].val[1], M.r[1].val[1]));
    vst1q_f64(&pDestination->m[2][2], vzip1q_f64(M.r[2].val[1], M.r[3].val[1]));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // x.x,y.x,x.z,y.z
    XMDVECTOR vTemp1 = _mm256_unpacklo_pd(M.r[0], M.r[1]);
    // x.y,y.y,x.w,y.w
    XMDVECTOR vTemp3 = _mm256_unpackhi_pd(M.r[0], M.r[1]);
    // z.x,w.x,z.z,w.z
    XMDVECTOR vTemp2 = _mm256_unpacklo_pd(M.r[2], M.r[3]);
    // z.y,w.y,z.w,w.w
    XMDVECTOR vTemp4 = _mm256_unpackhi_pd(M.r[2], M.r[3]);

    // x.x,y.x,z.x,w.x
    XMDVECTOR r0 = _mm256_permute2f128_pd(vTemp1, vTemp2, 0x20);
    // x.y,y.y,z.y,w.y
    XMDVECTOR r1 = _mm256_permute2f128_pd(vTemp3, vTemp4, 0x20);
    // x.z,y.z,z.z,w.z
    XMDVECTOR r2 = _mm256_permute2f128_pd(vTemp1, vTemp2, 0x31);

    _mm256_storeu_pd(&pDestination->m[0][0], r0);
    _mm256_storeu_pd(&pDestination->m[1][0], r1);
    _mm256_storeu_pd(&pDestination->m[2][0], r2);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble3x4A(XMDOUBLE3X4A* pDestination, FXMDMATRIX M) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // x.x,y.x,x.z,y.z
    XMDVECTOR vTemp1 = _mm256_unpacklo_pd(M.r[0], M.r[1]);
    // x.y,y.y,x.w,y.w
    XMDVECTOR vTemp3 = _mm256_unpackhi_pd(M.r[0], M.r[1]);
    // z.x,w.x,z.z,w.z
    XMDVECTOR vTemp2 = _mm256_unpacklo_pd(M.r[2], M.r[3]);
    // z.y,w.y,z.w,w.w
    XMDVECTOR vTemp4 = _mm256_unpackhi_pd(M.r[2], M.r[3]);

    // x.x,y.x,z.x,w.x
    XMDVECTOR r0 = _mm256_permute2f128_pd(vTemp1, vTemp2, 0x20);
    // x.y,y.y,z.y,w.y
    XMDVECTOR r1 = _mm256_permute2f128_pd(vTemp3, vTemp4, 0x20);
    // x.z,y.z,z.z,w.z
    XMDVECTOR r2 = _mm256_permute2f128_pd(vTemp1, vTemp2, 0x31);

    _mm256_store_pd(&pDestination->m[0][0], r0);
    _mm256_store_pd(&pDestination->m[1][0], r1);
    _mm256_store_pd(&pDestination->m[2][0], r2);
#else
    XMDStoreDouble3x4(static_cast<XMDOUBLE3X4*>(pDestination), M);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble4x4(XMDOUBLE4X4* pDestination, FXMDMATRIX M) noexcept
{
    assert(pDestination);
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    pDestination->m[0][0] = M.r[0].vector4_f64[0];
    pDestination->m[0][1] = M.r[0].vector4_f64[1];
    pDestination->m[0][2] = M.r[0].vector4_f64[2];
    pDestination->m[0][3] = M.r[0].vector4_f64[3];

    pDestination->m[1][0] = M.r[1].vector4_f64[0];
    pDestination->m[1][1] = M.r[1].vector4_f64[1];
    pDestination->m[1][2] = M.r[1].vector4_f64[2];
    pDestination->m[1][3] = M.r[1].vector4_f64[3];

    pDestination->m[2][0] = M.r[2].vector4_f64[0];
    pDestination->m[2][1] = M.r[2].vector4_f64[1];
    pDestination->m[2][2] = M.r[2].vector4_f64[2];
    pDestination->m[2][3] = M.r[2].vector4_f64[3];

    pDestination->m[3][0] = M.r[3].vector4_f64[0];
    pDestination->m[3][1] = M.r[3].vector4_f64[1];
    pDestination->m[3][2] = M.r[3].vector4_f64[2];
    pDestination->m[3][3] = M.r[3].vector4_f64[3];
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    wasm_v128_store(pDestination->m[0], M.r[0].val[0]);
    wasm_v128_store(&pDestination->m[0][2], M.r[0].val[1]);
    wasm_v128_store(pDestination->m[1], M.r[1].val[0]);
    wasm_v128_store(&pDestination->m[1][2], M.r[1].val[1]);
    wasm_v128_store(pDestination->m[2], M.r[2].val[0]);
    wasm_v128_store(&pDestination->m[2][2], M.r[2].val[1]);
    wasm_v128_store(pDestination->m[3], M.r[3].val[0]);
    wasm_v128_store(&pDestination->m[3][2], M.r[3].val[1]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    vst1q_f64(&pDestination->_11, M.r[0].val[0]);
    vst1q_f64(&pDestination->_13, M.r[0].val[1]);
    vst1q_f64(&pDestination->_21, M.r[1].val[0]);
    vst1q_f64(&pDestination->_23, M.r[1].val[1]);
    vst1q_f64(&pDestination->_31, M.r[2].val[0]);
    vst1q_f64(&pDestination->_33, M.r[2].val[1]);
    vst1q_f64(&pDestination->_41, M.r[3].val[0]);
    vst1q_f64(&pDestination->_43, M.r[3].val[1]);
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm256_storeu_pd(&pDestination->_11, M.r[0]);
    _mm256_storeu_pd(&pDestination->_21, M.r[1]);
    _mm256_storeu_pd(&pDestination->_31, M.r[2]);
    _mm256_storeu_pd(&pDestination->_41, M.r[3]);
#endif
}

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline void XM_CALLCONV XMDStoreDouble4x4A(XMDOUBLE4X4A* pDestination, FXMDMATRIX M) noexcept
{
    assert(pDestination);
    assert((reinterpret_cast<uintptr_t>(pDestination) & 0x1F) == 0);
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
    _mm256_store_pd(&pDestination->_11, M.r[0]);
    _mm256_store_pd(&pDestination->_21, M.r[1]);
    _mm256_store_pd(&pDestination->_31, M.r[2]);
    _mm256_store_pd(&pDestination->_41, M.r[3]);
#else
    XMDStoreDouble4x4(static_cast<XMDOUBLE4X4*>(pDestination), M);
#endif
}
