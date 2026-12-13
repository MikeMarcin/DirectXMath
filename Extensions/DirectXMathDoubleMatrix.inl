//-------------------------------------------------------------------------------------
// DirectXMathDoubleMatrix.inl -- Double-precision extension for SIMD C++ Math library
//
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
//
// https://go.microsoft.com/fwlink/?LinkID=615560
//-------------------------------------------------------------------------------------

#pragma once

/****************************************************************************
 *
 * Matrix
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
// Comparison operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(push)
#pragma float_control(precise, on)
#endif

// Return true if any entry in the matrix is NaN
inline bool XM_CALLCONV XMDMatrixIsNaN(FXMDMATRIX M) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_) \
    || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
    return XMDVector4IsNaN(M.r[0]) || XMDVector4IsNaN(M.r[1]) || XMDVector4IsNaN(M.r[2]) || XMDVector4IsNaN(M.r[3]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    // FMIN propagates a NaN from either input. Reduce all eight halves first.
    float64x2_t vTemp = vminq_f64(M.r[0].val[0], M.r[0].val[1]);
    for (size_t row = 1; row < 4; ++row)
        vTemp = vminq_f64(vTemp, vminq_f64(M.r[row].val[0], M.r[row].val[1]));
    return vminvq_u32(vreinterpretq_u32_u64(vceqq_f64(vTemp, vTemp))) != UINT32_MAX;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const XMDVECTOR vTemp1 = _mm256_cmp_pd(M.r[0], M.r[1], _CMP_UNORD_Q);
    const XMDVECTOR vTemp2 = _mm256_cmp_pd(M.r[2], M.r[3], _CMP_UNORD_Q);
    return _mm256_movemask_pd(_mm256_or_pd(vTemp1, vTemp2)) != 0;
#endif
}

#if !defined(_XM_DOUBLE_NO_INTRINSICS_) && defined(_MSC_VER) && !defined(__INTEL_COMPILER)
#pragma float_control(pop)
#endif

//------------------------------------------------------------------------------
// Return true if any entry in the matrix is +/-INF

inline bool XM_CALLCONV XMDMatrixIsInfinite(FXMDMATRIX M) noexcept
{
    const XMDVECTOR mask01 = XMDVectorOrInt(XMDVectorIsInfinite(M.r[0]), XMDVectorIsInfinite(M.r[1]));
    const XMDVECTOR mask23 = XMDVectorOrInt(XMDVectorIsInfinite(M.r[2]), XMDVectorIsInfinite(M.r[3]));
    return MathInternal::mask_any_full(XMDVectorOrInt(mask01, mask23));
}

//------------------------------------------------------------------------------
// Return true if the XMDMatrix is equal to identity

inline bool XM_CALLCONV XMDMatrixIsIdentity(FXMDMATRIX M) noexcept
{
    XMDVECTOR vTemp1 = XMDVectorEqual(M.r[0], g_XMDIdentityR0.v);
    XMDVECTOR vTemp2 = XMDVectorEqual(M.r[1], g_XMDIdentityR1.v);
    XMDVECTOR vTemp3 = XMDVectorEqual(M.r[2], g_XMDIdentityR2.v);
    XMDVECTOR vTemp4 = XMDVectorEqual(M.r[3], g_XMDIdentityR3.v);
    vTemp1           = XMDVectorAndInt(vTemp1, vTemp2);
    vTemp3           = XMDVectorAndInt(vTemp3, vTemp4);
    vTemp1           = XMDVectorAndInt(vTemp1, vTemp3);
    return MathInternal::mask_all_full(vTemp1);
}

//------------------------------------------------------------------------------
// Computation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// Perform a 4x4 matrix multiply by a 4x4 matrix

inline XMDMATRIX XM_CALLCONV XMDMatrixMultiply(FXMDMATRIX M1, CXMDMATRIX M2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDMATRIX mResult;
    // Cache the invariants in registers
    double x = M1.m[0][0];
    double y = M1.m[0][1];
    double z = M1.m[0][2];
    double w = M1.m[0][3];
    // Perform the operation on the first row
    mResult.m[0][0] = (M2.m[0][0] * x) + (M2.m[1][0] * y) + (M2.m[2][0] * z) + (M2.m[3][0] * w);
    mResult.m[0][1] = (M2.m[0][1] * x) + (M2.m[1][1] * y) + (M2.m[2][1] * z) + (M2.m[3][1] * w);
    mResult.m[0][2] = (M2.m[0][2] * x) + (M2.m[1][2] * y) + (M2.m[2][2] * z) + (M2.m[3][2] * w);
    mResult.m[0][3] = (M2.m[0][3] * x) + (M2.m[1][3] * y) + (M2.m[2][3] * z) + (M2.m[3][3] * w);
    // Repeat for all the other rows
    x               = M1.m[1][0];
    y               = M1.m[1][1];
    z               = M1.m[1][2];
    w               = M1.m[1][3];
    mResult.m[1][0] = (M2.m[0][0] * x) + (M2.m[1][0] * y) + (M2.m[2][0] * z) + (M2.m[3][0] * w);
    mResult.m[1][1] = (M2.m[0][1] * x) + (M2.m[1][1] * y) + (M2.m[2][1] * z) + (M2.m[3][1] * w);
    mResult.m[1][2] = (M2.m[0][2] * x) + (M2.m[1][2] * y) + (M2.m[2][2] * z) + (M2.m[3][2] * w);
    mResult.m[1][3] = (M2.m[0][3] * x) + (M2.m[1][3] * y) + (M2.m[2][3] * z) + (M2.m[3][3] * w);
    x               = M1.m[2][0];
    y               = M1.m[2][1];
    z               = M1.m[2][2];
    w               = M1.m[2][3];
    mResult.m[2][0] = (M2.m[0][0] * x) + (M2.m[1][0] * y) + (M2.m[2][0] * z) + (M2.m[3][0] * w);
    mResult.m[2][1] = (M2.m[0][1] * x) + (M2.m[1][1] * y) + (M2.m[2][1] * z) + (M2.m[3][1] * w);
    mResult.m[2][2] = (M2.m[0][2] * x) + (M2.m[1][2] * y) + (M2.m[2][2] * z) + (M2.m[3][2] * w);
    mResult.m[2][3] = (M2.m[0][3] * x) + (M2.m[1][3] * y) + (M2.m[2][3] * z) + (M2.m[3][3] * w);
    x               = M1.m[3][0];
    y               = M1.m[3][1];
    z               = M1.m[3][2];
    w               = M1.m[3][3];
    mResult.m[3][0] = (M2.m[0][0] * x) + (M2.m[1][0] * y) + (M2.m[2][0] * z) + (M2.m[3][0] * w);
    mResult.m[3][1] = (M2.m[0][1] * x) + (M2.m[1][1] * y) + (M2.m[2][1] * z) + (M2.m[3][1] * w);
    mResult.m[3][2] = (M2.m[0][2] * x) + (M2.m[1][2] * y) + (M2.m[2][2] * z) + (M2.m[3][2] * w);
    mResult.m[3][3] = (M2.m[0][3] * x) + (M2.m[1][3] * y) + (M2.m[2][3] * z) + (M2.m[3][3] * w);
    return mResult;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDMATRIX{ XMDVector4Transform(M1.r[0], M2),
        XMDVector4Transform(M1.r[1], M2),
        XMDVector4Transform(M1.r[2], M2),
        XMDVector4Transform(M1.r[3], M2) };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDMATRIX   mResult;
    float64x2_t VL = M1.r[0].val[0];
    float64x2_t VH = M1.r[0].val[1];
    // Perform the operation on the first row
    float64x2_t vX0 = vmulq_laneq_f64(M2.r[0].val[0], VL, 0);
    float64x2_t vX1 = vmulq_laneq_f64(M2.r[0].val[1], VL, 0);
    float64x2_t vY0 = vmulq_laneq_f64(M2.r[1].val[0], VL, 1);
    float64x2_t vY1 = vmulq_laneq_f64(M2.r[1].val[1], VL, 1);
    float64x2_t vZ0 = vfmaq_laneq_f64(vX0, M2.r[2].val[0], VH, 0);
    float64x2_t vZ1 = vfmaq_laneq_f64(vX1, M2.r[2].val[1], VH, 0);
    float64x2_t vW0 = vfmaq_laneq_f64(vY0, M2.r[3].val[0], VH, 1);
    float64x2_t vW1 = vfmaq_laneq_f64(vY1, M2.r[3].val[1], VH, 1);
    mResult.r[0]    = XMDVECTOR{ { vaddq_f64(vZ0, vW0), vaddq_f64(vZ1, vW1) } };
    // Repeat for the other 3 rows
    VL           = M1.r[1].val[0];
    VH           = M1.r[1].val[1];
    vX0          = vmulq_laneq_f64(M2.r[0].val[0], VL, 0);
    vX1          = vmulq_laneq_f64(M2.r[0].val[1], VL, 0);
    vY0          = vmulq_laneq_f64(M2.r[1].val[0], VL, 1);
    vY1          = vmulq_laneq_f64(M2.r[1].val[1], VL, 1);
    vZ0          = vfmaq_laneq_f64(vX0, M2.r[2].val[0], VH, 0);
    vZ1          = vfmaq_laneq_f64(vX1, M2.r[2].val[1], VH, 0);
    vW0          = vfmaq_laneq_f64(vY0, M2.r[3].val[0], VH, 1);
    vW1          = vfmaq_laneq_f64(vY1, M2.r[3].val[1], VH, 1);
    mResult.r[1] = XMDVECTOR{ { vaddq_f64(vZ0, vW0), vaddq_f64(vZ1, vW1) } };
    VL           = M1.r[2].val[0];
    VH           = M1.r[2].val[1];
    vX0          = vmulq_laneq_f64(M2.r[0].val[0], VL, 0);
    vX1          = vmulq_laneq_f64(M2.r[0].val[1], VL, 0);
    vY0          = vmulq_laneq_f64(M2.r[1].val[0], VL, 1);
    vY1          = vmulq_laneq_f64(M2.r[1].val[1], VL, 1);
    vZ0          = vfmaq_laneq_f64(vX0, M2.r[2].val[0], VH, 0);
    vZ1          = vfmaq_laneq_f64(vX1, M2.r[2].val[1], VH, 0);
    vW0          = vfmaq_laneq_f64(vY0, M2.r[3].val[0], VH, 1);
    vW1          = vfmaq_laneq_f64(vY1, M2.r[3].val[1], VH, 1);
    mResult.r[2] = XMDVECTOR{ { vaddq_f64(vZ0, vW0), vaddq_f64(vZ1, vW1) } };
    VL           = M1.r[3].val[0];
    VH           = M1.r[3].val[1];
    vX0          = vmulq_laneq_f64(M2.r[0].val[0], VL, 0);
    vX1          = vmulq_laneq_f64(M2.r[0].val[1], VL, 0);
    vY0          = vmulq_laneq_f64(M2.r[1].val[0], VL, 1);
    vY1          = vmulq_laneq_f64(M2.r[1].val[1], VL, 1);
    vZ0          = vfmaq_laneq_f64(vX0, M2.r[2].val[0], VH, 0);
    vZ1          = vfmaq_laneq_f64(vX1, M2.r[2].val[1], VH, 0);
    vW0          = vfmaq_laneq_f64(vY0, M2.r[3].val[0], VH, 1);
    vW1          = vfmaq_laneq_f64(vY1, M2.r[3].val[1], VH, 1);
    mResult.r[3] = XMDVECTOR{ { vaddq_f64(vZ0, vW0), vaddq_f64(vZ1, vW1) } };
    return mResult;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    XMDMATRIX mResult;
    // Splat the component X,Y,Z then W
    XMDVECTOR vX = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[0]) + 0);
    XMDVECTOR vY = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[0]) + 1);
    XMDVECTOR vZ = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[0]) + 2);
    XMDVECTOR vW = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[0]) + 3);
    // Perform the operation on the first row
    vX = _mm256_mul_pd(vX, M2.r[0]);
    vY = _mm256_mul_pd(vY, M2.r[1]);
    // Perform a binary add to reduce cumulative errors
    vX           = XM256_FMADD_PD(vZ, M2.r[2], vX);
    vY           = XM256_FMADD_PD(vW, M2.r[3], vY);
    vX           = _mm256_add_pd(vX, vY);
    mResult.r[0] = vX;
    // Repeat for the other 3 rows
    vX           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[1]) + 0);
    vY           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[1]) + 1);
    vZ           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[1]) + 2);
    vW           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[1]) + 3);
    vX           = _mm256_mul_pd(vX, M2.r[0]);
    vY           = _mm256_mul_pd(vY, M2.r[1]);
    vX           = XM256_FMADD_PD(vZ, M2.r[2], vX);
    vY           = XM256_FMADD_PD(vW, M2.r[3], vY);
    vX           = _mm256_add_pd(vX, vY);
    mResult.r[1] = vX;
    vX           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[2]) + 0);
    vY           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[2]) + 1);
    vZ           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[2]) + 2);
    vW           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[2]) + 3);
    vX           = _mm256_mul_pd(vX, M2.r[0]);
    vY           = _mm256_mul_pd(vY, M2.r[1]);
    vX           = XM256_FMADD_PD(vZ, M2.r[2], vX);
    vY           = XM256_FMADD_PD(vW, M2.r[3], vY);
    vX           = _mm256_add_pd(vX, vY);
    mResult.r[2] = vX;
    vX           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[3]) + 0);
    vY           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[3]) + 1);
    vZ           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[3]) + 2);
    vW           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[3]) + 3);
    vX           = _mm256_mul_pd(vX, M2.r[0]);
    vY           = _mm256_mul_pd(vY, M2.r[1]);
    vX           = XM256_FMADD_PD(vZ, M2.r[2], vX);
    vY           = XM256_FMADD_PD(vW, M2.r[3], vY);
    vX           = _mm256_add_pd(vX, vY);
    mResult.r[3] = vX;
    return mResult;
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixMultiplyTranspose(FXMDMATRIX M1, CXMDMATRIX M2) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDMATRIX mResult;
    // Cache the invariants in registers
    double x = M2.m[0][0];
    double y = M2.m[1][0];
    double z = M2.m[2][0];
    double w = M2.m[3][0];
    // Perform the operation on the first row
    mResult.m[0][0] = (M1.m[0][0] * x) + (M1.m[0][1] * y) + (M1.m[0][2] * z) + (M1.m[0][3] * w);
    mResult.m[0][1] = (M1.m[1][0] * x) + (M1.m[1][1] * y) + (M1.m[1][2] * z) + (M1.m[1][3] * w);
    mResult.m[0][2] = (M1.m[2][0] * x) + (M1.m[2][1] * y) + (M1.m[2][2] * z) + (M1.m[2][3] * w);
    mResult.m[0][3] = (M1.m[3][0] * x) + (M1.m[3][1] * y) + (M1.m[3][2] * z) + (M1.m[3][3] * w);
    // Repeat for all the other rows
    x               = M2.m[0][1];
    y               = M2.m[1][1];
    z               = M2.m[2][1];
    w               = M2.m[3][1];
    mResult.m[1][0] = (M1.m[0][0] * x) + (M1.m[0][1] * y) + (M1.m[0][2] * z) + (M1.m[0][3] * w);
    mResult.m[1][1] = (M1.m[1][0] * x) + (M1.m[1][1] * y) + (M1.m[1][2] * z) + (M1.m[1][3] * w);
    mResult.m[1][2] = (M1.m[2][0] * x) + (M1.m[2][1] * y) + (M1.m[2][2] * z) + (M1.m[2][3] * w);
    mResult.m[1][3] = (M1.m[3][0] * x) + (M1.m[3][1] * y) + (M1.m[3][2] * z) + (M1.m[3][3] * w);
    x               = M2.m[0][2];
    y               = M2.m[1][2];
    z               = M2.m[2][2];
    w               = M2.m[3][2];
    mResult.m[2][0] = (M1.m[0][0] * x) + (M1.m[0][1] * y) + (M1.m[0][2] * z) + (M1.m[0][3] * w);
    mResult.m[2][1] = (M1.m[1][0] * x) + (M1.m[1][1] * y) + (M1.m[1][2] * z) + (M1.m[1][3] * w);
    mResult.m[2][2] = (M1.m[2][0] * x) + (M1.m[2][1] * y) + (M1.m[2][2] * z) + (M1.m[2][3] * w);
    mResult.m[2][3] = (M1.m[3][0] * x) + (M1.m[3][1] * y) + (M1.m[3][2] * z) + (M1.m[3][3] * w);
    x               = M2.m[0][3];
    y               = M2.m[1][3];
    z               = M2.m[2][3];
    w               = M2.m[3][3];
    mResult.m[3][0] = (M1.m[0][0] * x) + (M1.m[0][1] * y) + (M1.m[0][2] * z) + (M1.m[0][3] * w);
    mResult.m[3][1] = (M1.m[1][0] * x) + (M1.m[1][1] * y) + (M1.m[1][2] * z) + (M1.m[1][3] * w);
    mResult.m[3][2] = (M1.m[2][0] * x) + (M1.m[2][1] * y) + (M1.m[2][2] * z) + (M1.m[2][3] * w);
    mResult.m[3][3] = (M1.m[3][0] * x) + (M1.m[3][1] * y) + (M1.m[3][2] * z) + (M1.m[3][3] * w);
    return mResult;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDMatrixTranspose(XMDMatrixMultiply(M1, M2));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    float64x2_t VL = M1.r[0].val[0];
    float64x2_t VH = M1.r[0].val[1];
    // Perform the operation on the first row
    float64x2_t vX0  = vmulq_laneq_f64(M2.r[0].val[0], VL, 0);
    float64x2_t vX1  = vmulq_laneq_f64(M2.r[0].val[1], VL, 0);
    float64x2_t vY0  = vmulq_laneq_f64(M2.r[1].val[0], VL, 1);
    float64x2_t vY1  = vmulq_laneq_f64(M2.r[1].val[1], VL, 1);
    float64x2_t vZ0  = vfmaq_laneq_f64(vX0, M2.r[2].val[0], VH, 0);
    float64x2_t vZ1  = vfmaq_laneq_f64(vX1, M2.r[2].val[1], VH, 0);
    float64x2_t vW0  = vfmaq_laneq_f64(vY0, M2.r[3].val[0], VH, 1);
    float64x2_t vW1  = vfmaq_laneq_f64(vY1, M2.r[3].val[1], VH, 1);
    float64x2_t r0Lo = vaddq_f64(vZ0, vW0);
    float64x2_t r0Hi = vaddq_f64(vZ1, vW1);
    // Repeat for the other 3 rows
    VL               = M1.r[1].val[0];
    VH               = M1.r[1].val[1];
    vX0              = vmulq_laneq_f64(M2.r[0].val[0], VL, 0);
    vX1              = vmulq_laneq_f64(M2.r[0].val[1], VL, 0);
    vY0              = vmulq_laneq_f64(M2.r[1].val[0], VL, 1);
    vY1              = vmulq_laneq_f64(M2.r[1].val[1], VL, 1);
    vZ0              = vfmaq_laneq_f64(vX0, M2.r[2].val[0], VH, 0);
    vZ1              = vfmaq_laneq_f64(vX1, M2.r[2].val[1], VH, 0);
    vW0              = vfmaq_laneq_f64(vY0, M2.r[3].val[0], VH, 1);
    vW1              = vfmaq_laneq_f64(vY1, M2.r[3].val[1], VH, 1);
    float64x2_t r1Lo = vaddq_f64(vZ0, vW0);
    float64x2_t r1Hi = vaddq_f64(vZ1, vW1);
    VL               = M1.r[2].val[0];
    VH               = M1.r[2].val[1];
    vX0              = vmulq_laneq_f64(M2.r[0].val[0], VL, 0);
    vX1              = vmulq_laneq_f64(M2.r[0].val[1], VL, 0);
    vY0              = vmulq_laneq_f64(M2.r[1].val[0], VL, 1);
    vY1              = vmulq_laneq_f64(M2.r[1].val[1], VL, 1);
    vZ0              = vfmaq_laneq_f64(vX0, M2.r[2].val[0], VH, 0);
    vZ1              = vfmaq_laneq_f64(vX1, M2.r[2].val[1], VH, 0);
    vW0              = vfmaq_laneq_f64(vY0, M2.r[3].val[0], VH, 1);
    vW1              = vfmaq_laneq_f64(vY1, M2.r[3].val[1], VH, 1);
    float64x2_t r2Lo = vaddq_f64(vZ0, vW0);
    float64x2_t r2Hi = vaddq_f64(vZ1, vW1);
    VL               = M1.r[3].val[0];
    VH               = M1.r[3].val[1];
    vX0              = vmulq_laneq_f64(M2.r[0].val[0], VL, 0);
    vX1              = vmulq_laneq_f64(M2.r[0].val[1], VL, 0);
    vY0              = vmulq_laneq_f64(M2.r[1].val[0], VL, 1);
    vY1              = vmulq_laneq_f64(M2.r[1].val[1], VL, 1);
    vZ0              = vfmaq_laneq_f64(vX0, M2.r[2].val[0], VH, 0);
    vZ1              = vfmaq_laneq_f64(vX1, M2.r[2].val[1], VH, 0);
    vW0              = vfmaq_laneq_f64(vY0, M2.r[3].val[0], VH, 1);
    vW1              = vfmaq_laneq_f64(vY1, M2.r[3].val[1], VH, 1);
    float64x2_t r3Lo = vaddq_f64(vZ0, vW0);
    float64x2_t r3Hi = vaddq_f64(vZ1, vW1);

    // Transpose result
    return XMDMATRIX{ XMDVECTOR{ { vzip1q_f64(r0Lo, r1Lo), vzip1q_f64(r2Lo, r3Lo) } },
        XMDVECTOR{ { vzip2q_f64(r0Lo, r1Lo), vzip2q_f64(r2Lo, r3Lo) } },
        XMDVECTOR{ { vzip1q_f64(r0Hi, r1Hi), vzip1q_f64(r2Hi, r3Hi) } },
        XMDVECTOR{ { vzip2q_f64(r0Hi, r1Hi), vzip2q_f64(r2Hi, r3Hi) } } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    // Splat the component X,Y,Z then W
    XMDVECTOR vX = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[0]) + 0);
    XMDVECTOR vY = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[0]) + 1);
    XMDVECTOR vZ = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[0]) + 2);
    XMDVECTOR vW = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[0]) + 3);
    // Perform the operation on the first row
    vX = _mm256_mul_pd(vX, M2.r[0]);
    vY = _mm256_mul_pd(vY, M2.r[1]);
    // Perform a binary add to reduce cumulative errors
    vX           = XM256_FMADD_PD(vZ, M2.r[2], vX);
    vY           = XM256_FMADD_PD(vW, M2.r[3], vY);
    vX           = _mm256_add_pd(vX, vY);
    XMDVECTOR r0 = vX;
    // Repeat for the other 3 rows
    vX           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[1]) + 0);
    vY           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[1]) + 1);
    vZ           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[1]) + 2);
    vW           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[1]) + 3);
    vX           = _mm256_mul_pd(vX, M2.r[0]);
    vY           = _mm256_mul_pd(vY, M2.r[1]);
    vX           = XM256_FMADD_PD(vZ, M2.r[2], vX);
    vY           = XM256_FMADD_PD(vW, M2.r[3], vY);
    vX           = _mm256_add_pd(vX, vY);
    XMDVECTOR r1 = vX;
    vX           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[2]) + 0);
    vY           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[2]) + 1);
    vZ           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[2]) + 2);
    vW           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[2]) + 3);
    vX           = _mm256_mul_pd(vX, M2.r[0]);
    vY           = _mm256_mul_pd(vY, M2.r[1]);
    vX           = XM256_FMADD_PD(vZ, M2.r[2], vX);
    vY           = XM256_FMADD_PD(vW, M2.r[3], vY);
    vX           = _mm256_add_pd(vX, vY);
    XMDVECTOR r2 = vX;
    vX           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[3]) + 0);
    vY           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[3]) + 1);
    vZ           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[3]) + 2);
    vW           = _mm256_broadcast_sd(reinterpret_cast<const double*>(&M1.r[3]) + 3);
    vX           = _mm256_mul_pd(vX, M2.r[0]);
    vY           = _mm256_mul_pd(vY, M2.r[1]);
    vX           = XM256_FMADD_PD(vZ, M2.r[2], vX);
    vY           = XM256_FMADD_PD(vW, M2.r[3], vY);
    vX           = _mm256_add_pd(vX, vY);
    XMDVECTOR r3 = vX;

    // Transpose result
    const __m256d rows01Lo = _mm256_unpacklo_pd(r0, r1);
    const __m256d rows01Hi = _mm256_unpackhi_pd(r0, r1);
    const __m256d rows23Lo = _mm256_unpacklo_pd(r2, r3);
    const __m256d rows23Hi = _mm256_unpackhi_pd(r2, r3);
    return XMDMATRIX{ _mm256_permute2f128_pd(rows01Lo, rows23Lo, 0x20),
        _mm256_permute2f128_pd(rows01Hi, rows23Hi, 0x20),
        _mm256_permute2f128_pd(rows01Lo, rows23Lo, 0x31),
        _mm256_permute2f128_pd(rows01Hi, rows23Hi, 0x31) };
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixTranspose(FXMDMATRIX M) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    // Original matrix:
    //
    //     m00m01m02m03
    //     m10m11m12m13
    //     m20m21m22m23
    //     m30m31m32m33

    XMDMATRIX P;
    P.r[0] = XMDVectorMergeXY(M.r[0], M.r[2]);  // m00m20m01m21
    P.r[1] = XMDVectorMergeXY(M.r[1], M.r[3]);  // m10m30m11m31
    P.r[2] = XMDVectorMergeZW(M.r[0], M.r[2]);  // m02m22m03m23
    P.r[3] = XMDVectorMergeZW(M.r[1], M.r[3]);  // m12m32m13m33

    XMDMATRIX MT;
    MT.r[0] = XMDVectorMergeXY(P.r[0], P.r[1]); // m00m10m20m30
    MT.r[1] = XMDVectorMergeZW(P.r[0], P.r[1]); // m01m11m21m31
    MT.r[2] = XMDVectorMergeXY(P.r[2], P.r[3]); // m02m12m22m32
    MT.r[3] = XMDVectorMergeZW(P.r[2], P.r[3]); // m03m13m23m33
    return MT;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR a = XMDVectorMergeXY(M.r[0], M.r[2]);
    const XMDVECTOR b = XMDVectorMergeXY(M.r[1], M.r[3]);
    const XMDVECTOR c = XMDVectorMergeZW(M.r[0], M.r[2]);
    const XMDVECTOR d = XMDVectorMergeZW(M.r[1], M.r[3]);
    return XMDMATRIX{ XMDVectorMergeXY(a, b), XMDVectorMergeZW(a, b), XMDVectorMergeXY(c, d), XMDVectorMergeZW(c, d) };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    return XMDMATRIX{ XMDVECTOR{ { vzip1q_f64(M.r[0].val[0], M.r[1].val[0]), vzip1q_f64(M.r[2].val[0], M.r[3].val[0]) } },
        XMDVECTOR{ { vzip2q_f64(M.r[0].val[0], M.r[1].val[0]), vzip2q_f64(M.r[2].val[0], M.r[3].val[0]) } },
        XMDVECTOR{ { vzip1q_f64(M.r[0].val[1], M.r[1].val[1]), vzip1q_f64(M.r[2].val[1], M.r[3].val[1]) } },
        XMDVECTOR{ { vzip2q_f64(M.r[0].val[1], M.r[1].val[1]), vzip2q_f64(M.r[2].val[1], M.r[3].val[1]) } } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
    const __m256d rows01Lo = _mm256_unpacklo_pd(M.r[0], M.r[1]);
    const __m256d rows01Hi = _mm256_unpackhi_pd(M.r[0], M.r[1]);
    const __m256d rows23Lo = _mm256_unpacklo_pd(M.r[2], M.r[3]);
    const __m256d rows23Hi = _mm256_unpackhi_pd(M.r[2], M.r[3]);
    return XMDMATRIX{ _mm256_permute2f128_pd(rows01Lo, rows23Lo, 0x20),
        _mm256_permute2f128_pd(rows01Hi, rows23Hi, 0x20),
        _mm256_permute2f128_pd(rows01Lo, rows23Lo, 0x31),
        _mm256_permute2f128_pd(rows01Hi, rows23Hi, 0x31) };
#endif
}

//------------------------------------------------------------------------------
// Return the inverse and the determinant of a 4x4 matrix

_Use_decl_annotations_ inline XMDMATRIX XM_CALLCONV XMDMatrixInverse(XMDVECTOR* pDeterminant, FXMDMATRIX M) noexcept
{
    XMDMATRIX MT = XMDMatrixTranspose(M);

    XMDVECTOR V0[4], V1[4];
    V0[0] = XMDVectorSwizzle<XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(MT.r[2]);
    V1[0] = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_W>(MT.r[3]);
    V0[1] = XMDVectorSwizzle<XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(MT.r[0]);
    V1[1] = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_W>(MT.r[1]);
    V0[2] = XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_0Z, XM_PERMUTE_1X, XM_PERMUTE_1Z>(MT.r[2], MT.r[0]);
    V1[2] = XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_0W, XM_PERMUTE_1Y, XM_PERMUTE_1W>(MT.r[3], MT.r[1]);

    XMDVECTOR D0 = XMDVectorMultiply(V0[0], V1[0]);
    XMDVECTOR D1 = XMDVectorMultiply(V0[1], V1[1]);
    XMDVECTOR D2 = XMDVectorMultiply(V0[2], V1[2]);

    V0[0] = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_W>(MT.r[2]);
    V1[0] = XMDVectorSwizzle<XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(MT.r[3]);
    V0[1] = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_W>(MT.r[0]);
    V1[1] = XMDVectorSwizzle<XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(MT.r[1]);
    V0[2] = XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_0W, XM_PERMUTE_1Y, XM_PERMUTE_1W>(MT.r[2], MT.r[0]);
    V1[2] = XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_0Z, XM_PERMUTE_1X, XM_PERMUTE_1Z>(MT.r[3], MT.r[1]);

    D0 = XMDVectorNegativeMultiplySubtract(V0[0], V1[0], D0);
    D1 = XMDVectorNegativeMultiplySubtract(V0[1], V1[1], D1);
    D2 = XMDVectorNegativeMultiplySubtract(V0[2], V1[2], D2);

    V0[0] = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y>(MT.r[1]);
    V1[0] = XMDVectorPermute<XM_PERMUTE_1Y, XM_PERMUTE_0Y, XM_PERMUTE_0W, XM_PERMUTE_0X>(D0, D2);
    V0[1] = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_X>(MT.r[0]);
    V1[1] = XMDVectorPermute<XM_PERMUTE_0W, XM_PERMUTE_1Y, XM_PERMUTE_0Y, XM_PERMUTE_0Z>(D0, D2);
    V0[2] = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y>(MT.r[3]);
    V1[2] = XMDVectorPermute<XM_PERMUTE_1W, XM_PERMUTE_0Y, XM_PERMUTE_0W, XM_PERMUTE_0X>(D1, D2);
    V0[3] = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_X>(MT.r[2]);
    V1[3] = XMDVectorPermute<XM_PERMUTE_0W, XM_PERMUTE_1W, XM_PERMUTE_0Y, XM_PERMUTE_0Z>(D1, D2);

    XMDVECTOR C0 = XMDVectorMultiply(V0[0], V1[0]);
    XMDVECTOR C2 = XMDVectorMultiply(V0[1], V1[1]);
    XMDVECTOR C4 = XMDVectorMultiply(V0[2], V1[2]);
    XMDVECTOR C6 = XMDVectorMultiply(V0[3], V1[3]);

    V0[0] = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Y, XM_SWIZZLE_Z>(MT.r[1]);
    V1[0] = XMDVectorPermute<XM_PERMUTE_0W, XM_PERMUTE_0X, XM_PERMUTE_0Y, XM_PERMUTE_1X>(D0, D2);
    V0[1] = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Y>(MT.r[0]);
    V1[1] = XMDVectorPermute<XM_PERMUTE_0Z, XM_PERMUTE_0Y, XM_PERMUTE_1X, XM_PERMUTE_0X>(D0, D2);
    V0[2] = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Y, XM_SWIZZLE_Z>(MT.r[3]);
    V1[2] = XMDVectorPermute<XM_PERMUTE_0W, XM_PERMUTE_0X, XM_PERMUTE_0Y, XM_PERMUTE_1Z>(D1, D2);
    V0[3] = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_Y>(MT.r[2]);
    V1[3] = XMDVectorPermute<XM_PERMUTE_0Z, XM_PERMUTE_0Y, XM_PERMUTE_1Z, XM_PERMUTE_0X>(D1, D2);

    C0 = XMDVectorNegativeMultiplySubtract(V0[0], V1[0], C0);
    C2 = XMDVectorNegativeMultiplySubtract(V0[1], V1[1], C2);
    C4 = XMDVectorNegativeMultiplySubtract(V0[2], V1[2], C4);
    C6 = XMDVectorNegativeMultiplySubtract(V0[3], V1[3], C6);

    V0[0] = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_W, XM_SWIZZLE_X>(MT.r[1]);
    V1[0] = XMDVectorPermute<XM_PERMUTE_0Z, XM_PERMUTE_1Y, XM_PERMUTE_1X, XM_PERMUTE_0Z>(D0, D2);
    V0[1] = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_Z>(MT.r[0]);
    V1[1] = XMDVectorPermute<XM_PERMUTE_1Y, XM_PERMUTE_0X, XM_PERMUTE_0W, XM_PERMUTE_1X>(D0, D2);
    V0[2] = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_W, XM_SWIZZLE_X>(MT.r[3]);
    V1[2] = XMDVectorPermute<XM_PERMUTE_0Z, XM_PERMUTE_1W, XM_PERMUTE_1Z, XM_PERMUTE_0Z>(D1, D2);
    V0[3] = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_Z>(MT.r[2]);
    V1[3] = XMDVectorPermute<XM_PERMUTE_1W, XM_PERMUTE_0X, XM_PERMUTE_0W, XM_PERMUTE_1Z>(D1, D2);

    XMDVECTOR C1 = XMDVectorNegativeMultiplySubtract(V0[0], V1[0], C0);
    C0           = XMDVectorMultiplyAdd(V0[0], V1[0], C0);
    XMDVECTOR C3 = XMDVectorMultiplyAdd(V0[1], V1[1], C2);
    C2           = XMDVectorNegativeMultiplySubtract(V0[1], V1[1], C2);
    XMDVECTOR C5 = XMDVectorNegativeMultiplySubtract(V0[2], V1[2], C4);
    C4           = XMDVectorMultiplyAdd(V0[2], V1[2], C4);
    XMDVECTOR C7 = XMDVectorMultiplyAdd(V0[3], V1[3], C6);
    C6           = XMDVectorNegativeMultiplySubtract(V0[3], V1[3], C6);

    XMDMATRIX R;
    R.r[0] = XMDVectorSelect(C0, C1, g_XMDSelect0101.v);
    R.r[1] = XMDVectorSelect(C2, C3, g_XMDSelect0101.v);
    R.r[2] = XMDVectorSelect(C4, C5, g_XMDSelect0101.v);
    R.r[3] = XMDVectorSelect(C6, C7, g_XMDSelect0101.v);

    XMDVECTOR Determinant = XMDVector4Dot(R.r[0], MT.r[0]);

    if (pDeterminant != nullptr)
        *pDeterminant = Determinant;

    XMDVECTOR Reciprocal = MathInternal::divide_replicated(XMDVectorReplicate(1.0), Determinant);

    XMDMATRIX Result;
    Result.r[0] = XMDVectorMultiply(R.r[0], Reciprocal);
    Result.r[1] = XMDVectorMultiply(R.r[1], Reciprocal);
    Result.r[2] = XMDVectorMultiply(R.r[2], Reciprocal);
    Result.r[3] = XMDVectorMultiply(R.r[3], Reciprocal);
    return Result;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixVectorTensorProduct(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
{
    XMDMATRIX mResult;
    mResult.r[0] = XMDVectorMultiply(XMDVectorSwizzle<0, 0, 0, 0>(V1), V2);
    mResult.r[1] = XMDVectorMultiply(XMDVectorSwizzle<1, 1, 1, 1>(V1), V2);
    mResult.r[2] = XMDVectorMultiply(XMDVectorSwizzle<2, 2, 2, 2>(V1), V2);
    mResult.r[3] = XMDVectorMultiply(XMDVectorSwizzle<3, 3, 3, 3>(V1), V2);
    return mResult;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDMatrixDeterminant(FXMDMATRIX M) noexcept
{
    static const XMDVECTORF64 Sign = { { { 1.0, -1.0, 1.0, -1.0 } } };

    XMDVECTOR V0 = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_X>(M.r[2]);
    XMDVECTOR V1 = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(M.r[3]);
    XMDVECTOR V2 = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_X>(M.r[2]);
    XMDVECTOR V3 = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_Z>(M.r[3]);
    XMDVECTOR V4 = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(M.r[2]);
    XMDVECTOR V5 = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_Z>(M.r[3]);

    XMDVECTOR P0 = XMDVectorMultiply(V0, V1);
    XMDVECTOR P1 = XMDVectorMultiply(V2, V3);
    XMDVECTOR P2 = XMDVectorMultiply(V4, V5);

    V0 = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(M.r[2]);
    V1 = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_X>(M.r[3]);
    V2 = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_Z>(M.r[2]);
    V3 = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_X>(M.r[3]);
    V4 = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_Z>(M.r[2]);
    V5 = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(M.r[3]);

    P0 = XMDVectorNegativeMultiplySubtract(V0, V1, P0);
    P1 = XMDVectorNegativeMultiplySubtract(V2, V3, P1);
    P2 = XMDVectorNegativeMultiplySubtract(V4, V5, P2);

    V0 = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_W, XM_SWIZZLE_Z>(M.r[1]);
    V1 = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_Y>(M.r[1]);
    V2 = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_X>(M.r[1]);

    XMDVECTOR S = XMDVectorMultiply(M.r[0], Sign.v);
    XMDVECTOR R = XMDVectorMultiply(V0, P0);
    R           = XMDVectorNegativeMultiplySubtract(V1, P1, R);
    R           = XMDVectorMultiplyAdd(V2, P2, R);

    return XMDVector4Dot(S, R);
}

//------------------------------------------------------------------------------

#define XM3RANKDECOMPOSE(a, b, c, x, y, z) \
    if ((x) < (y))                         \
    {                                      \
        if ((y) < (z))                     \
        {                                  \
            (a) = 2;                       \
            (b) = 1;                       \
            (c) = 0;                       \
        }                                  \
        else                               \
        {                                  \
            (a) = 1;                       \
                                           \
            if ((x) < (z))                 \
            {                              \
                (b) = 2;                   \
                (c) = 0;                   \
            }                              \
            else                           \
            {                              \
                (b) = 0;                   \
                (c) = 2;                   \
            }                              \
        }                                  \
    }                                      \
    else                                   \
    {                                      \
        if ((x) < (z))                     \
        {                                  \
            (a) = 2;                       \
            (b) = 0;                       \
            (c) = 1;                       \
        }                                  \
        else                               \
        {                                  \
            (a) = 0;                       \
                                           \
            if ((y) < (z))                 \
            {                              \
                (b) = 2;                   \
                (c) = 1;                   \
            }                              \
            else                           \
            {                              \
                (b) = 1;                   \
                (c) = 2;                   \
            }                              \
        }                                  \
    }

// Keep float's dimensionless shear tolerance; it is independent of precision.
#define XM3_DECOMP_EPSILON 1.0e-4

_Use_decl_annotations_ inline bool
    XM_CALLCONV XMDMatrixDecompose(XMDVECTOR* outScale, XMDVECTOR* outRotQuat, XMDVECTOR* outTrans, FXMDMATRIX M) noexcept
{
    static const XMDVECTOR* pvCanonicalBasis[3] = { &g_XMDIdentityR0.v, &g_XMDIdentityR1.v, &g_XMDIdentityR2.v };

    assert(outScale != nullptr);
    assert(outRotQuat != nullptr);
    assert(outTrans != nullptr);

    // Get the translation
    outTrans[0] = M.r[3];

    if (XMDMatrixIsNaN(M) || XMDMatrixIsInfinite(M))
        return false;

    XMDVECTOR* ppvBasis[3];
    XMDMATRIX  matTemp;
    ppvBasis[0] = &matTemp.r[0];
    ppvBasis[1] = &matTemp.r[1];
    ppvBasis[2] = &matTemp.r[2];

    matTemp.r[0] = M.r[0];
    matTemp.r[1] = M.r[1];
    matTemp.r[2] = M.r[2];
    matTemp.r[3] = g_XMDIdentityR3.v;

    auto pdScales = reinterpret_cast<double*>(outScale);

    size_t a, b, c;
    for (size_t i = 0; i < 3; ++i)
    {
        const double lengthSq = XMDVectorGetX(XMDVector3LengthSq(ppvBasis[i][0]));
        if (lengthSq >= DBL_MIN && lengthSq <= DBL_MAX)
        {
            pdScales[i] = sqrt(lengthSq);
        }
        else
        {
            // Rescale only when squaring risks underflow or overflow. Keep the
            // bounded basis for normalization below, but report the original scale.
            XMDVECTOR absolute     = XMDVectorAbs(ppvBasis[i][0]);
            XMDVECTOR largest      = XMDVectorMax(XMDVectorSplatX(absolute), XMDVectorSplatY(absolute));
            largest                = XMDVectorMax(largest, XMDVectorSplatZ(absolute));
            const double magnitude = XMDVectorGetX(largest);
            pdScales[i]            = 0.0;
            if (magnitude > 0.0)
            {
                ppvBasis[i][0] = XMDVectorDivide(ppvBasis[i][0], largest);
                pdScales[i]    = magnitude * XMDVectorGetX(XMDVector3Length(ppvBasis[i][0]));
                if (pdScales[i] > DBL_MAX)
                    return false;
            }
        }
    }
    pdScales[3] = 0.0;

    // Only a zero scale loses its basis direction. The determinant tolerance
    // below is dimensionless and must not be used as an absolute scale cutoff.
    XM3RANKDECOMPOSE(a, b, c, pdScales[0], pdScales[1], pdScales[2])

    if (pdScales[a] == 0.0)
    {
        ppvBasis[a][0] = pvCanonicalBasis[a][0];
    }
    ppvBasis[a][0] = XMDVector3Normalize(ppvBasis[a][0]);

    if (pdScales[b] == 0.0)
    {
        size_t aa, bb, cc;
        double dAbsX, dAbsY, dAbsZ;

        dAbsX = fabs(XMDVectorGetX(ppvBasis[a][0]));
        dAbsY = fabs(XMDVectorGetY(ppvBasis[a][0]));
        dAbsZ = fabs(XMDVectorGetZ(ppvBasis[a][0]));

        XM3RANKDECOMPOSE(aa, bb, cc, dAbsX, dAbsY, dAbsZ)

        ppvBasis[b][0] = XMDVector3Cross(ppvBasis[a][0], pvCanonicalBasis[cc][0]);
    }

    ppvBasis[b][0] = XMDVector3Normalize(ppvBasis[b][0]);

    if (pdScales[c] == 0.0)
    {
        ppvBasis[c][0] = XMDVector3Cross(ppvBasis[a][0], ppvBasis[b][0]);
    }

    ppvBasis[c][0] = XMDVector3Normalize(ppvBasis[c][0]);

    double dDet = XMDVectorGetX(XMDMatrixDeterminant(matTemp));

    // use Kramer's rule to check for handedness of coordinate system
    if (dDet < 0.0)
    {
        // switch coordinate system by negating the scale and inverting the basis vector on the x-axis
        pdScales[a]    = -pdScales[a];
        ppvBasis[a][0] = XMDVectorNegate(ppvBasis[a][0]);

        dDet = -dDet;
    }

    dDet -= 1.0;
    dDet *= dDet;

    if (!(dDet <= XM3_DECOMP_EPSILON))
    {
        // Non-SRT matrix encountered
        return false;
    }

    // generate the quaternion from the matrix
    outRotQuat[0] = XMDQuaternionRotationMatrix(matTemp);
    return true;
}

#undef XM3_DECOMP_EPSILON
#undef XM3RANKDECOMPOSE

//------------------------------------------------------------------------------
// Transformation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixIdentity() noexcept
{
    XMDMATRIX M;
    M.r[0] = g_XMDIdentityR0.v;
    M.r[1] = g_XMDIdentityR1.v;
    M.r[2] = g_XMDIdentityR2.v;
    M.r[3] = g_XMDIdentityR3.v;
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixSet(double m00,
    double                                       m01,
    double                                       m02,
    double                                       m03,
    double                                       m10,
    double                                       m11,
    double                                       m12,
    double                                       m13,
    double                                       m20,
    double                                       m21,
    double                                       m22,
    double                                       m23,
    double                                       m30,
    double                                       m31,
    double                                       m32,
    double                                       m33) noexcept
{
    XMDMATRIX M;
    M.r[0] = XMDVectorSet(m00, m01, m02, m03);
    M.r[1] = XMDVectorSet(m10, m11, m12, m13);
    M.r[2] = XMDVectorSet(m20, m21, m22, m23);
    M.r[3] = XMDVectorSet(m30, m31, m32, m33);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixTranslation(double OffsetX, double OffsetY, double OffsetZ) noexcept
{
    XMDMATRIX M;
    M.r[0] = XMDVectorSet(1.0, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, 1.0, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, 1.0, 0.0);
    M.r[3] = XMDVectorSet(OffsetX, OffsetY, OffsetZ, 1.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixTranslationFromVector(FXMDVECTOR Offset) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDMATRIX M;
    M.m[0][0] = 1.0;
    M.m[0][1] = 0.0;
    M.m[0][2] = 0.0;
    M.m[0][3] = 0.0;

    M.m[1][0] = 0.0;
    M.m[1][1] = 1.0;
    M.m[1][2] = 0.0;
    M.m[1][3] = 0.0;

    M.m[2][0] = 0.0;
    M.m[2][1] = 0.0;
    M.m[2][2] = 1.0;
    M.m[2][3] = 0.0;

    M.m[3][0] = Offset.vector4_f64[0];
    M.m[3][1] = Offset.vector4_f64[1];
    M.m[3][2] = Offset.vector4_f64[2];
    M.m[3][3] = 1.0;
    return M;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDMatrixTranslation(XMDVectorGetX(Offset), XMDVectorGetY(Offset), XMDVectorGetZ(Offset));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_) || defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = g_XMDIdentityR0.v;
    M.r[1] = g_XMDIdentityR1.v;
    M.r[2] = g_XMDIdentityR2.v;
    M.r[3] = XMDVectorSelect(g_XMDIdentityR3.v, Offset, g_XMDSelect1110.v);
    return M;
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixScaling(double ScaleX, double ScaleY, double ScaleZ) noexcept
{
    XMDMATRIX M;
    M.r[0] = XMDVectorSet(ScaleX, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, ScaleY, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, ScaleZ, 0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixScalingFromVector(FXMDVECTOR Scale) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)

    XMDMATRIX M;
    M.m[0][0] = Scale.vector4_f64[0];
    M.m[0][1] = 0.0;
    M.m[0][2] = 0.0;
    M.m[0][3] = 0.0;

    M.m[1][0] = 0.0;
    M.m[1][1] = Scale.vector4_f64[1];
    M.m[1][2] = 0.0;
    M.m[1][3] = 0.0;

    M.m[2][0] = 0.0;
    M.m[2][1] = 0.0;
    M.m[2][2] = Scale.vector4_f64[2];
    M.m[2][3] = 0.0;

    M.m[3][0] = 0.0;
    M.m[3][1] = 0.0;
    M.m[3][2] = 0.0;
    M.m[3][3] = 1.0;
    return M;

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    return XMDMatrixScaling(XMDVectorGetX(Scale), XMDVectorGetY(Scale), XMDVectorGetZ(Scale));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_) || defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDMATRIX M;
    M.r[0] = XMDVectorAndInt(Scale, g_XMDMaskX.v);
    M.r[1] = XMDVectorAndInt(Scale, g_XMDMaskY.v);
    M.r[2] = XMDVectorAndInt(Scale, g_XMDMaskZ.v);
    M.r[3] = g_XMDIdentityR3.v;
    return M;
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixRotationX(double Angle) noexcept
{
    double fSinAngle;
    double fCosAngle;
    XMDScalarSinCos(&fSinAngle, &fCosAngle, Angle);
    XMDMATRIX M;
    M.r[0] = XMDVectorSet(1.0, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, fCosAngle, fSinAngle, 0.0);
    M.r[2] = XMDVectorSet(0.0, -fSinAngle, fCosAngle, 0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixRotationY(double Angle) noexcept
{
    double fSinAngle;
    double fCosAngle;
    XMDScalarSinCos(&fSinAngle, &fCosAngle, Angle);
    XMDMATRIX M;
    M.r[0] = XMDVectorSet(fCosAngle, 0.0, -fSinAngle, 0.0);
    M.r[1] = XMDVectorSet(0.0, 1.0, 0.0, 0.0);
    M.r[2] = XMDVectorSet(fSinAngle, 0.0, fCosAngle, 0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixRotationZ(double Angle) noexcept
{
    double fSinAngle;
    double fCosAngle;
    XMDScalarSinCos(&fSinAngle, &fCosAngle, Angle);
    XMDMATRIX M;
    M.r[0] = XMDVectorSet(fCosAngle, fSinAngle, 0.0, 0.0);
    M.r[1] = XMDVectorSet(-fSinAngle, fCosAngle, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, 1.0, 0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixRotationRollPitchYaw(double Pitch, double Yaw, double Roll) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    double sp;
    double cp;
    XMDScalarSinCos(&sp, &cp, Pitch);
    double sy;
    double cy;
    XMDScalarSinCos(&sy, &cy, Yaw);
    double sr;
    double cr;
    XMDScalarSinCos(&sr, &cr, Roll);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet((cr * cy) + (sr * sp * sy), sr * cp, (sr * sp * cy) - (cr * sy), 0.0);
    M.r[1] = XMDVectorSet((cr * sp * sy) - (sr * cy), cr * cp, (sr * sy) + (cr * sp * cy), 0.0);
    M.r[2] = XMDVectorSet(cp * sy, -sp, cp * cy, 0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return M;
#else
    XMDVECTOR Angles = XMDVectorSet(Pitch, Yaw, Roll, 0.0);
    return XMDMatrixRotationRollPitchYawFromVector(Angles);
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixRotationRollPitchYawFromVector(FXMDVECTOR Angles // <Pitch, Yaw, Roll, undefined>
    ) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return XMDMatrixRotationRollPitchYaw(XMDVectorGetX(Angles), XMDVectorGetY(Angles), XMDVectorGetZ(Angles));
#else
    static const XMDVECTORF64 Sign = { { { 1.0, -1.0, -1.0, 1.0 } } };

    XMDVECTOR SinAngles, CosAngles;
    XMDVectorSinCos(&SinAngles, &CosAngles, Angles);

    XMDVECTOR P0 = XMDVectorPermute<XM_PERMUTE_1X, XM_PERMUTE_0Z, XM_PERMUTE_1Z, XM_PERMUTE_1X>(SinAngles, CosAngles);
    XMDVECTOR Y0 = XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_1X, XM_PERMUTE_1X, XM_PERMUTE_1Y>(SinAngles, CosAngles);
    XMDVECTOR P1 = XMDVectorPermute<XM_PERMUTE_1Z, XM_PERMUTE_0Z, XM_PERMUTE_1Z, XM_PERMUTE_0Z>(SinAngles, CosAngles);
    XMDVECTOR Y1 = XMDVectorPermute<XM_PERMUTE_1Y, XM_PERMUTE_1Y, XM_PERMUTE_0Y, XM_PERMUTE_0Y>(SinAngles, CosAngles);
    XMDVECTOR P2 = XMDVectorPermute<XM_PERMUTE_0Z, XM_PERMUTE_1Z, XM_PERMUTE_0Z, XM_PERMUTE_1Z>(SinAngles, CosAngles);
    XMDVECTOR P3 = XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_0Y, XM_PERMUTE_1Y, XM_PERMUTE_1Y>(SinAngles, CosAngles);
    XMDVECTOR Y2 = XMDVectorSplatX(SinAngles);
    XMDVECTOR NS = XMDVectorNegate(SinAngles);

    XMDVECTOR Q0 = XMDVectorMultiply(P0, Y0);
    XMDVECTOR Q1 = XMDVectorMultiply(P1, Sign.v);
    Q1           = XMDVectorMultiply(Q1, Y1);
    XMDVECTOR Q2 = XMDVectorMultiply(P2, Y2);
    Q2           = XMDVectorMultiplyAdd(Q2, P3, Q1);

    XMDVECTOR V0 = XMDVectorPermute<XM_PERMUTE_1X, XM_PERMUTE_0Y, XM_PERMUTE_1Z, XM_PERMUTE_0W>(Q0, Q2);
    XMDVECTOR V1 = XMDVectorPermute<XM_PERMUTE_1Y, XM_PERMUTE_0Z, XM_PERMUTE_1W, XM_PERMUTE_0W>(Q0, Q2);
    XMDVECTOR V2 = XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_1X, XM_PERMUTE_0W, XM_PERMUTE_0W>(Q0, NS);

    XMDMATRIX M;
    M.r[0] = XMDVectorSelect(g_XMDZero, V0, g_XMDSelect1110.v);
    M.r[1] = XMDVectorSelect(g_XMDZero, V1, g_XMDSelect1110.v);
    M.r[2] = XMDVectorSelect(g_XMDZero, V2, g_XMDSelect1110.v);
    M.r[3] = g_XMDIdentityR3;
    return M;
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixRotationNormal(FXMDVECTOR NormalAxis, double Angle) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const double x = XMDVectorGetX(NormalAxis);
    const double y = XMDVectorGetY(NormalAxis);
    const double z = XMDVectorGetZ(NormalAxis);
    double       fSinAngle;
    double       fCosAngle;
    XMDScalarSinCos(&fSinAngle, &fCosAngle, Angle);
    const double oneMinusCosine = 1.0 - fCosAngle;
    XMDMATRIX    M;
    M.r[0] = XMDVectorSet((oneMinusCosine * x * x) + fCosAngle,
        (oneMinusCosine * x * y) + (fSinAngle * z),
        (oneMinusCosine * x * z) - (fSinAngle * y),
        0.0);
    M.r[1] = XMDVectorSet((oneMinusCosine * x * y) - (fSinAngle * z),
        (oneMinusCosine * y * y) + fCosAngle,
        (oneMinusCosine * y * z) + (fSinAngle * x),
        0.0);
    M.r[2] = XMDVectorSet((oneMinusCosine * x * z) + (fSinAngle * y),
        (oneMinusCosine * y * z) - (fSinAngle * x),
        (oneMinusCosine * z * z) + fCosAngle,
        0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return M;
#else
    double fSinAngle;
    double fCosAngle;
    XMDScalarSinCos(&fSinAngle, &fCosAngle, Angle);

    XMDVECTOR A = XMDVectorSet(fSinAngle, fCosAngle, 1.0 - fCosAngle, 0.0);

    XMDVECTOR C2 = XMDVectorSplatZ(A);
    XMDVECTOR C1 = XMDVectorSplatY(A);
    XMDVECTOR C0 = XMDVectorSplatX(A);

    XMDVECTOR N0 = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_W>(NormalAxis);
    XMDVECTOR N1 = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_W>(NormalAxis);

    XMDVECTOR V0 = XMDVectorMultiply(C2, N0);
    V0           = XMDVectorMultiply(V0, N1);

    XMDVECTOR R0 = XMDVectorMultiply(C2, NormalAxis);
    R0           = XMDVectorMultiplyAdd(R0, NormalAxis, C1);

    XMDVECTOR R1 = XMDVectorMultiplyAdd(C0, NormalAxis, V0);
    XMDVECTOR R2 = XMDVectorNegativeMultiplySubtract(C0, NormalAxis, V0);

    V0           = XMDVectorSelect(A, R0, g_XMDSelect1110.v);
    XMDVECTOR V1 = XMDVectorPermute<XM_PERMUTE_0Z, XM_PERMUTE_1Y, XM_PERMUTE_1Z, XM_PERMUTE_0X>(R1, R2);
    XMDVECTOR V2 = XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_1X, XM_PERMUTE_0Y, XM_PERMUTE_1X>(R1, R2);

    XMDMATRIX M;
    M.r[0] = XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_1X, XM_PERMUTE_1Y, XM_PERMUTE_0W>(V0, V1);
    M.r[1] = XMDVectorPermute<XM_PERMUTE_1Z, XM_PERMUTE_0Y, XM_PERMUTE_1W, XM_PERMUTE_0W>(V0, V1);
    M.r[2] = XMDVectorPermute<XM_PERMUTE_1X, XM_PERMUTE_1Y, XM_PERMUTE_0Z, XM_PERMUTE_0W>(V0, V2);
    M.r[3] = g_XMDIdentityR3.v;
    return M;
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixRotationAxis(FXMDVECTOR Axis, double Angle) noexcept
{
    assert(!XMDVector3Equal(Axis, XMDVectorZero()));
    assert(!XMDVector3IsInfinite(Axis));

    XMDVECTOR Normal = XMDVector3Normalize(Axis);
    return XMDMatrixRotationNormal(Normal, Angle);
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixRotationQuaternion(FXMDVECTOR Quaternion) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const double x   = XMDVectorGetX(Quaternion);
    const double y   = XMDVectorGetY(Quaternion);
    const double z   = XMDVectorGetZ(Quaternion);
    const double w   = XMDVectorGetW(Quaternion);
    const double xx  = x + x;
    const double yy  = y + y;
    const double zz  = z + z;
    const double wx  = w * xx;
    const double wy  = w * yy;
    const double wz  = w * zz;
    const double xx2 = x * xx;
    const double xy2 = x * yy;
    const double xz2 = x * zz;
    const double yy2 = y * yy;
    const double yz2 = y * zz;
    const double zz2 = z * zz;
    XMDMATRIX    M;
    M.r[0] = XMDVectorSet(1.0 - yy2 - zz2, xy2 + wz, xz2 - wy, 0.0);
    M.r[1] = XMDVectorSet(xy2 - wz, 1.0 - xx2 - zz2, yz2 + wx, 0.0);
    M.r[2] = XMDVectorSet(xz2 + wy, yz2 - wx, 1.0 - xx2 - yy2, 0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, 0.0, 1.0);
    return M;
#else
    static const XMDVECTORF64 Constant1110 = { { { 1.0, 1.0, 1.0, 0.0 } } };

    XMDVECTOR Q0 = XMDVectorAdd(Quaternion, Quaternion);
    XMDVECTOR Q1 = XMDVectorMultiply(Quaternion, Q0);

    XMDVECTOR V0 = XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_0X, XM_PERMUTE_0X, XM_PERMUTE_1W>(Q1, Constant1110.v);
    XMDVECTOR V1 = XMDVectorPermute<XM_PERMUTE_0Z, XM_PERMUTE_0Z, XM_PERMUTE_0Y, XM_PERMUTE_1W>(Q1, Constant1110.v);
    XMDVECTOR R0 = XMDVectorSubtract(Constant1110, V0);
    R0           = XMDVectorSubtract(R0, V1);

    V0 = XMDVectorSwizzle<XM_SWIZZLE_X, XM_SWIZZLE_X, XM_SWIZZLE_Y, XM_SWIZZLE_W>(Quaternion);
    V1 = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_Z, XM_SWIZZLE_W>(Q0);
    V0 = XMDVectorMultiply(V0, V1);

    V1           = XMDVectorSplatW(Quaternion);
    XMDVECTOR V2 = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_Z, XM_SWIZZLE_X, XM_SWIZZLE_W>(Q0);
    V1           = XMDVectorMultiply(V1, V2);

    XMDVECTOR R1 = XMDVectorAdd(V0, V1);
    XMDVECTOR R2 = XMDVectorSubtract(V0, V1);

    V0 = XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_1X, XM_PERMUTE_1Y, XM_PERMUTE_0Z>(R1, R2);
    V1 = XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_1Z, XM_PERMUTE_0X, XM_PERMUTE_1Z>(R1, R2);

    XMDMATRIX M;
    M.r[0] = XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_1X, XM_PERMUTE_1Y, XM_PERMUTE_0W>(R0, V0);
    M.r[1] = XMDVectorPermute<XM_PERMUTE_1Z, XM_PERMUTE_0Y, XM_PERMUTE_1W, XM_PERMUTE_0W>(R0, V0);
    M.r[2] = XMDVectorPermute<XM_PERMUTE_1X, XM_PERMUTE_1Y, XM_PERMUTE_0Z, XM_PERMUTE_0W>(R0, V1);
    M.r[3] = g_XMDIdentityR3.v;
    return M;
#endif
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixTransformation2D(FXMDVECTOR ScalingOrigin,
    double                                                        ScalingOrientation,
    FXMDVECTOR                                                    Scaling,
    FXMDVECTOR                                                    RotationOrigin,
    double                                                        Rotation,
    GXMDVECTOR                                                    Translation) noexcept
{
    // M = Inverse(MScalingOrigin) * Transpose(MScalingOrientation) * MScaling * MScalingOrientation *
    //         MScalingOrigin * Inverse(MRotationOrigin) * MRotation * MRotationOrigin * MTranslation;

    XMDVECTOR VScalingOrigin   = XMDVectorSelect(g_XMDSelect1100.v, ScalingOrigin, g_XMDSelect1100.v);
    XMDVECTOR NegScalingOrigin = XMDVectorNegate(VScalingOrigin);

    XMDMATRIX MScalingOriginI      = XMDMatrixTranslationFromVector(NegScalingOrigin);
    XMDMATRIX MScalingOrientation  = XMDMatrixRotationZ(ScalingOrientation);
    XMDMATRIX MScalingOrientationT = XMDMatrixTranspose(MScalingOrientation);
    XMDVECTOR VScaling             = XMDVectorSelect(g_XMDOne.v, Scaling, g_XMDSelect1100.v);
    XMDMATRIX MScaling             = XMDMatrixScalingFromVector(VScaling);
    XMDVECTOR VRotationOrigin      = XMDVectorSelect(g_XMDSelect1100.v, RotationOrigin, g_XMDSelect1100.v);
    XMDMATRIX MRotation            = XMDMatrixRotationZ(Rotation);
    XMDVECTOR VTranslation         = XMDVectorSelect(g_XMDSelect1100.v, Translation, g_XMDSelect1100.v);

    XMDMATRIX M = XMDMatrixMultiply(MScalingOriginI, MScalingOrientationT);
    M           = XMDMatrixMultiply(M, MScaling);
    M           = XMDMatrixMultiply(M, MScalingOrientation);
    M.r[3]      = XMDVectorAdd(M.r[3], VScalingOrigin);
    M.r[3]      = XMDVectorSubtract(M.r[3], VRotationOrigin);
    M           = XMDMatrixMultiply(M, MRotation);
    M.r[3]      = XMDVectorAdd(M.r[3], VRotationOrigin);
    M.r[3]      = XMDVectorAdd(M.r[3], VTranslation);

    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixTransformation(FXMDVECTOR ScalingOrigin,
    FXMDVECTOR                                                  ScalingOrientationQuaternion,
    FXMDVECTOR                                                  Scaling,
    GXMDVECTOR                                                  RotationOrigin,
    HXMDVECTOR                                                  RotationQuaternion,
    HXMDVECTOR                                                  Translation) noexcept
{
    // M = Inverse(MScalingOrigin) * Transpose(MScalingOrientation) * MScaling * MScalingOrientation *
    //         MScalingOrigin * Inverse(MRotationOrigin) * MRotation * MRotationOrigin * MTranslation;

    XMDVECTOR VScalingOrigin   = XMDVectorSelect(g_XMDSelect1110.v, ScalingOrigin, g_XMDSelect1110.v);
    XMDVECTOR NegScalingOrigin = XMDVectorNegate(ScalingOrigin);

    XMDMATRIX MScalingOriginI      = XMDMatrixTranslationFromVector(NegScalingOrigin);
    XMDMATRIX MScalingOrientation  = XMDMatrixRotationQuaternion(ScalingOrientationQuaternion);
    XMDMATRIX MScalingOrientationT = XMDMatrixTranspose(MScalingOrientation);
    XMDMATRIX MScaling             = XMDMatrixScalingFromVector(Scaling);
    XMDVECTOR VRotationOrigin      = XMDVectorSelect(g_XMDSelect1110.v, RotationOrigin, g_XMDSelect1110.v);
    XMDMATRIX MRotation            = XMDMatrixRotationQuaternion(RotationQuaternion);
    XMDVECTOR VTranslation         = XMDVectorSelect(g_XMDSelect1110.v, Translation, g_XMDSelect1110.v);

    XMDMATRIX M;
    M      = XMDMatrixMultiply(MScalingOriginI, MScalingOrientationT);
    M      = XMDMatrixMultiply(M, MScaling);
    M      = XMDMatrixMultiply(M, MScalingOrientation);
    M.r[3] = XMDVectorAdd(M.r[3], VScalingOrigin);
    M.r[3] = XMDVectorSubtract(M.r[3], VRotationOrigin);
    M      = XMDMatrixMultiply(M, MRotation);
    M.r[3] = XMDVectorAdd(M.r[3], VRotationOrigin);
    M.r[3] = XMDVectorAdd(M.r[3], VTranslation);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixAffineTransformation2D(FXMDVECTOR Scaling,
    FXMDVECTOR                                                          RotationOrigin,
    double                                                              Rotation,
    FXMDVECTOR                                                          Translation) noexcept
{
    // M = MScaling * Inverse(MRotationOrigin) * MRotation * MRotationOrigin * MTranslation;

    XMDVECTOR VScaling        = XMDVectorSelect(g_XMDOne.v, Scaling, g_XMDSelect1100.v);
    XMDMATRIX MScaling        = XMDMatrixScalingFromVector(VScaling);
    XMDVECTOR VRotationOrigin = XMDVectorSelect(g_XMDSelect1100.v, RotationOrigin, g_XMDSelect1100.v);
    XMDMATRIX MRotation       = XMDMatrixRotationZ(Rotation);
    XMDVECTOR VTranslation    = XMDVectorSelect(g_XMDSelect1100.v, Translation, g_XMDSelect1100.v);

    XMDMATRIX M;
    M      = MScaling;
    M.r[3] = XMDVectorSubtract(M.r[3], VRotationOrigin);
    M      = XMDMatrixMultiply(M, MRotation);
    M.r[3] = XMDVectorAdd(M.r[3], VRotationOrigin);
    M.r[3] = XMDVectorAdd(M.r[3], VTranslation);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixAffineTransformation(FXMDVECTOR Scaling,
    FXMDVECTOR                                                        RotationOrigin,
    FXMDVECTOR                                                        RotationQuaternion,
    GXMDVECTOR                                                        Translation) noexcept
{
    // M = MScaling * Inverse(MRotationOrigin) * MRotation * MRotationOrigin * MTranslation;

    XMDMATRIX MScaling        = XMDMatrixScalingFromVector(Scaling);
    XMDVECTOR VRotationOrigin = XMDVectorSelect(g_XMDSelect1110.v, RotationOrigin, g_XMDSelect1110.v);
    XMDMATRIX MRotation       = XMDMatrixRotationQuaternion(RotationQuaternion);
    XMDVECTOR VTranslation    = XMDVectorSelect(g_XMDSelect1110.v, Translation, g_XMDSelect1110.v);

    XMDMATRIX M;
    M      = MScaling;
    M.r[3] = XMDVectorSubtract(M.r[3], VRotationOrigin);
    M      = XMDMatrixMultiply(M, MRotation);
    M.r[3] = XMDVectorAdd(M.r[3], VRotationOrigin);
    M.r[3] = XMDVectorAdd(M.r[3], VTranslation);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixReflect(FXMDVECTOR ReflectionPlane) noexcept
{
    assert(!XMDVector3Equal(ReflectionPlane, XMDVectorZero()));
    assert(!XMDPlaneIsInfinite(ReflectionPlane));

    static const XMDVECTORF64 NegativeTwo = { { { -2.0, -2.0, -2.0, 0.0 } } };

    XMDVECTOR P = XMDPlaneNormalize(ReflectionPlane);
    XMDVECTOR S = XMDVectorMultiply(P, NegativeTwo);

    XMDVECTOR A = XMDVectorSplatX(P);
    XMDVECTOR B = XMDVectorSplatY(P);
    XMDVECTOR C = XMDVectorSplatZ(P);
    XMDVECTOR D = XMDVectorSplatW(P);

    XMDMATRIX M;
    M.r[0] = XMDVectorMultiplyAdd(A, S, g_XMDIdentityR0.v);
    M.r[1] = XMDVectorMultiplyAdd(B, S, g_XMDIdentityR1.v);
    M.r[2] = XMDVectorMultiplyAdd(C, S, g_XMDIdentityR2.v);
    M.r[3] = XMDVectorMultiplyAdd(D, S, g_XMDIdentityR3.v);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixShadow(FXMDVECTOR ShadowPlane, FXMDVECTOR LightPosition) noexcept
{
    static const XMDVECTORU64 Select0001 = { { { XMD_SELECT_0, XMD_SELECT_0, XMD_SELECT_0, XMD_SELECT_1 } } };

    assert(!XMDVector3Equal(ShadowPlane, XMDVectorZero()));
    assert(!XMDPlaneIsInfinite(ShadowPlane));

    XMDVECTOR P   = XMDPlaneNormalize(ShadowPlane);
    XMDVECTOR Dot = XMDPlaneDot(P, LightPosition);
    P             = XMDVectorNegate(P);
    XMDVECTOR D   = XMDVectorSplatW(P);
    XMDVECTOR C   = XMDVectorSplatZ(P);
    XMDVECTOR B   = XMDVectorSplatY(P);
    XMDVECTOR A   = XMDVectorSplatX(P);
    Dot           = XMDVectorSelect(Select0001.v, Dot, Select0001.v);

    XMDMATRIX M;
    M.r[3] = XMDVectorMultiplyAdd(D, LightPosition, Dot);
    Dot    = XMDVectorRotateLeft(Dot, 1);
    M.r[2] = XMDVectorMultiplyAdd(C, LightPosition, Dot);
    Dot    = XMDVectorRotateLeft(Dot, 1);
    M.r[1] = XMDVectorMultiplyAdd(B, LightPosition, Dot);
    Dot    = XMDVectorRotateLeft(Dot, 1);
    M.r[0] = XMDVectorMultiplyAdd(A, LightPosition, Dot);
    return M;
}

//------------------------------------------------------------------------------
// View and projection initialization operations
//------------------------------------------------------------------------------

namespace MathInternal
{
    constexpr double ProjectionEpsilon = 1.0e-12;
} // namespace MathInternal

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixLookAtLH(FXMDVECTOR EyePosition, FXMDVECTOR FocusPosition, FXMDVECTOR UpDirection) noexcept
{
    XMDVECTOR EyeDirection = XMDVectorSubtract(FocusPosition, EyePosition);
    return XMDMatrixLookToLH(EyePosition, EyeDirection, UpDirection);
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixLookAtRH(FXMDVECTOR EyePosition, FXMDVECTOR FocusPosition, FXMDVECTOR UpDirection) noexcept
{
    XMDVECTOR NegEyeDirection = XMDVectorSubtract(EyePosition, FocusPosition);
    return XMDMatrixLookToLH(EyePosition, NegEyeDirection, UpDirection);
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixLookToLH(FXMDVECTOR EyePosition, FXMDVECTOR EyeDirection, FXMDVECTOR UpDirection) noexcept
{
    assert(!XMDVector3Equal(EyeDirection, XMDVectorZero()));
    assert(!XMDVector3IsInfinite(EyeDirection));
    assert(!XMDVector3Equal(UpDirection, XMDVectorZero()));
    assert(!XMDVector3IsInfinite(UpDirection));

    XMDVECTOR R2 = XMDVector3Normalize(EyeDirection);

    XMDVECTOR R0 = XMDVector3Cross(UpDirection, R2);
    R0           = XMDVector3Normalize(R0);

    XMDVECTOR R1 = XMDVector3Cross(R2, R0);

    XMDVECTOR NegEyePosition = XMDVectorNegate(EyePosition);

    XMDVECTOR D0 = XMDVector3Dot(R0, NegEyePosition);
    XMDVECTOR D1 = XMDVector3Dot(R1, NegEyePosition);
    XMDVECTOR D2 = XMDVector3Dot(R2, NegEyePosition);

    XMDMATRIX M;
    M.r[0] = XMDVectorSelect(D0, R0, g_XMDSelect1110.v);
    M.r[1] = XMDVectorSelect(D1, R1, g_XMDSelect1110.v);
    M.r[2] = XMDVectorSelect(D2, R2, g_XMDSelect1110.v);
    M.r[3] = g_XMDIdentityR3.v;

    M = XMDMatrixTranspose(M);

    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixLookToRH(FXMDVECTOR EyePosition, FXMDVECTOR EyeDirection, FXMDVECTOR UpDirection) noexcept
{
    XMDVECTOR NegEyeDirection = XMDVectorNegate(EyeDirection);
    return XMDMatrixLookToLH(EyePosition, NegEyeDirection, UpDirection);
}

//------------------------------------------------------------------------------

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 28931, "PREfast noise: Esp:1266")
#endif

inline XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveLH(double ViewWidth, double ViewHeight, double NearZ, double FarZ) noexcept
{
    assert(NearZ > 0.0 && FarZ > 0.0);
    assert(!XMDScalarNearEqual(ViewWidth, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(ViewHeight, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double TwoNearZ = NearZ + NearZ;
    double fRange   = FarZ / (FarZ - NearZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(TwoNearZ / ViewWidth, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, TwoNearZ / ViewHeight, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, fRange, 1.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, -fRange * NearZ, 0.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveRH(double ViewWidth, double ViewHeight, double NearZ, double FarZ) noexcept
{
    assert(NearZ > 0.0 && FarZ > 0.0);
    assert(!XMDScalarNearEqual(ViewWidth, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(ViewHeight, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double TwoNearZ = NearZ + NearZ;
    double fRange   = FarZ / (NearZ - FarZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(TwoNearZ / ViewWidth, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, TwoNearZ / ViewHeight, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, fRange, -1.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, fRange * NearZ, 0.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveFovLH(double FovAngleY, double AspectRatio, double NearZ, double FarZ) noexcept
{
    assert(NearZ > 0.0 && FarZ > 0.0);
    assert(!XMDScalarNearEqual(FovAngleY, 0.0, MathInternal::ProjectionEpsilon * 2.0));
    assert(!XMDScalarNearEqual(AspectRatio, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double SinFov;
    double CosFov;
    XMDScalarSinCos(&SinFov, &CosFov, 0.5 * FovAngleY);
    double Height = CosFov / SinFov;
    double Width  = Height / AspectRatio;
    double fRange = FarZ / (FarZ - NearZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(Width, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, Height, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, fRange, 1.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, -fRange * NearZ, 0.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveFovRH(double FovAngleY, double AspectRatio, double NearZ, double FarZ) noexcept
{
    assert(NearZ > 0.0 && FarZ > 0.0);
    assert(!XMDScalarNearEqual(FovAngleY, 0.0, MathInternal::ProjectionEpsilon * 2.0));
    assert(!XMDScalarNearEqual(AspectRatio, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double SinFov;
    double CosFov;
    XMDScalarSinCos(&SinFov, &CosFov, 0.5 * FovAngleY);
    double Height = CosFov / SinFov;
    double Width  = Height / AspectRatio;
    double fRange = FarZ / (NearZ - FarZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(Width, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, Height, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, fRange, -1.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, fRange * NearZ, 0.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV
XMDMatrixPerspectiveOffCenterLH(double ViewLeft, double ViewRight, double ViewBottom, double ViewTop, double NearZ, double FarZ) noexcept
{
    assert(NearZ > 0.0 && FarZ > 0.0);
    assert(!XMDScalarNearEqual(ViewRight, ViewLeft, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(ViewTop, ViewBottom, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double TwoNearZ         = NearZ + NearZ;
    double ReciprocalWidth  = 1.0 / (ViewRight - ViewLeft);
    double ReciprocalHeight = 1.0 / (ViewTop - ViewBottom);
    double fRange           = FarZ / (FarZ - NearZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(TwoNearZ * ReciprocalWidth, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, TwoNearZ * ReciprocalHeight, 0.0, 0.0);
    M.r[2] = XMDVectorSet(-(ViewLeft + ViewRight) * ReciprocalWidth, -(ViewTop + ViewBottom) * ReciprocalHeight, fRange, 1.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, -fRange * NearZ, 0.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV
XMDMatrixPerspectiveOffCenterRH(double ViewLeft, double ViewRight, double ViewBottom, double ViewTop, double NearZ, double FarZ) noexcept
{
    assert(NearZ > 0.0 && FarZ > 0.0);
    assert(!XMDScalarNearEqual(ViewRight, ViewLeft, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(ViewTop, ViewBottom, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double TwoNearZ         = NearZ + NearZ;
    double ReciprocalWidth  = 1.0 / (ViewRight - ViewLeft);
    double ReciprocalHeight = 1.0 / (ViewTop - ViewBottom);
    double fRange           = FarZ / (NearZ - FarZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(TwoNearZ * ReciprocalWidth, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, TwoNearZ * ReciprocalHeight, 0.0, 0.0);
    M.r[2] = XMDVectorSet((ViewLeft + ViewRight) * ReciprocalWidth, (ViewTop + ViewBottom) * ReciprocalHeight, fRange, -1.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, fRange * NearZ, 0.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixOrthographicLH(double ViewWidth, double ViewHeight, double NearZ, double FarZ) noexcept
{
    assert(!XMDScalarNearEqual(ViewWidth, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(ViewHeight, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double fRange = 1.0 / (FarZ - NearZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(2.0 / ViewWidth, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, 2.0 / ViewHeight, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, fRange, 0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, -fRange * NearZ, 1.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMatrixOrthographicRH(double ViewWidth, double ViewHeight, double NearZ, double FarZ) noexcept
{
    assert(!XMDScalarNearEqual(ViewWidth, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(ViewHeight, 0.0, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double fRange = 1.0 / (NearZ - FarZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(2.0 / ViewWidth, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, 2.0 / ViewHeight, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, fRange, 0.0);
    M.r[3] = XMDVectorSet(0.0, 0.0, fRange * NearZ, 1.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV
XMDMatrixOrthographicOffCenterLH(double ViewLeft, double ViewRight, double ViewBottom, double ViewTop, double NearZ, double FarZ) noexcept
{
    assert(!XMDScalarNearEqual(ViewRight, ViewLeft, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(ViewTop, ViewBottom, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double ReciprocalWidth  = 1.0 / (ViewRight - ViewLeft);
    double ReciprocalHeight = 1.0 / (ViewTop - ViewBottom);
    double fRange           = 1.0 / (FarZ - NearZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(ReciprocalWidth + ReciprocalWidth, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, ReciprocalHeight + ReciprocalHeight, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, fRange, 0.0);
    M.r[3] = XMDVectorSet(-(ViewLeft + ViewRight) * ReciprocalWidth, -(ViewTop + ViewBottom) * ReciprocalHeight, -fRange * NearZ, 1.0);
    return M;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV
XMDMatrixOrthographicOffCenterRH(double ViewLeft, double ViewRight, double ViewBottom, double ViewTop, double NearZ, double FarZ) noexcept
{
    assert(!XMDScalarNearEqual(ViewRight, ViewLeft, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(ViewTop, ViewBottom, MathInternal::ProjectionEpsilon));
    assert(!XMDScalarNearEqual(FarZ, NearZ, MathInternal::ProjectionEpsilon));

    double ReciprocalWidth  = 1.0 / (ViewRight - ViewLeft);
    double ReciprocalHeight = 1.0 / (ViewTop - ViewBottom);
    double fRange           = 1.0 / (NearZ - FarZ);

    XMDMATRIX M;
    M.r[0] = XMDVectorSet(ReciprocalWidth + ReciprocalWidth, 0.0, 0.0, 0.0);
    M.r[1] = XMDVectorSet(0.0, ReciprocalHeight + ReciprocalHeight, 0.0, 0.0);
    M.r[2] = XMDVectorSet(0.0, 0.0, fRange, 0.0);
    M.r[3] = XMDVectorSet(-(ViewLeft + ViewRight) * ReciprocalWidth, -(ViewTop + ViewBottom) * ReciprocalHeight, fRange * NearZ, 1.0);
    return M;
}

#ifdef _PREFAST_
#pragma prefast(pop)
#endif

/****************************************************************************
 *
 * XMDMATRIX operators and methods
 *
 ****************************************************************************/

//------------------------------------------------------------------------------

inline XMDMATRIX::XMDMATRIX(double m00,
    double                         m01,
    double                         m02,
    double                         m03,
    double                         m10,
    double                         m11,
    double                         m12,
    double                         m13,
    double                         m20,
    double                         m21,
    double                         m22,
    double                         m23,
    double                         m30,
    double                         m31,
    double                         m32,
    double                         m33) noexcept
{
    r[0] = XMDVectorSet(m00, m01, m02, m03);
    r[1] = XMDVectorSet(m10, m11, m12, m13);
    r[2] = XMDVectorSet(m20, m21, m22, m23);
    r[3] = XMDVectorSet(m30, m31, m32, m33);
}

//------------------------------------------------------------------------------

_Use_decl_annotations_ inline XMDMATRIX::XMDMATRIX(const double* pArray) noexcept
{
    assert(pArray != nullptr);
    r[0] = XMDLoadDouble4(reinterpret_cast<const XMDOUBLE4*>(pArray));
    r[1] = XMDLoadDouble4(reinterpret_cast<const XMDOUBLE4*>(pArray + 4));
    r[2] = XMDLoadDouble4(reinterpret_cast<const XMDOUBLE4*>(pArray + 8));
    r[3] = XMDLoadDouble4(reinterpret_cast<const XMDOUBLE4*>(pArray + 12));
}

//------------------------------------------------------------------------------

inline XMDMATRIX XMDMATRIX::operator-() const noexcept
{
    XMDMATRIX R;
    R.r[0] = XMDVectorNegate(r[0]);
    R.r[1] = XMDVectorNegate(r[1]);
    R.r[2] = XMDVectorNegate(r[2]);
    R.r[3] = XMDVectorNegate(r[3]);
    return R;
}

//------------------------------------------------------------------------------

inline XMDMATRIX& XM_CALLCONV XMDMATRIX::operator+=(FXMDMATRIX M) noexcept
{
    r[0] = XMDVectorAdd(r[0], M.r[0]);
    r[1] = XMDVectorAdd(r[1], M.r[1]);
    r[2] = XMDVectorAdd(r[2], M.r[2]);
    r[3] = XMDVectorAdd(r[3], M.r[3]);
    return *this;
}

//------------------------------------------------------------------------------

inline XMDMATRIX& XM_CALLCONV XMDMATRIX::operator-=(FXMDMATRIX M) noexcept
{
    r[0] = XMDVectorSubtract(r[0], M.r[0]);
    r[1] = XMDVectorSubtract(r[1], M.r[1]);
    r[2] = XMDVectorSubtract(r[2], M.r[2]);
    r[3] = XMDVectorSubtract(r[3], M.r[3]);
    return *this;
}

//------------------------------------------------------------------------------

inline XMDMATRIX& XM_CALLCONV XMDMATRIX::operator*=(FXMDMATRIX M) noexcept
{
    *this = XMDMatrixMultiply(*this, M);
    return *this;
}

//------------------------------------------------------------------------------

inline XMDMATRIX& XMDMATRIX::operator*=(double S) noexcept
{
    r[0] = XMDVectorScale(r[0], S);
    r[1] = XMDVectorScale(r[1], S);
    r[2] = XMDVectorScale(r[2], S);
    r[3] = XMDVectorScale(r[3], S);
    return *this;
}

//------------------------------------------------------------------------------

inline XMDMATRIX& XMDMATRIX::operator/=(double S) noexcept
{
    XMDVECTOR vS = XMDVectorReplicate(S);
    r[0]         = XMDVectorDivide(r[0], vS);
    r[1]         = XMDVectorDivide(r[1], vS);
    r[2]         = XMDVectorDivide(r[2], vS);
    r[3]         = XMDVectorDivide(r[3], vS);
    return *this;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMATRIX::operator+(FXMDMATRIX M) const noexcept
{
    XMDMATRIX R;
    R.r[0] = XMDVectorAdd(r[0], M.r[0]);
    R.r[1] = XMDVectorAdd(r[1], M.r[1]);
    R.r[2] = XMDVectorAdd(r[2], M.r[2]);
    R.r[3] = XMDVectorAdd(r[3], M.r[3]);
    return R;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMATRIX::operator-(FXMDMATRIX M) const noexcept
{
    XMDMATRIX R;
    R.r[0] = XMDVectorSubtract(r[0], M.r[0]);
    R.r[1] = XMDVectorSubtract(r[1], M.r[1]);
    R.r[2] = XMDVectorSubtract(r[2], M.r[2]);
    R.r[3] = XMDVectorSubtract(r[3], M.r[3]);
    return R;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV XMDMATRIX::operator*(FXMDMATRIX M) const noexcept
{
    return XMDMatrixMultiply(*this, M);
}

//------------------------------------------------------------------------------

inline XMDMATRIX XMDMATRIX::operator*(double S) const noexcept
{
    XMDMATRIX R;
    R.r[0] = XMDVectorScale(r[0], S);
    R.r[1] = XMDVectorScale(r[1], S);
    R.r[2] = XMDVectorScale(r[2], S);
    R.r[3] = XMDVectorScale(r[3], S);
    return R;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XMDMATRIX::operator/(double S) const noexcept
{
    XMDVECTOR vS = XMDVectorReplicate(S);
    XMDMATRIX R;
    R.r[0] = XMDVectorDivide(r[0], vS);
    R.r[1] = XMDVectorDivide(r[1], vS);
    R.r[2] = XMDVectorDivide(r[2], vS);
    R.r[3] = XMDVectorDivide(r[3], vS);
    return R;
}

//------------------------------------------------------------------------------

inline XMDMATRIX XM_CALLCONV operator*(double S, FXMDMATRIX M) noexcept
{
    XMDMATRIX R;
    R.r[0] = XMDVectorScale(M.r[0], S);
    R.r[1] = XMDVectorScale(M.r[1], S);
    R.r[2] = XMDVectorScale(M.r[2], S);
    R.r[3] = XMDVectorScale(M.r[3], S);
    return R;
}

/****************************************************************************
 *
 * XMDOUBLE3X3 operators
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDOUBLE3X3::XMDOUBLE3X3(const double* pArray) noexcept
{
    assert(pArray != nullptr);
    for (size_t Row = 0; Row < 3; Row++)
    {
        for (size_t Column = 0; Column < 3; Column++)
        {
            m[Row][Column] = pArray[Row * 3 + Column];
        }
    }
}

/****************************************************************************
 *
 * XMDOUBLE4X3 operators
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDOUBLE4X3::XMDOUBLE4X3(const double* pArray) noexcept
{
    assert(pArray != nullptr);

    m[0][0] = pArray[0];
    m[0][1] = pArray[1];
    m[0][2] = pArray[2];

    m[1][0] = pArray[3];
    m[1][1] = pArray[4];
    m[1][2] = pArray[5];

    m[2][0] = pArray[6];
    m[2][1] = pArray[7];
    m[2][2] = pArray[8];

    m[3][0] = pArray[9];
    m[3][1] = pArray[10];
    m[3][2] = pArray[11];
}

/****************************************************************************
 *
 * XMDOUBLE3X4 operators
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDOUBLE3X4::XMDOUBLE3X4(const double* pArray) noexcept
{
    assert(pArray != nullptr);

    m[0][0] = pArray[0];
    m[0][1] = pArray[1];
    m[0][2] = pArray[2];
    m[0][3] = pArray[3];

    m[1][0] = pArray[4];
    m[1][1] = pArray[5];
    m[1][2] = pArray[6];
    m[1][3] = pArray[7];

    m[2][0] = pArray[8];
    m[2][1] = pArray[9];
    m[2][2] = pArray[10];
    m[2][3] = pArray[11];
}

/****************************************************************************
 *
 * XMDOUBLE4X4 operators
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
_Use_decl_annotations_ inline XMDOUBLE4X4::XMDOUBLE4X4(const double* pArray) noexcept
{
    assert(pArray != nullptr);

    m[0][0] = pArray[0];
    m[0][1] = pArray[1];
    m[0][2] = pArray[2];
    m[0][3] = pArray[3];

    m[1][0] = pArray[4];
    m[1][1] = pArray[5];
    m[1][2] = pArray[6];
    m[1][3] = pArray[7];

    m[2][0] = pArray[8];
    m[2][1] = pArray[9];
    m[2][2] = pArray[10];
    m[2][3] = pArray[11];

    m[3][0] = pArray[12];
    m[3][1] = pArray[13];
    m[3][2] = pArray[14];
    m[3][3] = pArray[15];
}
