//-------------------------------------------------------------------------------------
// DirectXMathDoubleMisc.inl -- Double-precision extension for SIMD C++ Math library
//
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
//
// https://go.microsoft.com/fwlink/?LinkID=615560
//-------------------------------------------------------------------------------------

#pragma once

/****************************************************************************
 *
 * Quaternion
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
// Comparison operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDQuaternionEqual(FXMDVECTOR Q1, FXMDVECTOR Q2) noexcept
{
    return XMDVector4Equal(Q1, Q2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDQuaternionNotEqual(FXMDVECTOR Q1, FXMDVECTOR Q2) noexcept
{
    return XMDVector4NotEqual(Q1, Q2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDQuaternionIsNaN(FXMDVECTOR Q) noexcept
{
    return XMDVector4IsNaN(Q);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDQuaternionIsInfinite(FXMDVECTOR Q) noexcept
{
    return XMDVector4IsInfinite(Q);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDQuaternionIsIdentity(FXMDVECTOR Q) noexcept
{
    return XMDVector4Equal(Q, g_XMDIdentityR3.v);
}

//------------------------------------------------------------------------------
// Computation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionDot(FXMDVECTOR Q1, FXMDVECTOR Q2) noexcept
{
    return XMDVector4Dot(Q1, Q2);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionMultiply(FXMDVECTOR Q1, FXMDVECTOR Q2) noexcept
{
    // Returns the product Q2*Q1 (which is the concatenation of a rotation Q1 followed by the rotation Q2)

    // [ (Q2.w * Q1.x) + (Q2.x * Q1.w) + (Q2.y * Q1.z) - (Q2.z * Q1.y),
    //   (Q2.w * Q1.y) - (Q2.x * Q1.z) + (Q2.y * Q1.w) + (Q2.z * Q1.x),
    //   (Q2.w * Q1.z) + (Q2.x * Q1.y) - (Q2.y * Q1.x) + (Q2.z * Q1.w),
    //   (Q2.w * Q1.w) - (Q2.x * Q1.x) - (Q2.y * Q1.y) - (Q2.z * Q1.z) ]

#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 Result = { { { Q2.vector4_f64[3] * Q1.vector4_f64[0] + Q2.vector4_f64[0] * Q1.vector4_f64[3]
                                    + Q2.vector4_f64[1] * Q1.vector4_f64[2] - Q2.vector4_f64[2] * Q1.vector4_f64[1],
        Q2.vector4_f64[3] * Q1.vector4_f64[1] - Q2.vector4_f64[0] * Q1.vector4_f64[2] + Q2.vector4_f64[1] * Q1.vector4_f64[3]
            + Q2.vector4_f64[2] * Q1.vector4_f64[0],
        Q2.vector4_f64[3] * Q1.vector4_f64[2] + Q2.vector4_f64[0] * Q1.vector4_f64[1] - Q2.vector4_f64[1] * Q1.vector4_f64[0]
            + Q2.vector4_f64[2] * Q1.vector4_f64[3],
        Q2.vector4_f64[3] * Q1.vector4_f64[3] - Q2.vector4_f64[0] * Q1.vector4_f64[0] - Q2.vector4_f64[1] * Q1.vector4_f64[1]
            - Q2.vector4_f64[2] * Q1.vector4_f64[2] } } };
    return Result.v;
#else
    static const XMDVECTORU64 ControlWZYX = { { { 0, 0x8000000000000000ULL, 0, 0x8000000000000000ULL } } };
    static const XMDVECTORU64 ControlZWXY = { { { 0, 0, 0x8000000000000000ULL, 0x8000000000000000ULL } } };
    static const XMDVECTORU64 ControlYXWZ = { { { 0x8000000000000000ULL, 0, 0, 0x8000000000000000ULL } } };

    XMDVECTOR Q1WZYX = XMDVectorSwizzle<XM_SWIZZLE_W, XM_SWIZZLE_Z, XM_SWIZZLE_Y, XM_SWIZZLE_X>(Q1);
    XMDVECTOR Q1ZWXY = XMDVectorSwizzle<XM_SWIZZLE_Z, XM_SWIZZLE_W, XM_SWIZZLE_X, XM_SWIZZLE_Y>(Q1);
    XMDVECTOR Q1YXWZ = XMDVectorSwizzle<XM_SWIZZLE_Y, XM_SWIZZLE_X, XM_SWIZZLE_W, XM_SWIZZLE_Z>(Q1);
    Q1WZYX           = XMDVectorXorInt(Q1WZYX, ControlWZYX);
    Q1ZWXY           = XMDVectorXorInt(Q1ZWXY, ControlZWXY);
    Q1YXWZ           = XMDVectorXorInt(Q1YXWZ, ControlYXWZ);

    XMDVECTOR vResult = XMDVectorMultiply(XMDVectorSplatW(Q2), Q1);
    vResult           = XMDVectorMultiplyAdd(XMDVectorSplatX(Q2), Q1WZYX, vResult);
    XMDVECTOR vTemp   = XMDVectorMultiply(XMDVectorSplatY(Q2), Q1ZWXY);
    vTemp             = XMDVectorMultiplyAdd(XMDVectorSplatZ(Q2), Q1YXWZ, vTemp);
    return XMDVectorAdd(vResult, vTemp);
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionLengthSq(FXMDVECTOR Q) noexcept
{
    return XMDVector4LengthSq(Q);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionReciprocalLength(FXMDVECTOR Q) noexcept
{
    return XMDVector4ReciprocalLength(Q);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionLength(FXMDVECTOR Q) noexcept
{
    return XMDVector4Length(Q);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionNormalizeEst(FXMDVECTOR Q) noexcept
{
    return XMDVector4NormalizeEst(Q);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionNormalize(FXMDVECTOR Q) noexcept
{
    return XMDVector4Normalize(Q);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionConjugate(FXMDVECTOR Q) noexcept
{
    return XMDVectorXorInt(Q, g_XMDNegate3.v);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionInverse(FXMDVECTOR Q) noexcept
{
    XMDVECTOR L         = XMDVector4LengthSq(Q);
    XMDVECTOR Conjugate = XMDQuaternionConjugate(Q);

    XMDVECTOR Control = XMDVectorLessOrEqual(L, g_XMDEpsilon.v);

    XMDVECTOR Result = XMDVectorDivide(Conjugate, L);

    Result = XMDVectorSelect(Result, g_XMDZero, Control);

    return Result;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionLn(FXMDVECTOR Q) noexcept
{
    const double    w  = XMDVectorGetW(Q);
    const XMDVECTOR Q0 = XMDVectorAndInt(Q, g_XMDSelect1110.v);
    if (fabs(w) <= 1.0 - 1.0e-12)
    {
        // sin(acos(w)) = sqrt(1-w*w). The factored form retains precision near
        // either bound, and the bound guarantees a positive square-root input.
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        const __m128d sineSquared = _mm_set_sd((1.0 - w) * (1.0 + w));
        const double  sine        = _mm_cvtsd_f64(_mm_sqrt_sd(sineSquared, sineSquared));
#else
        const XMDVECTOR sineSquared = XMDVectorReplicate((1.0 - w) * (1.0 + w));
        const double    sine        = XMDVectorGetX(MathInternal::sqrt_replicated(sineSquared));
#endif
        const double theta = acos(w);
        return XMDVectorScale(Q0, theta / sine);
    }
    return Q0;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionExp(FXMDVECTOR Q) noexcept
{
    // The angle is replicated; evaluate sin/cos and the scale only once.
    const double angle = XMDVectorGetX(XMDVector3Length(Q));
    double       sine;
    double       cosine;
    XMDScalarSinCos(&sine, &cosine, angle);
    const double scale = angle == 0.0 ? 1.0 : sine / angle;
    return XMDVectorSelect(XMDVectorReplicate(cosine), XMDVectorScale(Q, scale), g_XMDSelect1110.v);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionSlerp(FXMDVECTOR Q0, FXMDVECTOR Q1, double t) noexcept
{
    XMDVECTOR T = XMDVectorReplicate(t);
    return XMDQuaternionSlerpV(Q0, Q1, T);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionSlerpV(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR T) noexcept
{
    assert((XMDVectorGetY(T) == XMDVectorGetX(T)) && (XMDVectorGetZ(T) == XMDVectorGetX(T)) && (XMDVectorGetW(T) == XMDVectorGetX(T)));

    // Result = Q0 * sin((1-t)*Omega)/sin(Omega) + Q1 * sin(t*Omega)/sin(Omega).
    // The dot product and interpolation parameter are scalars replicated in all
    // lanes. Evaluate each weight once and keep the final blend in SIMD registers.
    const double dot     = XMDVectorGetX(XMDQuaternionDot(Q0, Q1));
    const double sign    = dot < 0.0 ? -1.0 : 1.0;
    const double c       = fabs(dot);
    const double t       = XMDVectorGetX(T);
    double       weight0 = 1.0 - t;
    double       weight1 = t;
    if (c < 1.0 - 1.0e-15)
    {
        // Factoring avoids cancellation in 1 - c*c on targets without FMA.
        const double sine       = sqrt((1.0 - c) * (1.0 + c));
        const double omega      = acos(c);
        const double reciprocal = 1.0 / sine;
        weight0                 = XMDScalarSin(weight0 * omega) * reciprocal;
        weight1                 = XMDScalarSin(weight1 * omega) * reciprocal;
    }
    const XMDVECTOR result = XMDVectorScale(Q0, weight0);
    return XMDVectorMultiplyAdd(Q1, XMDVectorReplicate(weight1 * sign), result);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionSquad(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, GXMDVECTOR Q3, double t) noexcept
{
    XMDVECTOR T = XMDVectorReplicate(t);
    return XMDQuaternionSquadV(Q0, Q1, Q2, Q3, T);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionSquadV(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, GXMDVECTOR Q3, HXMDVECTOR T) noexcept
{
    assert((XMDVectorGetY(T) == XMDVectorGetX(T)) && (XMDVectorGetZ(T) == XMDVectorGetX(T)) && (XMDVectorGetW(T) == XMDVectorGetX(T)));

    XMDVECTOR       TP  = T;
    const XMDVECTOR Two = XMDVectorSplatConstant(2, 0);

    XMDVECTOR Q03 = XMDQuaternionSlerpV(Q0, Q3, T);
    XMDVECTOR Q12 = XMDQuaternionSlerpV(Q1, Q2, T);

    TP = XMDVectorNegativeMultiplySubtract(TP, TP, TP);
    TP = XMDVectorMultiply(TP, Two);

    XMDVECTOR Result = XMDQuaternionSlerpV(Q03, Q12, TP);

    return Result;
}

//------------------------------------------------------------------------------

_Use_decl_annotations_ inline void XM_CALLCONV
XMDQuaternionSquadSetup(XMDVECTOR* pA, XMDVECTOR* pB, XMDVECTOR* pC, FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, GXMDVECTOR Q3) noexcept
{
    assert(pA);
    assert(pB);
    assert(pC);

    XMDVECTOR LS12 = XMDQuaternionLengthSq(XMDVectorAdd(Q1, Q2));
    XMDVECTOR LD12 = XMDQuaternionLengthSq(XMDVectorSubtract(Q1, Q2));
    XMDVECTOR SQ2  = XMDVectorNegate(Q2);

    XMDVECTOR Control1 = XMDVectorLess(LS12, LD12);
    SQ2                = XMDVectorSelect(Q2, SQ2, Control1);

    XMDVECTOR LS01 = XMDQuaternionLengthSq(XMDVectorAdd(Q0, Q1));
    XMDVECTOR LD01 = XMDQuaternionLengthSq(XMDVectorSubtract(Q0, Q1));
    XMDVECTOR SQ0  = XMDVectorNegate(Q0);

    XMDVECTOR LS23 = XMDQuaternionLengthSq(XMDVectorAdd(SQ2, Q3));
    XMDVECTOR LD23 = XMDQuaternionLengthSq(XMDVectorSubtract(SQ2, Q3));
    XMDVECTOR SQ3  = XMDVectorNegate(Q3);

    XMDVECTOR Control0 = XMDVectorLess(LS01, LD01);
    XMDVECTOR Control2 = XMDVectorLess(LS23, LD23);

    SQ0 = XMDVectorSelect(Q0, SQ0, Control0);
    SQ3 = XMDVectorSelect(Q3, SQ3, Control2);

    XMDVECTOR InvQ1 = XMDQuaternionInverse(Q1);
    XMDVECTOR InvQ2 = XMDQuaternionInverse(SQ2);

    XMDVECTOR LnQ0 = XMDQuaternionLn(XMDQuaternionMultiply(InvQ1, SQ0));
    XMDVECTOR LnQ2 = XMDQuaternionLn(XMDQuaternionMultiply(InvQ1, SQ2));
    XMDVECTOR LnQ1 = XMDQuaternionLn(XMDQuaternionMultiply(InvQ2, Q1));
    XMDVECTOR LnQ3 = XMDQuaternionLn(XMDQuaternionMultiply(InvQ2, SQ3));

    const XMDVECTOR NegativeOneQuarter = XMDVectorSplatConstant(-1, 2);

    XMDVECTOR ExpQ02 = XMDVectorMultiply(XMDVectorAdd(LnQ0, LnQ2), NegativeOneQuarter);
    XMDVECTOR ExpQ13 = XMDVectorMultiply(XMDVectorAdd(LnQ1, LnQ3), NegativeOneQuarter);
    ExpQ02           = XMDQuaternionExp(ExpQ02);
    ExpQ13           = XMDQuaternionExp(ExpQ13);

    *pA = XMDQuaternionMultiply(Q1, ExpQ02);
    *pB = XMDQuaternionMultiply(SQ2, ExpQ13);
    *pC = SQ2;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionBaryCentric(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, double f, double g) noexcept
{
    double s = f + g;

    XMDVECTOR Result;
    if ((s < 1.0e-12) && (s > -1.0e-12))
    {
        Result = Q0;
    }
    else
    {
        XMDVECTOR Q01 = XMDQuaternionSlerp(Q0, Q1, s);
        XMDVECTOR Q02 = XMDQuaternionSlerp(Q0, Q2, s);

        Result = XMDQuaternionSlerp(Q01, Q02, g / s);
    }

    return Result;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionBaryCentricV(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, GXMDVECTOR F, HXMDVECTOR G) noexcept
{
    assert((XMDVectorGetY(F) == XMDVectorGetX(F)) && (XMDVectorGetZ(F) == XMDVectorGetX(F)) && (XMDVectorGetW(F) == XMDVectorGetX(F)));
    assert((XMDVectorGetY(G) == XMDVectorGetX(G)) && (XMDVectorGetZ(G) == XMDVectorGetX(G)) && (XMDVectorGetW(G) == XMDVectorGetX(G)));

    static const XMDVECTORF64 Epsilon = { { { 1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12 } } };

    XMDVECTOR S = XMDVectorAdd(F, G);

    XMDVECTOR Result;
    if (XMDVector4InBounds(S, Epsilon.v))
    {
        Result = Q0;
    }
    else
    {
        XMDVECTOR Q01 = XMDQuaternionSlerpV(Q0, Q1, S);
        XMDVECTOR Q02 = XMDQuaternionSlerpV(Q0, Q2, S);
        XMDVECTOR GS  = MathInternal::divide_replicated(XMDVectorReplicate(1.0), S);
        GS            = XMDVectorMultiply(G, GS);

        Result = XMDQuaternionSlerpV(Q01, Q02, GS);
    }

    return Result;
}

//------------------------------------------------------------------------------
// Transformation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionIdentity() noexcept
{
    return g_XMDIdentityR3.v;
}

//------------------------------------------------------------------------------
// Rotates about y-axis (Yaw), then x-axis (Pitch), then z-axis (Roll)

inline XMDVECTOR XM_CALLCONV XMDQuaternionRotationRollPitchYaw(double Pitch, double Yaw, double Roll) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    const double halfPitch = Pitch * 0.5;
    double       sp;
    double       cp;
    XMDScalarSinCos(&sp, &cp, halfPitch);
    const double halfYaw = Yaw * 0.5;
    double       sy;
    double       cy;
    XMDScalarSinCos(&sy, &cy, halfYaw);
    const double halfRoll = Roll * 0.5;
    double       sr;
    double       cr;
    XMDScalarSinCos(&sr, &cr, halfRoll);
    return XMDVectorSet((cr * sp * cy) + (sr * cp * sy),
        (cr * cp * sy) - (sr * sp * cy),
        (sr * cp * cy) - (cr * sp * sy),
        (cr * cp * cy) + (sr * sp * sy));
#else
    return XMDQuaternionRotationRollPitchYawFromVector(XMDVectorSet(Pitch, Yaw, Roll, 0.0));
#endif
}

//------------------------------------------------------------------------------
// Rotates about y-axis (Angles.y), then x-axis (Angles.x), then z-axis (Angles.z)

inline XMDVECTOR XM_CALLCONV XMDQuaternionRotationRollPitchYawFromVector(FXMDVECTOR Angles // <Pitch, Yaw, Roll, 0>
    ) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    return XMDQuaternionRotationRollPitchYaw(XMDVectorGetX(Angles), XMDVectorGetY(Angles), XMDVectorGetZ(Angles));
#else
    static const XMDVECTORF64 Sign = { { { 1.0, -1.0, -1.0, 1.0 } } };

    XMDVECTOR HalfAngles = XMDVectorMultiply(Angles, g_XMDOneHalf.v);

    XMDVECTOR SinAngles, CosAngles;
    XMDVectorSinCos(&SinAngles, &CosAngles, HalfAngles);

    XMDVECTOR P0 = XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_1X, XM_PERMUTE_1X, XM_PERMUTE_1X>(SinAngles, CosAngles);
    XMDVECTOR Y0 = XMDVectorPermute<XM_PERMUTE_1Y, XM_PERMUTE_0Y, XM_PERMUTE_1Y, XM_PERMUTE_1Y>(SinAngles, CosAngles);
    XMDVECTOR R0 = XMDVectorPermute<XM_PERMUTE_1Z, XM_PERMUTE_1Z, XM_PERMUTE_0Z, XM_PERMUTE_1Z>(SinAngles, CosAngles);
    XMDVECTOR P1 = XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_1X, XM_PERMUTE_1X, XM_PERMUTE_1X>(CosAngles, SinAngles);
    XMDVECTOR Y1 = XMDVectorPermute<XM_PERMUTE_1Y, XM_PERMUTE_0Y, XM_PERMUTE_1Y, XM_PERMUTE_1Y>(CosAngles, SinAngles);
    XMDVECTOR R1 = XMDVectorPermute<XM_PERMUTE_1Z, XM_PERMUTE_1Z, XM_PERMUTE_0Z, XM_PERMUTE_1Z>(CosAngles, SinAngles);

    XMDVECTOR Q1 = XMDVectorMultiply(P1, Sign.v);
    XMDVECTOR Q0 = XMDVectorMultiply(P0, Y0);
    Q1           = XMDVectorMultiply(Q1, Y1);
    Q0           = XMDVectorMultiply(Q0, R0);
    XMDVECTOR Q  = XMDVectorMultiplyAdd(Q1, R1, Q0);

    return Q;
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionRotationNormal(FXMDVECTOR NormalAxis, double Angle) noexcept
{
    XMDVECTOR N = XMDVectorSelect(g_XMDOne.v, NormalAxis, g_XMDSelect1110.v);

    double SinV, CosV;
    XMDScalarSinCos(&SinV, &CosV, 0.5 * Angle);

    XMDVECTOR Scale = XMDVectorSet(SinV, SinV, SinV, CosV);
    return XMDVectorMultiply(N, Scale);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionRotationAxis(FXMDVECTOR Axis, double Angle) noexcept
{
    assert(!XMDVector3Equal(Axis, XMDVectorZero()));
    assert(!XMDVector3IsInfinite(Axis));

    XMDVECTOR Normal = XMDVector3Normalize(Axis);
    XMDVECTOR Q      = XMDQuaternionRotationNormal(Normal, Angle);
    return Q;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDQuaternionRotationMatrix(FXMDMATRIX M) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    XMDVECTORF64 q;
    const double r22 = M.m[2][2];
    if (r22 <= 0.0) // x^2 + y^2 >= z^2 + w^2
    {
        const double dif10 = M.m[1][1] - M.m[0][0];
        const double omr22 = 1.0 - r22;
        if (dif10 <= 0.0) // x^2 >= y^2
        {
            const double fourXSqr = omr22 - dif10;
            const double inv4x    = 0.5 / sqrt(fourXSqr);
            q.f[0]                = fourXSqr * inv4x;
            q.f[1]                = (M.m[0][1] + M.m[1][0]) * inv4x;
            q.f[2]                = (M.m[0][2] + M.m[2][0]) * inv4x;
            q.f[3]                = (M.m[1][2] - M.m[2][1]) * inv4x;
        }
        else // y^2 >= x^2
        {
            const double fourYSqr = omr22 + dif10;
            const double inv4y    = 0.5 / sqrt(fourYSqr);
            q.f[0]                = (M.m[0][1] + M.m[1][0]) * inv4y;
            q.f[1]                = fourYSqr * inv4y;
            q.f[2]                = (M.m[1][2] + M.m[2][1]) * inv4y;
            q.f[3]                = (M.m[2][0] - M.m[0][2]) * inv4y;
        }
    }
    else // z^2 + w^2 >= x^2 + y^2
    {
        const double sum10 = M.m[1][1] + M.m[0][0];
        const double opr22 = 1.0 + r22;
        if (sum10 <= 0.0) // z^2 >= w^2
        {
            const double fourZSqr = opr22 - sum10;
            const double inv4z    = 0.5 / sqrt(fourZSqr);
            q.f[0]                = (M.m[0][2] + M.m[2][0]) * inv4z;
            q.f[1]                = (M.m[1][2] + M.m[2][1]) * inv4z;
            q.f[2]                = fourZSqr * inv4z;
            q.f[3]                = (M.m[0][1] - M.m[1][0]) * inv4z;
        }
        else // w^2 >= z^2
        {
            const double fourWSqr = opr22 + sum10;
            const double inv4w    = 0.5 / sqrt(fourWSqr);
            q.f[0]                = (M.m[1][2] - M.m[2][1]) * inv4w;
            q.f[1]                = (M.m[2][0] - M.m[0][2]) * inv4w;
            q.f[2]                = (M.m[0][1] - M.m[1][0]) * inv4w;
            q.f[3]                = fourWSqr * inv4w;
        }
    }
    return q.v;
#else
    static const XMDVECTORF64 XMPMMP = { { { +1.0, -1.0, -1.0, +1.0 } } };
    static const XMDVECTORF64 XMMPMP = { { { -1.0, +1.0, -1.0, +1.0 } } };
    static const XMDVECTORF64 XMMMPP = { { { -1.0, -1.0, +1.0, +1.0 } } };

    const XMDVECTOR r0 = M.r[0];
    const XMDVECTOR r1 = M.r[1];
    const XMDVECTOR r2 = M.r[2];

    const XMDVECTOR r00 = XMDVectorSplatX(r0);
    const XMDVECTOR r11 = XMDVectorSplatY(r1);
    const XMDVECTOR r22 = XMDVectorSplatZ(r2);

    // Select the row of the tensor-product matrix that has the largest
    // magnitude.
    const XMDVECTOR x2gey2       = XMDVectorLessOrEqual(XMDVectorSubtract(r11, r00), XMDVectorZero());
    const XMDVECTOR z2gew2       = XMDVectorLessOrEqual(XMDVectorAdd(r11, r00), XMDVectorZero());
    const XMDVECTOR x2py2gez2pw2 = XMDVectorLessOrEqual(r22, XMDVectorZero());

    XMDVECTOR x2y2z2w2 = XMDVectorMultiplyAdd(XMPMMP.v, r00, XMDVectorSplatOne());
    x2y2z2w2           = XMDVectorMultiplyAdd(XMMPMP.v, r11, x2y2z2w2);
    x2y2z2w2           = XMDVectorMultiplyAdd(XMMMPP.v, r22, x2y2z2w2);

    const XMDVECTOR xyxzyz = XMDVectorAdd(XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_0Z, XM_PERMUTE_1Z, XM_PERMUTE_1Y>(r0, r1),
        XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_1X, XM_PERMUTE_1Y, XM_PERMUTE_0X>(r1, r2));
    const XMDVECTOR xwywzw
        = XMDVectorMultiply(XMDVectorSubtract(XMDVectorPermute<XM_PERMUTE_0Y, XM_PERMUTE_0X, XM_PERMUTE_1X, XM_PERMUTE_1X>(r2, r1),
                                XMDVectorPermute<XM_PERMUTE_0Z, XM_PERMUTE_1Z, XM_PERMUTE_1Y, XM_PERMUTE_0Z>(r1, r0)),
            XMMPMP.v);

    static const XMDVECTORU64 Select0001 = { { { XMD_SELECT_0, XMD_SELECT_0, XMD_SELECT_0, XMD_SELECT_1 } } };
    const XMDVECTOR           tensor0
        = XMDVectorSelect(XMDVectorPermute<XM_PERMUTE_0X, XM_PERMUTE_1X, XM_PERMUTE_1Y, XM_PERMUTE_1Z>(x2y2z2w2, xyxzyz),
            XMDVectorSplatX(xwywzw),
            Select0001.v);
    const XMDVECTOR tensor1
        = XMDVectorSelect(XMDVectorPermute<XM_PERMUTE_1X, XM_PERMUTE_0Y, XM_PERMUTE_1Z, XM_PERMUTE_1W>(x2y2z2w2, xyxzyz),
            XMDVectorSplatY(xwywzw),
            Select0001.v);
    const XMDVECTOR tensor2
        = XMDVectorSelect(XMDVectorPermute<XM_PERMUTE_1Y, XM_PERMUTE_1Z, XM_PERMUTE_0Z, XM_PERMUTE_1W>(x2y2z2w2, xyxzyz),
            XMDVectorSplatZ(xwywzw),
            Select0001.v);
    const XMDVECTOR tensor3 = XMDVectorSelect(xwywzw, XMDVectorSplatW(x2y2z2w2), Select0001.v);

    const XMDVECTOR tensor01 = XMDVectorSelect(tensor1, tensor0, x2gey2);
    const XMDVECTOR tensor23 = XMDVectorSelect(tensor3, tensor2, z2gew2);
    const XMDVECTOR tensor   = XMDVectorSelect(tensor23, tensor01, x2py2gez2pw2);

    // Normalize the row.  No division by zero is possible because the
    // quaternion is unit-length (and the row is a nonzero multiple of
    // the quaternion).
    const XMDVECTOR length = XMDVector4Length(tensor);
    return XMDVectorDivide(tensor, length);
#endif
}

//------------------------------------------------------------------------------
// Conversion operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

_Use_decl_annotations_ inline void XM_CALLCONV XMDQuaternionToAxisAngle(XMDVECTOR* pAxis, double* pAngle, FXMDVECTOR Q) noexcept
{
    assert(pAxis);
    assert(pAngle);

    *pAxis = Q;

    *pAngle = 2.0 * XMDScalarACos(XMDVectorGetW(Q));
}

/****************************************************************************
 *
 * Plane
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
// Comparison operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDPlaneEqual(FXMDVECTOR P1, FXMDVECTOR P2) noexcept
{
    return XMDVector4Equal(P1, P2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDPlaneNearEqual(FXMDVECTOR P1, FXMDVECTOR P2, FXMDVECTOR Epsilon) noexcept
{
    XMDVECTOR NP1 = XMDPlaneNormalize(P1);
    XMDVECTOR NP2 = XMDPlaneNormalize(P2);
    return XMDVector4NearEqual(NP1, NP2, Epsilon);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDPlaneNotEqual(FXMDVECTOR P1, FXMDVECTOR P2) noexcept
{
    return XMDVector4NotEqual(P1, P2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDPlaneIsNaN(FXMDVECTOR P) noexcept
{
    return XMDVector4IsNaN(P);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDPlaneIsInfinite(FXMDVECTOR P) noexcept
{
    return XMDVector4IsInfinite(P);
}

//------------------------------------------------------------------------------
// Computation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDPlaneDot(FXMDVECTOR P, FXMDVECTOR V) noexcept
{
    return XMDVector4Dot(P, V);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDPlaneDotCoord(FXMDVECTOR P, FXMDVECTOR V) noexcept
{
    // Result = P[0] * V[0] + P[1] * V[1] + P[2] * V[2] + P[3]

    XMDVECTOR V3     = XMDVectorSelect(g_XMDOne.v, V, g_XMDSelect1110.v);
    XMDVECTOR Result = XMDVector4Dot(P, V3);
    return Result;
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDPlaneDotNormal(FXMDVECTOR P, FXMDVECTOR V) noexcept
{
    return XMDVector3Dot(P, V);
}

//------------------------------------------------------------------------------
// XMDPlaneNormalizeEst uses a reciprocal estimate and
// returns QNaN on zero and infinite vectors.

inline XMDVECTOR XM_CALLCONV XMDPlaneNormalizeEst(FXMDVECTOR P) noexcept
{
    return XMDVectorMultiply(P, XMDVector3ReciprocalLengthEst(P));
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDPlaneNormalize(FXMDVECTOR P) noexcept
{
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    double fLengthSq
        = sqrt((P.vector4_f64[0] * P.vector4_f64[0]) + (P.vector4_f64[1] * P.vector4_f64[1]) + (P.vector4_f64[2] * P.vector4_f64[2]));
    // Prevent divide by zero
    if (fLengthSq > 0)
    {
        fLengthSq = 1.0 / fLengthSq;
    }
    XMDVECTORF64 vResult = {
        { { P.vector4_f64[0] * fLengthSq, P.vector4_f64[1] * fLengthSq, P.vector4_f64[2] * fLengthSq, P.vector4_f64[3] * fLengthSq } }
    };
    return vResult.v;
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    const XMDVECTOR lengthSq = XMDVector3LengthSq(P);
    const XMDVECTOR result   = XMDVectorDivide(P, XMDVectorSqrt(lengthSq));
    return XMDVectorAndCInt(result, XMDVectorEqualInt(lengthSq, XMDVectorSplatInfinity()));
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    XMDVECTOR vLength = XMDVector3ReciprocalLength(P);
    return XMDVectorMultiply(P, vLength);
#else
    XMDVECTOR vLengthSq = XMDVector3LengthSq(P);
    // Prepare for the division
    XMDVECTOR vResult = MathInternal::sqrt_replicated(vLengthSq);
    // Failsafe on zero (Or epsilon) length planes
    // If the length is infinity, set the elements to zero
    vLengthSq = XMDVectorNotEqual(vLengthSq, g_XMDInfinity.v);
    // Reciprocal mul to perform the normalization
    vResult = XMDVectorDivide(P, vResult);
    // Any that are infinity, set to zero
    vResult = XMDVectorAndInt(vResult, vLengthSq);
    return vResult;
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDPlaneIntersectLine(FXMDVECTOR P, FXMDVECTOR LinePoint1, FXMDVECTOR LinePoint2) noexcept
{
    XMDVECTOR V1 = XMDVector3Dot(P, LinePoint1);
    XMDVECTOR V2 = XMDVector3Dot(P, LinePoint2);
    XMDVECTOR D  = XMDVectorSubtract(V1, V2);

    XMDVECTOR VT = XMDPlaneDotCoord(P, LinePoint1);
    VT           = XMDVectorDivide(VT, D);

    XMDVECTOR Point = XMDVectorSubtract(LinePoint2, LinePoint1);
    Point           = XMDVectorMultiplyAdd(Point, VT, LinePoint1);

    const XMDVECTOR Zero    = XMDVectorZero();
    XMDVECTOR       Control = XMDVectorNearEqual(D, Zero, g_XMDEpsilon.v);

    return XMDVectorSelect(Point, g_XMDQNaN.v, Control);
}

//------------------------------------------------------------------------------

_Use_decl_annotations_ inline void XM_CALLCONV XMDPlaneIntersectPlane(XMDVECTOR* pLinePoint1,
    XMDVECTOR*                                                                   pLinePoint2,
    FXMDVECTOR                                                                   P1,
    FXMDVECTOR                                                                   P2) noexcept
{
    assert(pLinePoint1);
    assert(pLinePoint2);

    XMDVECTOR V1 = XMDVector3Cross(P2, P1);

    XMDVECTOR LengthSq = XMDVector3LengthSq(V1);

    XMDVECTOR V2 = XMDVector3Cross(P2, V1);

    XMDVECTOR P1W   = XMDVectorSplatW(P1);
    XMDVECTOR Point = XMDVectorMultiply(V2, P1W);

    XMDVECTOR V3 = XMDVector3Cross(V1, P1);

    XMDVECTOR P2W = XMDVectorSplatW(P2);
    Point         = XMDVectorMultiplyAdd(V3, P2W, Point);

    XMDVECTOR LinePoint1 = XMDVectorDivide(Point, LengthSq);

    XMDVECTOR LinePoint2 = XMDVectorAdd(LinePoint1, V1);

    XMDVECTOR Control = XMDVectorLessOrEqual(LengthSq, g_XMDEpsilon.v);
    *pLinePoint1      = XMDVectorSelect(LinePoint1, g_XMDQNaN.v, Control);
    *pLinePoint2      = XMDVectorSelect(LinePoint2, g_XMDQNaN.v, Control);
}

//------------------------------------------------------------------------------
// Transforms a plane given an inverse transpose matrix

inline XMDVECTOR XM_CALLCONV XMDPlaneTransform(FXMDVECTOR P, FXMDMATRIX ITM) noexcept
{
    XMDVECTOR W = XMDVectorSplatW(P);
    XMDVECTOR Z = XMDVectorSplatZ(P);
    XMDVECTOR Y = XMDVectorSplatY(P);
    XMDVECTOR X = XMDVectorSplatX(P);

    XMDVECTOR Result = XMDVectorMultiply(W, ITM.r[3]);
    Result           = XMDVectorMultiplyAdd(Z, ITM.r[2], Result);
    Result           = XMDVectorMultiplyAdd(Y, ITM.r[1], Result);
    Result           = XMDVectorMultiplyAdd(X, ITM.r[0], Result);
    return Result;
}

//------------------------------------------------------------------------------
// Transforms an array of planes given an inverse transpose matrix

_Use_decl_annotations_ inline XMDOUBLE4* XM_CALLCONV XMDPlaneTransformStream(XMDOUBLE4* pOutputStream,
    size_t                                                                              OutputStride,
    const XMDOUBLE4*                                                                    pInputStream,
    size_t                                                                              InputStride,
    size_t                                                                              PlaneCount,
    FXMDMATRIX                                                                          ITM) noexcept
{
    return XMDVector4TransformStream(pOutputStream, OutputStride, pInputStream, InputStride, PlaneCount, ITM);
}

//------------------------------------------------------------------------------
// Conversion operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDPlaneFromPointNormal(FXMDVECTOR Point, FXMDVECTOR Normal) noexcept
{
    XMDVECTOR W = XMDVector3Dot(Point, Normal);
    W           = XMDVectorNegate(W);
    return XMDVectorSelect(W, Normal, g_XMDSelect1110.v);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDPlaneFromPoints(FXMDVECTOR Point1, FXMDVECTOR Point2, FXMDVECTOR Point3) noexcept
{
    XMDVECTOR V21 = XMDVectorSubtract(Point1, Point2);
    XMDVECTOR V31 = XMDVectorSubtract(Point1, Point3);

    XMDVECTOR N = XMDVector3Cross(V21, V31);
    N           = XMDVector3Normalize(N);

    XMDVECTOR D = XMDPlaneDotNormal(N, Point1);
    D           = XMDVectorNegate(D);

    XMDVECTOR Result = XMDVectorSetW(N, XMDVectorGetX(D));

    return Result;
}

/****************************************************************************
 *
 * Color
 *
 ****************************************************************************/

//------------------------------------------------------------------------------
// Comparison operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDColorEqual(FXMDVECTOR C1, FXMDVECTOR C2) noexcept
{
    return XMDVector4Equal(C1, C2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDColorNotEqual(FXMDVECTOR C1, FXMDVECTOR C2) noexcept
{
    return XMDVector4NotEqual(C1, C2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDColorGreater(FXMDVECTOR C1, FXMDVECTOR C2) noexcept
{
    return XMDVector4Greater(C1, C2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDColorGreaterOrEqual(FXMDVECTOR C1, FXMDVECTOR C2) noexcept
{
    return XMDVector4GreaterOrEqual(C1, C2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDColorLess(FXMDVECTOR C1, FXMDVECTOR C2) noexcept
{
    return XMDVector4Less(C1, C2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDColorLessOrEqual(FXMDVECTOR C1, FXMDVECTOR C2) noexcept
{
    return XMDVector4LessOrEqual(C1, C2);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDColorIsNaN(FXMDVECTOR C) noexcept
{
    return XMDVector4IsNaN(C);
}

//------------------------------------------------------------------------------

inline bool XM_CALLCONV XMDColorIsInfinite(FXMDVECTOR C) noexcept
{
    return XMDVector4IsInfinite(C);
}

//------------------------------------------------------------------------------
// Computation operations
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorNegative(FXMDVECTOR vColor) noexcept
{
    const XMDVECTOR negative = XMDVectorSubtract(XMDVectorSplatOne(), vColor);
    return XMDVectorSelect(vColor, negative, g_XMDSelect1110.v);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorModulate(FXMDVECTOR C1, FXMDVECTOR C2) noexcept
{
    return XMDVectorMultiply(C1, C2);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorAdjustSaturation(FXMDVECTOR vColor, double fSaturation) noexcept
{
    // Luminance = 0.2125 * vColor[0] + 0.7154 * vColor[1] + 0.0721 * vColor[2];
    // Result = (vColor - Luminance) * fSaturation + Luminance;

    const XMDVECTOR luminance = XMDVector3Dot(vColor, XMDVectorSet(0.2125, 0.7154, 0.0721, 0.0));
    const XMDVECTOR adjusted  = XMDVectorMultiplyAdd(XMDVectorSubtract(vColor, luminance), XMDVectorReplicate(fSaturation), luminance);
    return XMDVectorSelect(vColor, adjusted, g_XMDSelect1110.v);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorAdjustContrast(FXMDVECTOR vColor, double fContrast) noexcept
{
    // Result = (vColor - 0.5) * fContrast + 0.5;

    const XMDVECTOR vScale  = XMDVectorReplicate(fContrast);
    XMDVECTOR       vResult = XMDVectorSubtract(vColor, g_XMDOneHalf.v);
    vResult                 = XMDVectorMultiplyAdd(vResult, vScale, g_XMDOneHalf.v);
    return XMDVectorSelect(vColor, vResult, g_XMDSelect1110.v);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorRGBToHSL(FXMDVECTOR rgb) noexcept
{
    XMDVECTOR r = XMDVectorSplatX(rgb);
    XMDVECTOR g = XMDVectorSplatY(rgb);
    XMDVECTOR b = XMDVectorSplatZ(rgb);

    XMDVECTOR min = XMDVectorMin(r, XMDVectorMin(g, b));
    XMDVECTOR max = XMDVectorMax(r, XMDVectorMax(g, b));

    XMDVECTOR l = XMDVectorMultiply(XMDVectorAdd(min, max), g_XMDOneHalf);

    XMDVECTOR d = XMDVectorSubtract(max, min);

    XMDVECTOR la = XMDVectorSelect(rgb, l, g_XMDSelect1110);

    if (XMDVector3Less(d, g_XMDEpsilon))
    {
        // Achromatic, assume H and S of 0
        return XMDVectorSelect(la, g_XMDZero, g_XMDSelect1100);
    }
    else
    {
        XMDVECTOR s, h;

        XMDVECTOR d2 = XMDVectorAdd(min, max);

        if (XMDVector3Greater(l, g_XMDOneHalf))
        {
            // d / (2-max-min)
            s = XMDVectorDivide(d, XMDVectorSubtract(g_XMDTwo, d2));
        }
        else
        {
            // d / (max+min)
            s = XMDVectorDivide(d, d2);
        }

        if (XMDVector3Equal(r, max))
        {
            // Red is max
            h = XMDVectorDivide(XMDVectorSubtract(g, b), d);
        }
        else if (XMDVector3Equal(g, max))
        {
            // Green is max
            h = XMDVectorDivide(XMDVectorSubtract(b, r), d);
            h = XMDVectorAdd(h, g_XMDTwo);
        }
        else
        {
            // Blue is max
            h = XMDVectorDivide(XMDVectorSubtract(r, g), d);
            h = XMDVectorAdd(h, g_XMDFour);
        }

        h = XMDVectorDivide(h, g_XMDSix);

        if (XMDVector3Less(h, g_XMDZero))
            h = XMDVectorAdd(h, g_XMDOne);

        XMDVECTOR lha = XMDVectorSelect(la, h, g_XMDSelect1100);
        return XMDVectorSelect(s, lha, g_XMDSelect1011);
    }
}

//------------------------------------------------------------------------------

namespace MathInternal
{

    inline XMDVECTOR XM_CALLCONV XMDColorHue2Clr(FXMDVECTOR p, FXMDVECTOR q, FXMDVECTOR h) noexcept
    {
        static const XMDVECTORF64 oneSixth  = { { { 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0 } } };
        static const XMDVECTORF64 twoThirds = { { { 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0 } } };

        XMDVECTOR t = h;

        if (XMDVector3Less(t, g_XMDZero))
            t = XMDVectorAdd(t, g_XMDOne);

        if (XMDVector3Greater(t, g_XMDOne))
            t = XMDVectorSubtract(t, g_XMDOne);

        if (XMDVector3Less(t, oneSixth))
        {
            // p + (q - p) * 6 * t
            XMDVECTOR t1 = XMDVectorSubtract(q, p);
            XMDVECTOR t2 = XMDVectorMultiply(g_XMDSix, t);
            return XMDVectorMultiplyAdd(t1, t2, p);
        }

        if (XMDVector3Less(t, g_XMDOneHalf))
            return q;

        if (XMDVector3Less(t, twoThirds))
        {
            // p + (q - p) * 6 * (2/3 - t)
            XMDVECTOR t1 = XMDVectorSubtract(q, p);
            XMDVECTOR t2 = XMDVectorMultiply(g_XMDSix, XMDVectorSubtract(twoThirds, t));
            return XMDVectorMultiplyAdd(t1, t2, p);
        }

        return p;
    }

} // namespace MathInternal

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorHSLToRGB(FXMDVECTOR hsl) noexcept
{
    static const XMDVECTORF64 oneThird = { { { 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 } } };

    XMDVECTOR s = XMDVectorSplatY(hsl);
    XMDVECTOR l = XMDVectorSplatZ(hsl);

    if (XMDVector3NearEqual(s, g_XMDZero, g_XMDEpsilon))
    {
        // Achromatic
        return XMDVectorSelect(hsl, l, g_XMDSelect1110);
    }
    else
    {
        XMDVECTOR h = XMDVectorSplatX(hsl);

        XMDVECTOR q;
        if (XMDVector3Less(l, g_XMDOneHalf))
        {
            q = XMDVectorMultiply(l, XMDVectorAdd(g_XMDOne, s));
        }
        else
        {
            q = XMDVectorSubtract(XMDVectorAdd(l, s), XMDVectorMultiply(l, s));
        }

        XMDVECTOR p = XMDVectorSubtract(XMDVectorMultiply(g_XMDTwo, l), q);

        XMDVECTOR r = DirectX::MathInternal::XMDColorHue2Clr(p, q, XMDVectorAdd(h, oneThird));
        XMDVECTOR g = DirectX::MathInternal::XMDColorHue2Clr(p, q, h);
        XMDVECTOR b = DirectX::MathInternal::XMDColorHue2Clr(p, q, XMDVectorSubtract(h, oneThird));

        XMDVECTOR rg = XMDVectorSelect(g, r, g_XMDSelect1000);
        XMDVECTOR ba = XMDVectorSelect(hsl, b, g_XMDSelect1110);

        return XMDVectorSelect(ba, rg, g_XMDSelect1100);
    }
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorRGBToHSV(FXMDVECTOR rgb) noexcept
{
    XMDVECTOR r = XMDVectorSplatX(rgb);
    XMDVECTOR g = XMDVectorSplatY(rgb);
    XMDVECTOR b = XMDVectorSplatZ(rgb);

    XMDVECTOR min = XMDVectorMin(r, XMDVectorMin(g, b));
    XMDVECTOR v   = XMDVectorMax(r, XMDVectorMax(g, b));

    XMDVECTOR d = XMDVectorSubtract(v, min);

    XMDVECTOR s = (XMDVector3NearEqual(v, g_XMDZero, g_XMDEpsilon)) ? g_XMDZero : XMDVectorDivide(d, v);

    if (XMDVector3Less(d, g_XMDEpsilon))
    {
        // Achromatic, assume H of 0
        XMDVECTOR hv  = XMDVectorSelect(v, g_XMDZero, g_XMDSelect1000);
        XMDVECTOR hva = XMDVectorSelect(rgb, hv, g_XMDSelect1110);
        return XMDVectorSelect(s, hva, g_XMDSelect1011);
    }
    else
    {
        XMDVECTOR h;

        if (XMDVector3Equal(r, v))
        {
            // Red is max
            h = XMDVectorDivide(XMDVectorSubtract(g, b), d);

            if (XMDVector3Less(g, b))
                h = XMDVectorAdd(h, g_XMDSix);
        }
        else if (XMDVector3Equal(g, v))
        {
            // Green is max
            h = XMDVectorDivide(XMDVectorSubtract(b, r), d);
            h = XMDVectorAdd(h, g_XMDTwo);
        }
        else
        {
            // Blue is max
            h = XMDVectorDivide(XMDVectorSubtract(r, g), d);
            h = XMDVectorAdd(h, g_XMDFour);
        }

        h = XMDVectorDivide(h, g_XMDSix);

        XMDVECTOR hv  = XMDVectorSelect(v, h, g_XMDSelect1000);
        XMDVECTOR hva = XMDVectorSelect(rgb, hv, g_XMDSelect1110);
        return XMDVectorSelect(s, hva, g_XMDSelect1011);
    }
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorHSVToRGB(FXMDVECTOR hsv) noexcept
{
    const double h = XMDVectorGetX(hsv);
    const double s = XMDVectorGetY(hsv);
    const double v = XMDVectorGetZ(hsv);
    const double a = XMDVectorGetW(hsv);

    const double h6 = h * 6.0;
    double       i  = floor(h6);
    const double f  = h6 - i;

    // An unsigned comparison with the bits of 1.0 also catches negative hues and NaNs.
    const uint64_t bits = XMDVectorGetIntX(hsv);
    if (bits >= 0x3FF0000000000000ULL)
    {
        // DBL_MAX / 6 rounds to the first hue whose product with six overflows.
        const uint64_t limit = XMDVectorGetIntX(XMDVectorReplicate(DBL_MAX / 6.0));
        if ((bits & 0x7FFFFFFFFFFFFFFFULL) >= limit)
            return XMDVectorSelect(hsv, g_XMDQNaN.v, g_XMDSelect1110.v);
        i = fmod(i, 6.0);
    }

    const double p = v * (1.0 - s);
    const double q = v * (1.0 - f * s);
    const double t = v * (1.0 - (1.0 - f) * s);

    switch (static_cast<int>(i))
    {
    case 0:  return XMDVectorSet(v, t, p, a);
    case 1:  return XMDVectorSet(q, v, p, a);
    case 2:  return XMDVectorSet(p, v, t, a);
    case 3:  return XMDVectorSet(p, q, v, a);
    case 4:  return XMDVectorSet(t, p, v, a);
    default: return XMDVectorSet(v, p, q, a);
    }
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorRGBToYUV(FXMDVECTOR rgb) noexcept
{
    static const XMDVECTORF64 Scale0 = { { { 0.299, -0.147, 0.615, 0.0 } } };
    static const XMDVECTORF64 Scale1 = { { { 0.587, -0.289, -0.515, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { 0.114, 0.436, -0.100, 0.0 } } };

    XMDMATRIX M(Scale0, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVector3Transform(rgb, M);

    return XMDVectorSelect(rgb, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorYUVToRGB(FXMDVECTOR yuv) noexcept
{
    static const XMDVECTORF64 Scale1 = { { { 0.0, -0.395, 2.032, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { 1.140, -0.581, 0.0, 0.0 } } };

    XMDMATRIX M(g_XMDOne, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVector3Transform(yuv, M);

    return XMDVectorSelect(yuv, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorRGBToYUV_HD(FXMDVECTOR rgb) noexcept
{
    static const XMDVECTORF64 Scale0 = { { { 0.2126, -0.0997, 0.6150, 0.0 } } };
    static const XMDVECTORF64 Scale1 = { { { 0.7152, -0.3354, -0.5586, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { 0.0722, 0.4351, -0.0564, 0.0 } } };

    XMDMATRIX M(Scale0, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVector3Transform(rgb, M);

    return XMDVectorSelect(rgb, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorYUVToRGB_HD(FXMDVECTOR yuv) noexcept
{
    static const XMDVECTORF64 Scale1 = { { { 0.0, -0.2153, 2.1324, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { 1.2803, -0.3806, 0.0, 0.0 } } };

    XMDMATRIX M(g_XMDOne, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVector3Transform(yuv, M);

    return XMDVectorSelect(yuv, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorRGBToYUV_UHD(FXMDVECTOR rgb) noexcept
{
    static const XMDVECTORF64 Scale0 = { { { 0.2627, -0.1215, 0.6150, 0.0 } } };
    static const XMDVECTORF64 Scale1 = { { { 0.6780, -0.3136, -0.5655, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { 0.0593, 0.4351, -0.0495, 0.0 } } };

    XMDMATRIX M(Scale0, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVector3Transform(rgb, M);

    return XMDVectorSelect(rgb, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorYUVToRGB_UHD(FXMDVECTOR yuv) noexcept
{
    static const XMDVECTORF64 Scale1 = { { { 0.0, -0.1891, 2.1620, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { 1.1989, -0.4645, 0.0, 0.0 } } };

    XMDMATRIX M(g_XMDOne, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVector3Transform(yuv, M);

    return XMDVectorSelect(yuv, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorRGBToXYZ(FXMDVECTOR rgb) noexcept
{
    static const XMDVECTORF64 Scale0 = { { { 0.4887180, 0.1762044, 0.0000000, 0.0 } } };
    static const XMDVECTORF64 Scale1 = { { { 0.3106803, 0.8129847, 0.0102048, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { 0.2006017, 0.0108109, 0.9897952, 0.0 } } };
    static const XMDVECTORF64 Scale  = { { { 1. / 0.17697, 1. / 0.17697, 1. / 0.17697, 0.0 } } };

    XMDMATRIX M(Scale0, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVectorMultiply(XMDVector3Transform(rgb, M), Scale);

    return XMDVectorSelect(rgb, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorXYZToRGB(FXMDVECTOR xyz) noexcept
{
    static const XMDVECTORF64 Scale0 = { { { 2.3706743, -0.5138850, 0.0052982, 0.0 } } };
    static const XMDVECTORF64 Scale1 = { { { -0.9000405, 1.4253036, -0.0146949, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { -0.4706338, 0.0885814, 1.0093968, 0.0 } } };
    static const XMDVECTORF64 Scale  = { { { 0.17697, 0.17697, 0.17697, 0.0 } } };

    XMDMATRIX M(Scale0, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVector3Transform(XMDVectorMultiply(xyz, Scale), M);

    return XMDVectorSelect(xyz, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

namespace MathInternal
{
    inline XMDVECTOR XM_CALLCONV XMDPowRGB(FXMDVECTOR V, FXMDVECTOR Exponent) noexcept
    {
#if defined(_XM_DOUBLE_SVML_INTRINSICS_)
        return XMDVectorPow(V, Exponent);
#else
        // Alpha is restored by the caller; only RGB requires a scalar pow call.
        return XMDVectorSet(pow(XMDVectorGetX(V), XMDVectorGetX(Exponent)),
            pow(XMDVectorGetY(V), XMDVectorGetY(Exponent)),
            pow(XMDVectorGetZ(V), XMDVectorGetZ(Exponent)),
            1.0);
#endif
    }

} // namespace MathInternal

inline XMDVECTOR XM_CALLCONV XMDColorXYZToSRGB(FXMDVECTOR xyz) noexcept
{
    static const XMDVECTORF64 Scale0 = { { { 3.2406, -0.9689, 0.0557, 0.0 } } };
    static const XMDVECTORF64 Scale1 = { { { -1.5372, 1.8758, -0.2040, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { -0.4986, 0.0415, 1.0570, 0.0 } } };
    static const XMDVECTORF64 Cutoff = { { { 0.0031308, 0.0031308, 0.0031308, 0.0 } } };
    static const XMDVECTORF64 Exp    = { { { 1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4, 1.0 } } };

    XMDMATRIX M(Scale0, Scale1, Scale2, g_XMDZero);
    XMDVECTOR lclr = XMDVector3Transform(xyz, M);

    XMDVECTOR sel = XMDVectorGreater(lclr, Cutoff);

    // clr = 12.92 * lclr for lclr <= 0.0031308
    XMDVECTOR smallC = XMDVectorMultiply(lclr, g_XMDsrgbScale);

    if (!XMDVector3NotEqualInt(sel, XMDVectorZero()))
        return XMDVectorSelect(xyz, smallC, g_XMDSelect1110);

    // clr = (1+a)*pow(lclr, 1/2.4) - a for lclr > 0.0031308 (where a = 0.055)
    XMDVECTOR largeC = XMDVectorSubtract(XMDVectorMultiply(g_XMDsrgbA1, MathInternal::XMDPowRGB(lclr, Exp)), g_XMDsrgbA);

    XMDVECTOR clr = XMDVectorSelect(smallC, largeC, sel);

    return XMDVectorSelect(xyz, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorSRGBToXYZ(FXMDVECTOR srgb) noexcept
{
    static const XMDVECTORF64 Scale0 = { { { 0.4124, 0.2126, 0.0193, 0.0 } } };
    static const XMDVECTORF64 Scale1 = { { { 0.3576, 0.7152, 0.1192, 0.0 } } };
    static const XMDVECTORF64 Scale2 = { { { 0.1805, 0.0722, 0.9505, 0.0 } } };
    static const XMDVECTORF64 Cutoff = { { { 0.04045, 0.04045, 0.04045, 0.0 } } };
    static const XMDVECTORF64 Exp    = { { { 2.4, 2.4, 2.4, 1.0 } } };

    XMDVECTOR sel = XMDVectorGreater(srgb, Cutoff);

    // lclr = clr / 12.92
    XMDVECTOR smallC = XMDVectorDivide(srgb, g_XMDsrgbScale);

    XMDVECTOR lclr = smallC;
    if (XMDVector3NotEqualInt(sel, XMDVectorZero()))
    {
        // lclr = pow( (clr + a) / (1+a), 2.4 )
        XMDVECTOR largeC = MathInternal::XMDPowRGB(XMDVectorDivide(XMDVectorAdd(srgb, g_XMDsrgbA), g_XMDsrgbA1), Exp);
        lclr             = XMDVectorSelect(smallC, largeC, sel);
    }

    XMDMATRIX M(Scale0, Scale1, Scale2, g_XMDZero);
    XMDVECTOR clr = XMDVector3Transform(lclr, M);

    return XMDVectorSelect(srgb, clr, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorRGBToSRGB(FXMDVECTOR rgb) noexcept
{
    static const XMDVECTORF64 Cutoff   = { { { 0.0031308, 0.0031308, 0.0031308, 1.0 } } };
    static const XMDVECTORF64 Linear   = { { { 12.92, 12.92, 12.92, 1.0 } } };
    static const XMDVECTORF64 Scale    = { { { 1.055, 1.055, 1.055, 1.0 } } };
    static const XMDVECTORF64 Bias     = { { { 0.055, 0.055, 0.055, 0.0 } } };
    static const XMDVECTORF64 InvGamma = { { { 1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4, 1.0 } } };

    XMDVECTOR V      = XMDVectorSaturate(rgb);
    XMDVECTOR V0     = XMDVectorMultiply(V, Linear);
    XMDVECTOR select = XMDVectorLess(V, Cutoff);
    if (XMDVector3EqualInt(select, XMDVectorTrueInt()))
        return XMDVectorSelect(rgb, V0, g_XMDSelect1110);
    XMDVECTOR V1 = XMDVectorSubtract(XMDVectorMultiply(Scale, MathInternal::XMDPowRGB(V, InvGamma)), Bias);
    V            = XMDVectorSelect(V1, V0, select);
    return XMDVectorSelect(rgb, V, g_XMDSelect1110);
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDColorSRGBToRGB(FXMDVECTOR srgb) noexcept
{
    static const XMDVECTORF64 Cutoff  = { { { 0.04045, 0.04045, 0.04045, 1.0 } } };
    static const XMDVECTORF64 ILinear = { { { 1.0 / 12.92, 1.0 / 12.92, 1.0 / 12.92, 1.0 } } };
    static const XMDVECTORF64 Scale   = { { { 1.0 / 1.055, 1.0 / 1.055, 1.0 / 1.055, 1.0 } } };
    static const XMDVECTORF64 Bias    = { { { 0.055, 0.055, 0.055, 0.0 } } };
    static const XMDVECTORF64 Gamma   = { { { 2.4, 2.4, 2.4, 1.0 } } };

    XMDVECTOR V      = XMDVectorSaturate(srgb);
    XMDVECTOR V0     = XMDVectorMultiply(V, ILinear);
    XMDVECTOR select = XMDVectorGreater(V, Cutoff);
    if (!XMDVector3NotEqualInt(select, XMDVectorZero()))
        return XMDVectorSelect(srgb, V0, g_XMDSelect1110);
    XMDVECTOR V1 = MathInternal::XMDPowRGB(XMDVectorMultiply(XMDVectorAdd(V, Bias), Scale), Gamma);
    V            = XMDVectorSelect(V0, V1, select);
    return XMDVectorSelect(srgb, V, g_XMDSelect1110);
}

/****************************************************************************
 *
 * Miscellaneous
 *
 ****************************************************************************/

//------------------------------------------------------------------------------

inline bool XMDVerifyCPUSupport() noexcept
{
#if defined(__wasm__)
    // The WebAssembly runtime validates required features before execution.
    return true;
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
#if defined(_MSC_VER)
    int cpuInfo[4] = { 0, 0, 0, 0 };
    __cpuid(cpuInfo, 0);
    const int maxLeaf = cpuInfo[0];
    if (maxLeaf < 1)
    {
        return false;
    }

    __cpuidex(cpuInfo, 1, 0);
    int requiredFeatures = (1 << 28) | (1 << 27); // AVX and OSXSAVE
#if defined(_XM_DOUBLE_FMA3_INTRINSICS_)
    requiredFeatures |= 1 << 12;
#endif
#if defined(_XM_F16C_INTRINSICS_)
    requiredFeatures |= 1 << 29;
#endif
    if ((cpuInfo[2] & requiredFeatures) != requiredFeatures)
    {
        return false;
    }
    // Ensure the OS preserves the YMM register state
    if ((_xgetbv(0) & 0x6) != 0x6)
    {
        return false;
    }

#if defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    // Check for AVX2
    if (maxLeaf < 7)
    {
        return false;
    }
    __cpuidex(cpuInfo, 7, 0);
    if ((cpuInfo[1] & (1 << 5)) == 0)
    {
        return false;
    }
#endif
    return true;
#elif (defined(__clang__) || defined(__GNUC__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx"))
    {
        return false;
    }
#if defined(_XM_DOUBLE_FMA3_INTRINSICS_)
    if (!__builtin_cpu_supports("fma"))
    {
        return false;
    }
#endif
#if defined(_XM_F16C_INTRINSICS_)
    if (!__builtin_cpu_supports("f16c"))
    {
        return false;
    }
#endif
#if defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    if (!__builtin_cpu_supports("avx2"))
    {
        return false;
    }
#endif
    return true;
#else
    return false;
#endif
#else
    return true;
#endif
}

//------------------------------------------------------------------------------

inline XMDVECTOR XM_CALLCONV XMDFresnelTerm(FXMDVECTOR CosIncidentAngle, FXMDVECTOR RefractionIndex) noexcept
{
    assert(!XMDVector4IsInfinite(CosIncidentAngle));

    // Result = 0.5 * (g - c)^2 / (g + c)^2 * ((c * (g + c) - 1)^2 / (c * (g - c) + 1)^2 + 1) where
    // c = CosIncidentAngle
    // g = sqrt(c^2 + RefractionIndex^2 - 1)

    XMDVECTOR G = XMDVectorMultiplyAdd(RefractionIndex, RefractionIndex, g_XMDNegativeOne.v);
    G           = XMDVectorMultiplyAdd(CosIncidentAngle, CosIncidentAngle, G);
    G           = XMDVectorAbs(G);
    G           = XMDVectorSqrt(G);

    XMDVECTOR S = XMDVectorAdd(G, CosIncidentAngle);
    XMDVECTOR D = XMDVectorSubtract(G, CosIncidentAngle);

    XMDVECTOR V0 = XMDVectorMultiply(D, D);
    XMDVECTOR V1 = XMDVectorMultiply(S, S);
    V0           = XMDVectorMultiply(g_XMDOneHalf.v, V0);
    V0           = XMDVectorDivide(V0, V1);

    XMDVECTOR V2 = XMDVectorMultiplyAdd(CosIncidentAngle, S, g_XMDNegativeOne.v);
    XMDVECTOR V3 = XMDVectorMultiplyAdd(CosIncidentAngle, D, g_XMDOne.v);
    V2           = XMDVectorMultiply(V2, V2);
    V3           = XMDVectorMultiply(V3, V3);
    V2           = XMDVectorDivide(V2, V3);
    V2           = XMDVectorAdd(V2, g_XMDOne.v);

    XMDVECTOR Result = XMDVectorMultiply(V0, V2);

    Result = XMDVectorSaturate(Result);

    return Result;
}

//------------------------------------------------------------------------------

inline bool XMDScalarNearEqual(double S1, double S2, double Epsilon) noexcept
{
    double Delta = S1 - S2;
    return (fabs(Delta) <= Epsilon);
}

//------------------------------------------------------------------------------
// Modulo the range of the given angle such that -XMD_PI <= Angle < XMD_PI

inline double XMDScalarModAngle(double Angle) noexcept
{
    if (fabs(Angle) < XMD_PI)
        return Angle;

    double Result = remainder(Angle, XMD_2PI);
    if (Result >= XMD_PI)
        Result -= XMD_2PI;
    return Result;
}

//------------------------------------------------------------------------------

inline double XMDScalarSin(double Value) noexcept
{
#if defined(_M_IX86)
    double         r;
    const unsigned quadrant = MathInternal::ReduceTrigArgument(Value, r);
    const double   result   = (quadrant & 1) ? cos(r) : sin(r);
    return (quadrant & 2) ? -result : result;
#else
    return sin(Value);
#endif
}

//------------------------------------------------------------------------------

inline double XMDScalarSinEst(double Value) noexcept
{
    // Est variants defer to the full double-precision implementation
    return XMDScalarSin(Value);
}

//------------------------------------------------------------------------------

inline double XMDScalarCos(double Value) noexcept
{
#if defined(_M_IX86)
    double         r;
    const unsigned quadrant = MathInternal::ReduceTrigArgument(Value, r) + 1;
    const double   result   = (quadrant & 1) ? cos(r) : sin(r);
    return (quadrant & 2) ? -result : result;
#else
    return cos(Value);
#endif
}

//------------------------------------------------------------------------------

inline double XMDScalarCosEst(double Value) noexcept
{
    // Est variants defer to the full double-precision implementation
    return XMDScalarCos(Value);
}

//------------------------------------------------------------------------------

_Use_decl_annotations_ inline void XMDScalarSinCos(double* pSin, double* pCos, double Value) noexcept
{
    assert(pSin);
    assert(pCos);
#if defined(_M_IX86)
    double         r;
    const unsigned quadrant = MathInternal::ReduceTrigArgument(Value, r);
    const double   s = sin(r), c = cos(r);
    const double   sine   = (quadrant & 1) ? c : s;
    const double   cosine = (quadrant & 1) ? s : c;
    *pSin                 = (quadrant & 2) ? -sine : sine;
    *pCos                 = ((quadrant + 1) & 2) ? -cosine : cosine;
#else
    *pSin = sin(Value);
    *pCos = cos(Value);
#endif
}

//------------------------------------------------------------------------------

_Use_decl_annotations_ inline void XMDScalarSinCosEst(double* pSin, double* pCos, double Value) noexcept
{
    // Est variants defer to the full double-precision implementation
    XMDScalarSinCos(pSin, pCos, Value);
}

//------------------------------------------------------------------------------

inline double XMDScalarASin(double Value) noexcept
{
    // Clamp input to [-1,1].
    if (Value > 1.0)
    {
        Value = 1.0;
    }
    else if (Value < -1.0)
    {
        Value = -1.0;
    }
    return asin(Value);
}

//------------------------------------------------------------------------------

inline double XMDScalarASinEst(double Value) noexcept
{
    // Est variants defer to the full double-precision implementation
    return XMDScalarASin(Value);
}

//------------------------------------------------------------------------------

inline double XMDScalarACos(double Value) noexcept
{
    // Clamp input to [-1,1].
    if (Value > 1.0)
    {
        Value = 1.0;
    }
    else if (Value < -1.0)
    {
        Value = -1.0;
    }
    return acos(Value);
}

//------------------------------------------------------------------------------

inline double XMDScalarACosEst(double Value) noexcept
{
    // Est variants defer to the full double-precision implementation
    return XMDScalarACos(Value);
}
