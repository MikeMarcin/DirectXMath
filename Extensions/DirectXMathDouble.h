//-------------------------------------------------------------------------------------
// DirectXMathDouble.h -- Double-precision extension for SIMD C++ Math library
//
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
//
// https://go.microsoft.com/fwlink/?LinkID=615560
//-------------------------------------------------------------------------------------

#pragma once

#ifndef __cplusplus
#error DirectX Math requires C++
#endif

#include <DirectXMath.h>
#include <string.h>

// Double backends follow DirectXMath's architecture selection. Defining
// _XM_DOUBLE_NO_INTRINSICS_ selects scalar doubles without changing float SIMD.
#if !defined(_XM_DOUBLE_NO_INTRINSICS_)
#if defined(_XM_ARM_NEON_INTRINSICS_) && !defined(_XM_NO_INTRINSICS_) \
    && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(_M_HYBRID_X86_ARM64))
#define _XM_DOUBLE_ARM_NEON_INTRINSICS_
#endif
#if defined(_XM_AVX2_INTRINSICS_) && !defined(_XM_NO_INTRINSICS_)
#define _XM_DOUBLE_AVX2_INTRINSICS_
#endif
#if defined(_XM_FMA3_INTRINSICS_) && !defined(_XM_NO_INTRINSICS_)
#define _XM_DOUBLE_FMA3_INTRINSICS_
#endif
#if defined(_XM_AVX_INTRINSICS_) && !defined(_XM_NO_INTRINSICS_)
#define _XM_DOUBLE_AVX_INTRINSICS_
#endif
#if defined(_XM_WASM_SIMD_INTRINSICS_)
#define _XM_DOUBLE_WASM_SIMD_INTRINSICS_
#endif
#if !defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) && !defined(_XM_DOUBLE_AVX_INTRINSICS_) && !defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
#define _XM_DOUBLE_NO_INTRINSICS_
#endif
#endif

// Follow the float overload opt-out. GCC and Clang also disable overloads
// for their built-in AVX vector type.
#if !defined(_XM_DOUBLE_NO_XMDVECTOR_OVERLOADS_) \
    && (defined(_XM_NO_XMVECTOR_OVERLOADS_) || ((defined(__clang__) || defined(__GNUC__)) && defined(_XM_DOUBLE_AVX_INTRINSICS_)))
#define _XM_DOUBLE_NO_XMDVECTOR_OVERLOADS_
#endif

#if defined(_XM_DOUBLE_AVX_INTRINSICS_) && defined(_XM_SVML_INTRINSICS_)
#define _XM_DOUBLE_SVML_INTRINSICS_
#endif
#if defined(_XM_DOUBLE_SVML_INTRINSICS_) && !defined(_XM_DOUBLE_AVX_INTRINSICS_)
#error _XM_DOUBLE_SVML_INTRINSICS_ requires AVX.
#endif

/****************************************************************************
 *
 * Conditional intrinsics
 *
 ****************************************************************************/

#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
#if defined(_XM_DOUBLE_FMA3_INTRINSICS_)
#define XM256_FMADD_PD(a, b, c) _mm256_fmadd_pd((a), (b), (c))
#define XM256_FNMADD_PD(a, b, c) _mm256_fnmadd_pd((a), (b), (c))
#else
#define XM256_FMADD_PD(a, b, c) _mm256_add_pd(_mm256_mul_pd((a), (b)), (c))
#define XM256_FNMADD_PD(a, b, c) _mm256_sub_pd((c), _mm256_mul_pd((a), (b)))
#endif
#endif
namespace DirectX
{
    /****************************************************************************
     *
     * Constant definitions
     *
     ****************************************************************************/

    constexpr double XMD_PI      = 3.141592653589793238462643383279502884;
    constexpr double XMD_2PI     = 6.283185307179586476925286766559005768;
    constexpr double XMD_1DIVPI  = 0.318309886183790671537767526745028724;
    constexpr double XMD_1DIV2PI = 0.159154943091895335768883763372514362;
    constexpr double XMD_PIDIV2  = 1.570796326794896619231321691639751442;
    constexpr double XMD_PIDIV4  = 0.785398163397448309615660845819875721;

    constexpr uint64_t XMD_SELECT_0 = 0x0000000000000000ULL;
    constexpr uint64_t XMD_SELECT_1 = 0xFFFFFFFFFFFFFFFFULL;

    /****************************************************************************
     *
     * Macros
     *
     ****************************************************************************/

    // Unit conversion

    constexpr double XMDConvertToRadians(double dDegrees) noexcept
    {
        return dDegrees * (XMD_PI / 180.0);
    }
    constexpr double XMDConvertToDegrees(double dRadians) noexcept
    {
        return dRadians * (180.0 / XMD_PI);
    }

    /****************************************************************************
     *
     * Data types
     *
     ****************************************************************************/

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4068 4201 4365 4324 4820)
    // C4068: ignore unknown pragmas
    // C4201: nonstandard extension used : nameless struct/union
    // C4365: Off by default noise
    // C4324/4820: padding warnings
#endif

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 25000, "FXMDVECTOR is 32 bytes")
#endif

//------------------------------------------------------------------------------
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
    struct __vector4d
    {
        union
        {
            double   vector4_f64[4];
            uint64_t vector4_u64[4];
        };
    };
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
    struct __vector4d
    {
        float64x2_t val[2];
    };
#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    struct __vector4d
    {
        v128_t val[2];
    };
#endif

    //------------------------------------------------------------------------------
    // Vector intrinsic: Four 64 bit floating point components mapped to one or
    // more hardware vector registers
#if defined(_XM_DOUBLE_AVX_INTRINSICS_) && !defined(_XM_DOUBLE_NO_INTRINSICS_)
    using XMDVECTOR = __m256d;
#else
    using XMDVECTOR = __vector4d;
#endif

    // Fix-up for (1st-3rd) XMDVECTOR parameters that are pass-in-register for 32-bit x86 AVX, AArch64 NEON, and vector call; by reference
    // otherwise
#if (defined(_M_IX86) || defined(_M_ARM) || defined(_M_ARM64) || _XM_VECTORCALL_ || __i386__ || __arm__ || __aarch64__) \
    && !defined(_XM_DOUBLE_NO_INTRINSICS_)
    typedef const XMDVECTOR FXMDVECTOR;
#else
    typedef const XMDVECTOR& FXMDVECTOR;
#endif

    // Fix-up for (4th) XMDVECTOR parameter to pass in-register for AArch64 NEON and vector call; by reference otherwise
#if (defined(_M_ARM) || defined(_M_ARM64) || defined(_M_HYBRID_X86_ARM64) || defined(_M_ARM64EC) || _XM_VECTORCALL_ || __arm__ \
     || __aarch64__)                                                                                                           \
    && !defined(_XM_DOUBLE_NO_INTRINSICS_)
    typedef const XMDVECTOR GXMDVECTOR;
#else
    typedef const XMDVECTOR& GXMDVECTOR;
#endif

    // Fix-up for (5th & 6th) XMDVECTOR parameters to pass in-register for AVX vector call; by reference otherwise
#if _XM_VECTORCALL_ && defined(_XM_DOUBLE_AVX_INTRINSICS_)
    typedef const XMDVECTOR HXMDVECTOR;
#else
    typedef const XMDVECTOR& HXMDVECTOR;
#endif

    // Fix-up for (7th+) XMDVECTOR parameters to pass by reference
    typedef const XMDVECTOR& CXMDVECTOR;

    //------------------------------------------------------------------------------
    // Conversion types for constants
    XM_ALIGNED_STRUCT(32) XMDVECTORF64
    {
        union
        {
            double    f[4];
            XMDVECTOR v;
        };

        inline operator XMDVECTOR() const noexcept
        {
            return v;
        }
        inline operator const double*() const noexcept
        {
            return f;
        }
#ifdef _XM_DOUBLE_NO_INTRINSICS_
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
        inline operator __m256i() const noexcept
        {
            return _mm256_castpd_si256(v);
        }
        inline operator __m256() const noexcept
        {
            return _mm256_castpd_ps(v);
        }
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) && (defined(__GNUC__) || defined(_ARM64_DISTINCT_NEON_TYPES))
        inline operator int64x2x2_t() const noexcept
        {
            return { vreinterpretq_s64_f64(v.val[0]), vreinterpretq_s64_f64(v.val[1]) };
        }
        inline operator uint64x2x2_t() const noexcept
        {
            return { vreinterpretq_u64_f64(v.val[0]), vreinterpretq_u64_f64(v.val[1]) };
        }
#endif
    };

    XM_ALIGNED_STRUCT(32) XMDVECTORI64
    {
        union
        {
            int64_t   i[4];
            XMDVECTOR v;
        };

        inline operator XMDVECTOR() const noexcept
        {
            return v;
        }
#ifdef _XM_DOUBLE_NO_INTRINSICS_
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
        inline operator __m256i() const noexcept
        {
            return _mm256_castpd_si256(v);
        }
        inline operator __m256() const noexcept
        {
            return _mm256_castpd_ps(v);
        }
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) && (defined(__GNUC__) || defined(_ARM64_DISTINCT_NEON_TYPES))
        inline operator int64x2x2_t() const noexcept
        {
            return { vreinterpretq_s64_f64(v.val[0]), vreinterpretq_s64_f64(v.val[1]) };
        }
        inline operator uint64x2x2_t() const noexcept
        {
            return { vreinterpretq_u64_f64(v.val[0]), vreinterpretq_u64_f64(v.val[1]) };
        }
#endif
    };

    XM_ALIGNED_STRUCT(32) XMDVECTORU64
    {
        union
        {
            uint64_t  u[4];
            XMDVECTOR v;
        };

        inline operator XMDVECTOR() const noexcept
        {
            return v;
        }
#ifdef _XM_DOUBLE_NO_INTRINSICS_
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
        inline operator __m256i() const noexcept
        {
            return _mm256_castpd_si256(v);
        }
        inline operator __m256() const noexcept
        {
            return _mm256_castpd_ps(v);
        }
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) && (defined(__GNUC__) || defined(_ARM64_DISTINCT_NEON_TYPES))
        inline operator int64x2x2_t() const noexcept
        {
            return { vreinterpretq_s64_f64(v.val[0]), vreinterpretq_s64_f64(v.val[1]) };
        }
        inline operator uint64x2x2_t() const noexcept
        {
            return { vreinterpretq_u64_f64(v.val[0]), vreinterpretq_u64_f64(v.val[1]) };
        }
#endif
    };

    //------------------------------------------------------------------------------
    // Vector operators

#ifndef _XM_DOUBLE_NO_XMDVECTOR_OVERLOADS_
    XMDVECTOR XM_CALLCONV operator+(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV operator-(FXMDVECTOR V) noexcept;

    XMDVECTOR& XM_CALLCONV operator+=(XMDVECTOR& V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR& XM_CALLCONV operator-=(XMDVECTOR& V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR& XM_CALLCONV operator*=(XMDVECTOR& V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR& XM_CALLCONV operator/=(XMDVECTOR& V1, FXMDVECTOR V2) noexcept;

    XMDVECTOR& operator*=(XMDVECTOR& V, double S) noexcept;
    XMDVECTOR& operator/=(XMDVECTOR& V, double S) noexcept;

    XMDVECTOR XM_CALLCONV operator+(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV operator-(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV operator*(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV operator/(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV operator*(FXMDVECTOR V, double S) noexcept;
    XMDVECTOR XM_CALLCONV operator*(double S, FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV operator/(FXMDVECTOR V, double S) noexcept;
#endif /* !_XM_DOUBLE_NO_XMDVECTOR_OVERLOADS_ */

    //------------------------------------------------------------------------------
    // Matrix type: Sixteen 64 bit floating point components aligned for the
    // active XMDVECTOR representation and mapped to four XMDVECTOR rows

    struct XMDMATRIX;

    // Fix-up for (1st) XMDMATRIX parameter to pass in-register for AVX vector call; by reference otherwise
#if _XM_VECTORCALL_ && defined(_XM_DOUBLE_AVX_INTRINSICS_)
    typedef const XMDMATRIX FXMDMATRIX;
#else
    typedef const XMDMATRIX& FXMDMATRIX;
#endif

    // Fix-up for (2nd+) XMDMATRIX parameters to pass by reference
    typedef const XMDMATRIX& CXMDMATRIX;

#ifdef _XM_DOUBLE_NO_INTRINSICS_
    struct XMDMATRIX
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
    XM_ALIGNED_STRUCT(16) XMDMATRIX
#else
    XM_ALIGNED_STRUCT(32) XMDMATRIX
#endif
    {
#ifdef _XM_DOUBLE_NO_INTRINSICS_
        union
        {
            XMDVECTOR r[4];
            struct
            {
                double _11, _12, _13, _14;
                double _21, _22, _23, _24;
                double _31, _32, _33, _34;
                double _41, _42, _43, _44;
            };
            double m[4][4];
        };
#else
        XMDVECTOR r[4];
#endif

        XMDMATRIX() = default;

        XMDMATRIX(const XMDMATRIX&) = default;

#if defined(_MSC_VER) && (_MSC_FULL_VER < 191426431)
        XMDMATRIX& operator=(const XMDMATRIX& M) noexcept
        {
            r[0] = M.r[0];
            r[1] = M.r[1];
            r[2] = M.r[2];
            r[3] = M.r[3];
            return *this;
        }
#else
        XMDMATRIX& operator=(const XMDMATRIX&) = default;

        XMDMATRIX(XMDMATRIX&&)            = default;
        XMDMATRIX& operator=(XMDMATRIX&&) = default;
#endif

        constexpr XMDMATRIX(FXMDVECTOR R0, FXMDVECTOR R1, FXMDVECTOR R2, CXMDVECTOR R3) noexcept
            : r{ R0, R1, R2, R3 }
        {}
        XMDMATRIX(double m00,
            double       m01,
            double       m02,
            double       m03,
            double       m10,
            double       m11,
            double       m12,
            double       m13,
            double       m20,
            double       m21,
            double       m22,
            double       m23,
            double       m30,
            double       m31,
            double       m32,
            double       m33) noexcept;
        explicit XMDMATRIX(_In_reads_(16) const double* pArray) noexcept;

#ifdef _XM_DOUBLE_NO_INTRINSICS_
        double operator()(size_t Row, size_t Column) const noexcept
        {
            return m[Row][Column];
        }
        double& operator()(size_t Row, size_t Column) noexcept
        {
            return m[Row][Column];
        }
#endif

        XMDMATRIX operator+() const noexcept
        {
            return *this;
        }
        XMDMATRIX operator-() const noexcept;

        XMDMATRIX& XM_CALLCONV operator+=(FXMDMATRIX M) noexcept;
        XMDMATRIX& XM_CALLCONV operator-=(FXMDMATRIX M) noexcept;
        XMDMATRIX& XM_CALLCONV operator*=(FXMDMATRIX M) noexcept;
        XMDMATRIX&             operator*=(double S) noexcept;
        XMDMATRIX&             operator/=(double S) noexcept;

        XMDMATRIX XM_CALLCONV operator+(FXMDMATRIX M) const noexcept;
        XMDMATRIX XM_CALLCONV operator-(FXMDMATRIX M) const noexcept;
        XMDMATRIX XM_CALLCONV operator*(FXMDMATRIX M) const noexcept;
        XMDMATRIX             operator*(double S) const noexcept;
        XMDMATRIX             operator/(double S) const noexcept;

        friend XMDMATRIX XM_CALLCONV operator*(double S, FXMDMATRIX M) noexcept;
    };

    //------------------------------------------------------------------------------
    // 2D Vector; 64 bit floating point components
    struct XMDOUBLE2
    {
        double x;
        double y;

        XMDOUBLE2() = default;

        XMDOUBLE2(const XMDOUBLE2&)            = default;
        XMDOUBLE2& operator=(const XMDOUBLE2&) = default;

        XMDOUBLE2(XMDOUBLE2&&)            = default;
        XMDOUBLE2& operator=(XMDOUBLE2&&) = default;

        constexpr XMDOUBLE2(double _x, double _y) noexcept
            : x(_x),
              y(_y)
        {}
        explicit XMDOUBLE2(_In_reads_(2) const double* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMDOUBLE2&) const  = default;
        auto operator<=>(const XMDOUBLE2&) const = default;
#endif
    };

    // 2D Vector; 64 bit floating point components aligned on a 32 byte boundary
    XM_ALIGNED_STRUCT(32) XMDOUBLE2A : public XMDOUBLE2
    {
        using XMDOUBLE2::XMDOUBLE2;
    };

    //------------------------------------------------------------------------------
    // 2D Vector; 64 bit signed integer components
    struct XMLONGLONG2
    {
        int64_t x;
        int64_t y;

        XMLONGLONG2() = default;

        XMLONGLONG2(const XMLONGLONG2&)            = default;
        XMLONGLONG2& operator=(const XMLONGLONG2&) = default;

        XMLONGLONG2(XMLONGLONG2&&)            = default;
        XMLONGLONG2& operator=(XMLONGLONG2&&) = default;

        constexpr XMLONGLONG2(int64_t _x, int64_t _y) noexcept
            : x(_x),
              y(_y)
        {}
        explicit XMLONGLONG2(_In_reads_(2) const int64_t* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMLONGLONG2&) const  = default;
        auto operator<=>(const XMLONGLONG2&) const = default;
#endif
    };

    // 2D Vector; 64 bit unsigned integer components
    struct XMULONGLONG2
    {
        uint64_t x;
        uint64_t y;

        XMULONGLONG2() = default;

        XMULONGLONG2(const XMULONGLONG2&)            = default;
        XMULONGLONG2& operator=(const XMULONGLONG2&) = default;

        XMULONGLONG2(XMULONGLONG2&&)            = default;
        XMULONGLONG2& operator=(XMULONGLONG2&&) = default;

        constexpr XMULONGLONG2(uint64_t _x, uint64_t _y) noexcept
            : x(_x),
              y(_y)
        {}
        explicit XMULONGLONG2(_In_reads_(2) const uint64_t* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMULONGLONG2&) const  = default;
        auto operator<=>(const XMULONGLONG2&) const = default;
#endif
    };

    //------------------------------------------------------------------------------
    // 3D Vector; 64 bit floating point components
    struct XMDOUBLE3
    {
        double x;
        double y;
        double z;

        XMDOUBLE3() = default;

        XMDOUBLE3(const XMDOUBLE3&)            = default;
        XMDOUBLE3& operator=(const XMDOUBLE3&) = default;

        XMDOUBLE3(XMDOUBLE3&&)            = default;
        XMDOUBLE3& operator=(XMDOUBLE3&&) = default;

        constexpr XMDOUBLE3(double _x, double _y, double _z) noexcept
            : x(_x),
              y(_y),
              z(_z)
        {}
        explicit XMDOUBLE3(_In_reads_(3) const double* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1]),
              z(pArray[2])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMDOUBLE3&) const  = default;
        auto operator<=>(const XMDOUBLE3&) const = default;
#endif
    };

    // 3D Vector; 64 bit floating point components aligned on a 32 byte boundary
    XM_ALIGNED_STRUCT(32) XMDOUBLE3A : public XMDOUBLE3
    {
        using XMDOUBLE3::XMDOUBLE3;
    };

    //------------------------------------------------------------------------------
    // 3D Vector; 64 bit signed integer components
    struct XMLONGLONG3
    {
        int64_t x;
        int64_t y;
        int64_t z;

        XMLONGLONG3() = default;

        XMLONGLONG3(const XMLONGLONG3&)            = default;
        XMLONGLONG3& operator=(const XMLONGLONG3&) = default;

        XMLONGLONG3(XMLONGLONG3&&)            = default;
        XMLONGLONG3& operator=(XMLONGLONG3&&) = default;

        constexpr XMLONGLONG3(int64_t _x, int64_t _y, int64_t _z) noexcept
            : x(_x),
              y(_y),
              z(_z)
        {}
        explicit XMLONGLONG3(_In_reads_(3) const int64_t* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1]),
              z(pArray[2])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMLONGLONG3&) const  = default;
        auto operator<=>(const XMLONGLONG3&) const = default;
#endif
    };

    // 3D Vector; 64 bit unsigned integer components
    struct XMULONGLONG3
    {
        uint64_t x;
        uint64_t y;
        uint64_t z;

        XMULONGLONG3() = default;

        XMULONGLONG3(const XMULONGLONG3&)            = default;
        XMULONGLONG3& operator=(const XMULONGLONG3&) = default;

        XMULONGLONG3(XMULONGLONG3&&)            = default;
        XMULONGLONG3& operator=(XMULONGLONG3&&) = default;

        constexpr XMULONGLONG3(uint64_t _x, uint64_t _y, uint64_t _z) noexcept
            : x(_x),
              y(_y),
              z(_z)
        {}
        explicit XMULONGLONG3(_In_reads_(3) const uint64_t* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1]),
              z(pArray[2])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMULONGLONG3&) const  = default;
        auto operator<=>(const XMULONGLONG3&) const = default;
#endif
    };

    //------------------------------------------------------------------------------
    // 4D Vector; 64 bit floating point components
    struct XMDOUBLE4
    {
        double x;
        double y;
        double z;
        double w;

        XMDOUBLE4() = default;

        XMDOUBLE4(const XMDOUBLE4&)            = default;
        XMDOUBLE4& operator=(const XMDOUBLE4&) = default;

        XMDOUBLE4(XMDOUBLE4&&)            = default;
        XMDOUBLE4& operator=(XMDOUBLE4&&) = default;

        constexpr XMDOUBLE4(double _x, double _y, double _z, double _w) noexcept
            : x(_x),
              y(_y),
              z(_z),
              w(_w)
        {}
        explicit XMDOUBLE4(_In_reads_(4) const double* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1]),
              z(pArray[2]),
              w(pArray[3])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMDOUBLE4&) const  = default;
        auto operator<=>(const XMDOUBLE4&) const = default;
#endif
    };

    // 4D Vector; 64 bit floating point components aligned on a 32 byte boundary
    XM_ALIGNED_STRUCT(32) XMDOUBLE4A : public XMDOUBLE4
    {
        using XMDOUBLE4::XMDOUBLE4;
    };

    //------------------------------------------------------------------------------
    // 4D Vector; 64 bit signed integer components
    struct XMLONGLONG4
    {
        int64_t x;
        int64_t y;
        int64_t z;
        int64_t w;

        XMLONGLONG4() = default;

        XMLONGLONG4(const XMLONGLONG4&)            = default;
        XMLONGLONG4& operator=(const XMLONGLONG4&) = default;

        XMLONGLONG4(XMLONGLONG4&&)            = default;
        XMLONGLONG4& operator=(XMLONGLONG4&&) = default;

        constexpr XMLONGLONG4(int64_t _x, int64_t _y, int64_t _z, int64_t _w) noexcept
            : x(_x),
              y(_y),
              z(_z),
              w(_w)
        {}
        explicit XMLONGLONG4(_In_reads_(4) const int64_t* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1]),
              z(pArray[2]),
              w(pArray[3])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMLONGLONG4&) const  = default;
        auto operator<=>(const XMLONGLONG4&) const = default;
#endif
    };

    // 4D Vector; 64 bit unsigned integer components
    struct XMULONGLONG4
    {
        uint64_t x;
        uint64_t y;
        uint64_t z;
        uint64_t w;

        XMULONGLONG4() = default;

        XMULONGLONG4(const XMULONGLONG4&)            = default;
        XMULONGLONG4& operator=(const XMULONGLONG4&) = default;

        XMULONGLONG4(XMULONGLONG4&&)            = default;
        XMULONGLONG4& operator=(XMULONGLONG4&&) = default;

        constexpr XMULONGLONG4(uint64_t _x, uint64_t _y, uint64_t _z, uint64_t _w) noexcept
            : x(_x),
              y(_y),
              z(_z),
              w(_w)
        {}
        explicit XMULONGLONG4(_In_reads_(4) const uint64_t* pArray) noexcept
            : x(pArray[0]),
              y(pArray[1]),
              z(pArray[2]),
              w(pArray[3])
        {}

#if (__cplusplus >= 202002L)
        bool operator==(const XMULONGLONG4&) const  = default;
        auto operator<=>(const XMULONGLONG4&) const = default;
#endif
    };

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#pragma clang diagnostic ignored "-Wunsafe-buffer-usage"
#endif

    //------------------------------------------------------------------------------
    // 3x3 Matrix: 64 bit floating point components
    struct XMDOUBLE3X3
    {
        union
        {
            struct
            {
                double _11, _12, _13;
                double _21, _22, _23;
                double _31, _32, _33;
            };
            double m[3][3];
        };

        XMDOUBLE3X3() = default;

        XMDOUBLE3X3(const XMDOUBLE3X3&)            = default;
        XMDOUBLE3X3& operator=(const XMDOUBLE3X3&) = default;

        XMDOUBLE3X3(XMDOUBLE3X3&&)            = default;
        XMDOUBLE3X3& operator=(XMDOUBLE3X3&&) = default;

        constexpr XMDOUBLE3X3(double m00,
            double                   m01,
            double                   m02,
            double                   m10,
            double                   m11,
            double                   m12,
            double                   m20,
            double                   m21,
            double                   m22) noexcept
            : _11(m00),
              _12(m01),
              _13(m02),
              _21(m10),
              _22(m11),
              _23(m12),
              _31(m20),
              _32(m21),
              _33(m22)
        {}
        explicit XMDOUBLE3X3(_In_reads_(9) const double* pArray) noexcept;

        double  operator()(size_t Row, size_t Column) const noexcept { return m[Row][Column]; }
        double& operator()(size_t Row, size_t Column) noexcept { return m[Row][Column]; }

#if (__cplusplus >= 202002L)
        constexpr bool operator==(const XMDOUBLE3X3& M) const noexcept
        {
            return _11 == M._11 && _12 == M._12 && _13 == M._13 && _21 == M._21 && _22 == M._22 && _23 == M._23 && _31 == M._31
                   && _32 == M._32 && _33 == M._33;
        }

        constexpr auto operator<=>(const XMDOUBLE3X3& M) const noexcept
        {
            if (auto cmp = _11 <=> M._11; cmp != 0)
                return cmp;
            if (auto cmp = _12 <=> M._12; cmp != 0)
                return cmp;
            if (auto cmp = _13 <=> M._13; cmp != 0)
                return cmp;
            if (auto cmp = _21 <=> M._21; cmp != 0)
                return cmp;
            if (auto cmp = _22 <=> M._22; cmp != 0)
                return cmp;
            if (auto cmp = _23 <=> M._23; cmp != 0)
                return cmp;
            if (auto cmp = _31 <=> M._31; cmp != 0)
                return cmp;
            if (auto cmp = _32 <=> M._32; cmp != 0)
                return cmp;
            return _33 <=> M._33;
        }
#endif
    };

    //------------------------------------------------------------------------------
    // 4x3 Row-major Matrix: 64 bit floating point components
    struct XMDOUBLE4X3
    {
        union
        {
            struct
            {
                double _11, _12, _13;
                double _21, _22, _23;
                double _31, _32, _33;
                double _41, _42, _43;
            };
            double m[4][3];
            double f[12];
        };

        XMDOUBLE4X3() = default;

        XMDOUBLE4X3(const XMDOUBLE4X3&)            = default;
        XMDOUBLE4X3& operator=(const XMDOUBLE4X3&) = default;

        XMDOUBLE4X3(XMDOUBLE4X3&&)            = default;
        XMDOUBLE4X3& operator=(XMDOUBLE4X3&&) = default;

        constexpr XMDOUBLE4X3(double m00,
            double                   m01,
            double                   m02,
            double                   m10,
            double                   m11,
            double                   m12,
            double                   m20,
            double                   m21,
            double                   m22,
            double                   m30,
            double                   m31,
            double                   m32) noexcept
            : _11(m00),
              _12(m01),
              _13(m02),
              _21(m10),
              _22(m11),
              _23(m12),
              _31(m20),
              _32(m21),
              _33(m22),
              _41(m30),
              _42(m31),
              _43(m32)
        {}
        explicit XMDOUBLE4X3(_In_reads_(12) const double* pArray) noexcept;

        double  operator()(size_t Row, size_t Column) const noexcept { return m[Row][Column]; }
        double& operator()(size_t Row, size_t Column) noexcept { return m[Row][Column]; }

#if (__cplusplus >= 202002L)
        constexpr bool operator==(const XMDOUBLE4X3& M) const noexcept
        {
            return _11 == M._11 && _12 == M._12 && _13 == M._13 && _21 == M._21 && _22 == M._22 && _23 == M._23 && _31 == M._31
                   && _32 == M._32 && _33 == M._33 && _41 == M._41 && _42 == M._42 && _43 == M._43;
        }

        constexpr auto operator<=>(const XMDOUBLE4X3& M) const noexcept
        {
            if (auto cmp = _11 <=> M._11; cmp != 0)
                return cmp;
            if (auto cmp = _12 <=> M._12; cmp != 0)
                return cmp;
            if (auto cmp = _13 <=> M._13; cmp != 0)
                return cmp;
            if (auto cmp = _21 <=> M._21; cmp != 0)
                return cmp;
            if (auto cmp = _22 <=> M._22; cmp != 0)
                return cmp;
            if (auto cmp = _23 <=> M._23; cmp != 0)
                return cmp;
            if (auto cmp = _31 <=> M._31; cmp != 0)
                return cmp;
            if (auto cmp = _32 <=> M._32; cmp != 0)
                return cmp;
            if (auto cmp = _33 <=> M._33; cmp != 0)
                return cmp;
            if (auto cmp = _41 <=> M._41; cmp != 0)
                return cmp;
            if (auto cmp = _42 <=> M._42; cmp != 0)
                return cmp;
            return _43 <=> M._43;
        }
#endif
    };

    // 4x3 Row-major Matrix: 64 bit floating point components aligned on a 32 byte boundary
    XM_ALIGNED_STRUCT(32) XMDOUBLE4X3A : public XMDOUBLE4X3
    {
        using XMDOUBLE4X3::XMDOUBLE4X3;
    };

    //------------------------------------------------------------------------------
    // 3x4 Column-major Matrix: 64 bit floating point components
    struct XMDOUBLE3X4
    {
        union
        {
            struct
            {
                double _11, _12, _13, _14;
                double _21, _22, _23, _24;
                double _31, _32, _33, _34;
            };
            double m[3][4];
            double f[12];
        };

        XMDOUBLE3X4() = default;

        XMDOUBLE3X4(const XMDOUBLE3X4&)            = default;
        XMDOUBLE3X4& operator=(const XMDOUBLE3X4&) = default;

        XMDOUBLE3X4(XMDOUBLE3X4&&)            = default;
        XMDOUBLE3X4& operator=(XMDOUBLE3X4&&) = default;

        constexpr XMDOUBLE3X4(double m00,
            double                   m01,
            double                   m02,
            double                   m03,
            double                   m10,
            double                   m11,
            double                   m12,
            double                   m13,
            double                   m20,
            double                   m21,
            double                   m22,
            double                   m23) noexcept
            : _11(m00),
              _12(m01),
              _13(m02),
              _14(m03),
              _21(m10),
              _22(m11),
              _23(m12),
              _24(m13),
              _31(m20),
              _32(m21),
              _33(m22),
              _34(m23)
        {}
        explicit XMDOUBLE3X4(_In_reads_(12) const double* pArray) noexcept;

        double  operator()(size_t Row, size_t Column) const noexcept { return m[Row][Column]; }
        double& operator()(size_t Row, size_t Column) noexcept { return m[Row][Column]; }

#if (__cplusplus >= 202002L)
        constexpr bool operator==(const XMDOUBLE3X4& M) const noexcept
        {
            return _11 == M._11 && _12 == M._12 && _13 == M._13 && _14 == M._14 && _21 == M._21 && _22 == M._22 && _23 == M._23
                   && _24 == M._24 && _31 == M._31 && _32 == M._32 && _33 == M._33 && _34 == M._34;
        }

        constexpr auto operator<=>(const XMDOUBLE3X4& M) const noexcept
        {
            if (auto cmp = _11 <=> M._11; cmp != 0)
                return cmp;
            if (auto cmp = _12 <=> M._12; cmp != 0)
                return cmp;
            if (auto cmp = _13 <=> M._13; cmp != 0)
                return cmp;
            if (auto cmp = _14 <=> M._14; cmp != 0)
                return cmp;
            if (auto cmp = _21 <=> M._21; cmp != 0)
                return cmp;
            if (auto cmp = _22 <=> M._22; cmp != 0)
                return cmp;
            if (auto cmp = _23 <=> M._23; cmp != 0)
                return cmp;
            if (auto cmp = _24 <=> M._24; cmp != 0)
                return cmp;
            if (auto cmp = _31 <=> M._31; cmp != 0)
                return cmp;
            if (auto cmp = _32 <=> M._32; cmp != 0)
                return cmp;
            if (auto cmp = _33 <=> M._33; cmp != 0)
                return cmp;
            return _34 <=> M._34;
        }
#endif
    };

    // 3x4 Column-major Matrix: 64 bit floating point components aligned on a 32 byte boundary
    XM_ALIGNED_STRUCT(32) XMDOUBLE3X4A : public XMDOUBLE3X4
    {
        using XMDOUBLE3X4::XMDOUBLE3X4;
    };

    //------------------------------------------------------------------------------
    // 4x4 Matrix: 64 bit floating point components
    struct XMDOUBLE4X4
    {
        union
        {
            struct
            {
                double _11, _12, _13, _14;
                double _21, _22, _23, _24;
                double _31, _32, _33, _34;
                double _41, _42, _43, _44;
            };
            double m[4][4];
        };

        XMDOUBLE4X4() = default;

        XMDOUBLE4X4(const XMDOUBLE4X4&)            = default;
        XMDOUBLE4X4& operator=(const XMDOUBLE4X4&) = default;

        XMDOUBLE4X4(XMDOUBLE4X4&&)            = default;
        XMDOUBLE4X4& operator=(XMDOUBLE4X4&&) = default;

        constexpr XMDOUBLE4X4(double m00,
            double                   m01,
            double                   m02,
            double                   m03,
            double                   m10,
            double                   m11,
            double                   m12,
            double                   m13,
            double                   m20,
            double                   m21,
            double                   m22,
            double                   m23,
            double                   m30,
            double                   m31,
            double                   m32,
            double                   m33) noexcept
            : _11(m00),
              _12(m01),
              _13(m02),
              _14(m03),
              _21(m10),
              _22(m11),
              _23(m12),
              _24(m13),
              _31(m20),
              _32(m21),
              _33(m22),
              _34(m23),
              _41(m30),
              _42(m31),
              _43(m32),
              _44(m33)
        {}
        explicit XMDOUBLE4X4(_In_reads_(16) const double* pArray) noexcept;

        double  operator()(size_t Row, size_t Column) const noexcept { return m[Row][Column]; }
        double& operator()(size_t Row, size_t Column) noexcept { return m[Row][Column]; }

#if (__cplusplus >= 202002L)
        constexpr bool operator==(const XMDOUBLE4X4& M) const noexcept
        {
            return _11 == M._11 && _12 == M._12 && _13 == M._13 && _14 == M._14 && _21 == M._21 && _22 == M._22 && _23 == M._23
                   && _24 == M._24 && _31 == M._31 && _32 == M._32 && _33 == M._33 && _34 == M._34 && _41 == M._41 && _42 == M._42
                   && _43 == M._43 && _44 == M._44;
        }

        constexpr auto operator<=>(const XMDOUBLE4X4& M) const noexcept
        {
            if (auto cmp = _11 <=> M._11; cmp != 0)
                return cmp;
            if (auto cmp = _12 <=> M._12; cmp != 0)
                return cmp;
            if (auto cmp = _13 <=> M._13; cmp != 0)
                return cmp;
            if (auto cmp = _14 <=> M._14; cmp != 0)
                return cmp;
            if (auto cmp = _21 <=> M._21; cmp != 0)
                return cmp;
            if (auto cmp = _22 <=> M._22; cmp != 0)
                return cmp;
            if (auto cmp = _23 <=> M._23; cmp != 0)
                return cmp;
            if (auto cmp = _24 <=> M._24; cmp != 0)
                return cmp;
            if (auto cmp = _31 <=> M._31; cmp != 0)
                return cmp;
            if (auto cmp = _32 <=> M._32; cmp != 0)
                return cmp;
            if (auto cmp = _33 <=> M._33; cmp != 0)
                return cmp;
            if (auto cmp = _34 <=> M._34; cmp != 0)
                return cmp;
            if (auto cmp = _41 <=> M._41; cmp != 0)
                return cmp;
            if (auto cmp = _42 <=> M._42; cmp != 0)
                return cmp;
            if (auto cmp = _43 <=> M._43; cmp != 0)
                return cmp;
            return _44 <=> M._44;
        }
#endif
    };

    // 4x4 Matrix: 64 bit floating point components aligned on a 32 byte boundary
    XM_ALIGNED_STRUCT(32) XMDOUBLE4X4A : public XMDOUBLE4X4
    {
        using XMDOUBLE4X4::XMDOUBLE4X4;
    };

    ////////////////////////////////////////////////////////////////////////////////

#ifdef __clang__
#pragma clang diagnostic pop
#endif
#ifdef _PREFAST_
#pragma prefast(pop)
#endif
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    /****************************************************************************
     *
     * Data conversion operations
     *
     ****************************************************************************/

    XMDVECTOR XM_CALLCONV XMDConvertVectorFloatToDouble(FXMVECTOR VFloat) noexcept;
    XMVECTOR XM_CALLCONV  XMConvertVectorDoubleToFloat(FXMDVECTOR VDouble) noexcept;
    XMDMATRIX XM_CALLCONV XMDConvertMatrixFloatToDouble(FXMMATRIX MFloat) noexcept;
    XMMATRIX XM_CALLCONV  XMConvertMatrixDoubleToFloat(FXMDMATRIX MDouble) noexcept;

    XMDVECTOR XM_CALLCONV XMDConvertVectorIntToDouble(FXMDVECTOR VInt, uint32_t DivExponent) noexcept;
    XMDVECTOR XM_CALLCONV XMDConvertVectorDoubleToInt(FXMDVECTOR VDouble, uint32_t MulExponent) noexcept;
    XMDVECTOR XM_CALLCONV XMDConvertVectorUIntToDouble(FXMDVECTOR VUInt, uint32_t DivExponent) noexcept;
    XMDVECTOR XM_CALLCONV XMDConvertVectorDoubleToUInt(FXMDVECTOR VDouble, uint32_t MulExponent) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorSetBinaryConstant(uint32_t C0, uint32_t C1, uint32_t C2, uint32_t C3) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatConstant(int32_t IntConstant, uint32_t DivExponent) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatConstantInt(int32_t IntConstant) noexcept;

    /****************************************************************************
     *
     * Load operations
     *
     ****************************************************************************/

    XMDVECTOR XM_CALLCONV XMDLoadLongLong(_In_ const uint64_t* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadDouble(_In_ const double* pSource) noexcept;

    XMDVECTOR XM_CALLCONV XMDLoadLongLong2(_In_reads_(2) const uint64_t* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadLongLong2A(_In_reads_(2) const uint64_t* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadDouble2(_In_ const XMDOUBLE2* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadDouble2A(_In_ const XMDOUBLE2A* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadSLongLong2(_In_ const XMLONGLONG2* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadULongLong2(_In_ const XMULONGLONG2* pSource) noexcept;

    XMDVECTOR XM_CALLCONV XMDLoadLongLong3(_In_reads_(3) const uint64_t* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadLongLong3A(_In_reads_(3) const uint64_t* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadDouble3(_In_ const XMDOUBLE3* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadDouble3A(_In_ const XMDOUBLE3A* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadSLongLong3(_In_ const XMLONGLONG3* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadULongLong3(_In_ const XMULONGLONG3* pSource) noexcept;

    XMDVECTOR XM_CALLCONV XMDLoadLongLong4(_In_reads_(4) const uint64_t* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadLongLong4A(_In_reads_(4) const uint64_t* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadDouble4(_In_ const XMDOUBLE4* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadDouble4A(_In_ const XMDOUBLE4A* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadSLongLong4(_In_ const XMLONGLONG4* pSource) noexcept;
    XMDVECTOR XM_CALLCONV XMDLoadULongLong4(_In_ const XMULONGLONG4* pSource) noexcept;

    XMDMATRIX XM_CALLCONV XMDLoadDouble3x3(_In_ const XMDOUBLE3X3* pSource) noexcept;
    XMDMATRIX XM_CALLCONV XMDLoadDouble4x3(_In_ const XMDOUBLE4X3* pSource) noexcept;
    XMDMATRIX XM_CALLCONV XMDLoadDouble4x3A(_In_ const XMDOUBLE4X3A* pSource) noexcept;
    XMDMATRIX XM_CALLCONV XMDLoadDouble3x4(_In_ const XMDOUBLE3X4* pSource) noexcept;
    XMDMATRIX XM_CALLCONV XMDLoadDouble3x4A(_In_ const XMDOUBLE3X4A* pSource) noexcept;
    XMDMATRIX XM_CALLCONV XMDLoadDouble4x4(_In_ const XMDOUBLE4X4* pSource) noexcept;
    XMDMATRIX XM_CALLCONV XMDLoadDouble4x4A(_In_ const XMDOUBLE4X4A* pSource) noexcept;

    /****************************************************************************
     *
     * Store operations
     *
     ****************************************************************************/

    void XM_CALLCONV XMDStoreLongLong(_Out_ uint64_t* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreDouble(_Out_ double* pDestination, _In_ FXMDVECTOR V) noexcept;

    void XM_CALLCONV XMDStoreLongLong2(_Out_writes_(2) uint64_t* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreLongLong2A(_Out_writes_(2) uint64_t* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreDouble2(_Out_ XMDOUBLE2* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreDouble2A(_Out_ XMDOUBLE2A* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreSLongLong2(_Out_ XMLONGLONG2* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreULongLong2(_Out_ XMULONGLONG2* pDestination, _In_ FXMDVECTOR V) noexcept;

    void XM_CALLCONV XMDStoreLongLong3(_Out_writes_(3) uint64_t* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreLongLong3A(_Out_writes_(3) uint64_t* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreDouble3(_Out_ XMDOUBLE3* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreDouble3A(_Out_ XMDOUBLE3A* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreSLongLong3(_Out_ XMLONGLONG3* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreULongLong3(_Out_ XMULONGLONG3* pDestination, _In_ FXMDVECTOR V) noexcept;

    void XM_CALLCONV XMDStoreLongLong4(_Out_writes_(4) uint64_t* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreLongLong4A(_Out_writes_(4) uint64_t* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreDouble4(_Out_ XMDOUBLE4* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreDouble4A(_Out_ XMDOUBLE4A* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreSLongLong4(_Out_ XMLONGLONG4* pDestination, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDStoreULongLong4(_Out_ XMULONGLONG4* pDestination, _In_ FXMDVECTOR V) noexcept;

    void XM_CALLCONV XMDStoreDouble3x3(_Out_ XMDOUBLE3X3* pDestination, _In_ FXMDMATRIX M) noexcept;
    void XM_CALLCONV XMDStoreDouble4x3(_Out_ XMDOUBLE4X3* pDestination, _In_ FXMDMATRIX M) noexcept;
    void XM_CALLCONV XMDStoreDouble4x3A(_Out_ XMDOUBLE4X3A* pDestination, _In_ FXMDMATRIX M) noexcept;
    void XM_CALLCONV XMDStoreDouble3x4(_Out_ XMDOUBLE3X4* pDestination, _In_ FXMDMATRIX M) noexcept;
    void XM_CALLCONV XMDStoreDouble3x4A(_Out_ XMDOUBLE3X4A* pDestination, _In_ FXMDMATRIX M) noexcept;
    void XM_CALLCONV XMDStoreDouble4x4(_Out_ XMDOUBLE4X4* pDestination, _In_ FXMDMATRIX M) noexcept;
    void XM_CALLCONV XMDStoreDouble4x4A(_Out_ XMDOUBLE4X4A* pDestination, _In_ FXMDMATRIX M) noexcept;

    /****************************************************************************
     *
     * General vector operations
     *
     ****************************************************************************/

    XMDVECTOR XM_CALLCONV XMDVectorZero() noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSet(double x, double y, double z, double w) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetInt(uint64_t x, uint64_t y, uint64_t z, uint64_t w) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorReplicate(double Value) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorReplicatePtr(_In_ const double* pValue) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorReplicateInt(uint64_t Value) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorReplicateIntPtr(_In_ const uint64_t* pValue) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorTrueInt() noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorFalseInt() noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatX(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatY(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatZ(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatW(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatOne() noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatInfinity() noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatQNaN() noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatEpsilon() noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSplatSignMask() noexcept;

    double XM_CALLCONV XMDVectorGetByIndex(FXMDVECTOR V, size_t i) noexcept;
    double XM_CALLCONV XMDVectorGetX(FXMDVECTOR V) noexcept;
    double XM_CALLCONV XMDVectorGetY(FXMDVECTOR V) noexcept;
    double XM_CALLCONV XMDVectorGetZ(FXMDVECTOR V) noexcept;
    double XM_CALLCONV XMDVectorGetW(FXMDVECTOR V) noexcept;

    void XM_CALLCONV XMDVectorGetByIndexPtr(_Out_ double* f, _In_ FXMDVECTOR V, _In_ size_t i) noexcept;
    void XM_CALLCONV XMDVectorGetXPtr(_Out_ double* x, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDVectorGetYPtr(_Out_ double* y, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDVectorGetZPtr(_Out_ double* z, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDVectorGetWPtr(_Out_ double* w, _In_ FXMDVECTOR V) noexcept;

    uint64_t XM_CALLCONV XMDVectorGetIntByIndex(FXMDVECTOR V, size_t i) noexcept;
    uint64_t XM_CALLCONV XMDVectorGetIntX(FXMDVECTOR V) noexcept;
    uint64_t XM_CALLCONV XMDVectorGetIntY(FXMDVECTOR V) noexcept;
    uint64_t XM_CALLCONV XMDVectorGetIntZ(FXMDVECTOR V) noexcept;
    uint64_t XM_CALLCONV XMDVectorGetIntW(FXMDVECTOR V) noexcept;

    void XM_CALLCONV XMDVectorGetIntByIndexPtr(_Out_ uint64_t* x, _In_ FXMDVECTOR V, _In_ size_t i) noexcept;
    void XM_CALLCONV XMDVectorGetIntXPtr(_Out_ uint64_t* x, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDVectorGetIntYPtr(_Out_ uint64_t* y, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDVectorGetIntZPtr(_Out_ uint64_t* z, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV XMDVectorGetIntWPtr(_Out_ uint64_t* w, _In_ FXMDVECTOR V) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorSetByIndex(FXMDVECTOR V, double f, size_t i) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetX(FXMDVECTOR V, double x) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetY(FXMDVECTOR V, double y) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetZ(FXMDVECTOR V, double z) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetW(FXMDVECTOR V, double w) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorSetByIndexPtr(_In_ FXMDVECTOR V, _In_ const double* f, _In_ size_t i) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetXPtr(_In_ FXMDVECTOR V, _In_ const double* x) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetYPtr(_In_ FXMDVECTOR V, _In_ const double* y) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetZPtr(_In_ FXMDVECTOR V, _In_ const double* z) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetWPtr(_In_ FXMDVECTOR V, _In_ const double* w) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorSetIntByIndex(FXMDVECTOR V, uint64_t x, size_t i) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetIntX(FXMDVECTOR V, uint64_t x) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetIntY(FXMDVECTOR V, uint64_t y) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetIntZ(FXMDVECTOR V, uint64_t z) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetIntW(FXMDVECTOR V, uint64_t w) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorSetIntByIndexPtr(_In_ FXMDVECTOR V, _In_ const uint64_t* x, _In_ size_t i) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetIntXPtr(_In_ FXMDVECTOR V, _In_ const uint64_t* x) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetIntYPtr(_In_ FXMDVECTOR V, _In_ const uint64_t* y) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetIntZPtr(_In_ FXMDVECTOR V, _In_ const uint64_t* z) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSetIntWPtr(_In_ FXMDVECTOR V, _In_ const uint64_t* w) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorSwizzle(FXMDVECTOR V, uint32_t E0, uint32_t E1, uint32_t E2, uint32_t E3) noexcept;
    XMDVECTOR XM_CALLCONV
    XMDVectorPermute(FXMDVECTOR V1, FXMDVECTOR V2, uint32_t PermuteX, uint32_t PermuteY, uint32_t PermuteZ, uint32_t PermuteW) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSelectControl(uint32_t VectorIndex0,
        uint32_t                                          VectorIndex1,
        uint32_t                                          VectorIndex2,
        uint32_t                                          VectorIndex3) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSelect(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Control) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorMergeXY(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorMergeZW(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorShiftLeft(FXMDVECTOR V1, FXMDVECTOR V2, uint32_t Elements) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorRotateLeft(FXMDVECTOR V, uint32_t Elements) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorRotateRight(FXMDVECTOR V, uint32_t Elements) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorInsert(FXMDVECTOR VD,
        FXMDVECTOR                                   VS,
        uint32_t                                     VSLeftRotateElements,
        uint32_t                                     Select0,
        uint32_t                                     Select1,
        uint32_t                                     Select2,
        uint32_t                                     Select3) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorEqualR(_Out_ uint32_t* pCR, _In_ FXMDVECTOR V1, _In_ FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorEqualIntR(_Out_ uint32_t* pCR, _In_ FXMDVECTOR V, _In_ FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorNearEqual(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Epsilon) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorNotEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorNotEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorGreater(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorGreaterR(_Out_ uint32_t* pCR, _In_ FXMDVECTOR V1, _In_ FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorGreaterOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorGreaterOrEqualR(_Out_ uint32_t* pCR, _In_ FXMDVECTOR V1, _In_ FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorLess(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorLessOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorInBounds(FXMDVECTOR V, FXMDVECTOR Bounds) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorInBoundsR(_Out_ uint32_t* pCR, _In_ FXMDVECTOR V, _In_ FXMDVECTOR Bounds) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorIsNaN(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorIsInfinite(FXMDVECTOR V) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorMin(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorMax(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorRound(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorTruncate(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorFloor(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorCeiling(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorClamp(FXMDVECTOR V, FXMDVECTOR Min, FXMDVECTOR Max) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSaturate(FXMDVECTOR V) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorAndInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorAndCInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorOrInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorNorInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorXorInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;

    XMDVECTOR XM_CALLCONV XMDVectorNegate(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorAdd(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSum(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorAddAngles(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSubtract(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSubtractAngles(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorMultiply(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorMultiplyAdd(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR V3) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorDivide(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorNegativeMultiplySubtract(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR V3) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorScale(FXMDVECTOR V, double ScaleFactor) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorReciprocalEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorReciprocal(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSqrtEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSqrt(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorReciprocalSqrtEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorReciprocalSqrt(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorExp2(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorExp10(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorExpE(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorExp(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorLog2(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorLog10(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorLogE(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorLog(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorPow(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorAbs(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorMod(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorModAngles(FXMDVECTOR Angles) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSin(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSinEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorCos(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorCosEst(FXMDVECTOR V) noexcept;
    void XM_CALLCONV      XMDVectorSinCos(_Out_ XMDVECTOR* pSin, _Out_ XMDVECTOR* pCos, _In_ FXMDVECTOR V) noexcept;
    void XM_CALLCONV      XMDVectorSinCosEst(_Out_ XMDVECTOR* pSin, _Out_ XMDVECTOR* pCos, _In_ FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorTan(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorTanEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorSinH(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorCosH(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorTanH(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorASin(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorASinEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorACos(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorACosEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorATan(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorATanEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorATan2(FXMDVECTOR Y, FXMDVECTOR X) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorATan2Est(FXMDVECTOR Y, FXMDVECTOR X) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorLerp(FXMDVECTOR V0, FXMDVECTOR V1, double t) noexcept;
    XMDVECTOR XM_CALLCONV XMDVectorLerpV(FXMDVECTOR V0, FXMDVECTOR V1, FXMDVECTOR T) noexcept;
    XMDVECTOR XM_CALLCONV
    XMDVectorHermite(FXMDVECTOR Position0, FXMDVECTOR Tangent0, FXMDVECTOR Position1, GXMDVECTOR Tangent1, double t) noexcept;
    XMDVECTOR XM_CALLCONV
    XMDVectorHermiteV(FXMDVECTOR Position0, FXMDVECTOR Tangent0, FXMDVECTOR Position1, GXMDVECTOR Tangent1, HXMDVECTOR T) noexcept;
    XMDVECTOR XM_CALLCONV
    XMDVectorCatmullRom(FXMDVECTOR Position0, FXMDVECTOR Position1, FXMDVECTOR Position2, GXMDVECTOR Position3, double t) noexcept;
    XMDVECTOR XM_CALLCONV
    XMDVectorCatmullRomV(FXMDVECTOR Position0, FXMDVECTOR Position1, FXMDVECTOR Position2, GXMDVECTOR Position3, HXMDVECTOR T) noexcept;
    XMDVECTOR XM_CALLCONV
    XMDVectorBaryCentric(FXMDVECTOR Position0, FXMDVECTOR Position1, FXMDVECTOR Position2, double f, double g) noexcept;
    XMDVECTOR XM_CALLCONV
    XMDVectorBaryCentricV(FXMDVECTOR Position0, FXMDVECTOR Position1, FXMDVECTOR Position2, GXMDVECTOR F, HXMDVECTOR G) noexcept;

    /****************************************************************************
     *
     * 2D vector operations
     *
     ****************************************************************************/

    bool XM_CALLCONV     XMDVector2Equal(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector2EqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector2EqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector2EqualIntR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector2NearEqual(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Epsilon) noexcept;
    bool XM_CALLCONV     XMDVector2NotEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector2NotEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector2Greater(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector2GreaterR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector2GreaterOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector2GreaterOrEqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector2Less(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector2LessOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector2InBounds(FXMDVECTOR V, FXMDVECTOR Bounds) noexcept;

    bool XM_CALLCONV XMDVector2IsNaN(FXMDVECTOR V) noexcept;
    bool XM_CALLCONV XMDVector2IsInfinite(FXMDVECTOR V) noexcept;

    XMDVECTOR XM_CALLCONV  XMDVector2Dot(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2Cross(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2LengthSq(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2ReciprocalLengthEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2ReciprocalLength(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2LengthEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2Length(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2NormalizeEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2Normalize(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2ClampLength(FXMDVECTOR V, double LengthMin, double LengthMax) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2ClampLengthV(FXMDVECTOR V, FXMDVECTOR LengthMin, FXMDVECTOR LengthMax) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2Reflect(FXMDVECTOR Incident, FXMDVECTOR Normal) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2Refract(FXMDVECTOR Incident, FXMDVECTOR Normal, double RefractionIndex) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2RefractV(FXMDVECTOR Incident, FXMDVECTOR Normal, FXMDVECTOR RefractionIndex) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2Orthogonal(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2AngleBetweenNormalsEst(FXMDVECTOR N1, FXMDVECTOR N2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2AngleBetweenNormals(FXMDVECTOR N1, FXMDVECTOR N2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2AngleBetweenVectors(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2LinePointDistance(FXMDVECTOR LinePoint1, FXMDVECTOR LinePoint2, FXMDVECTOR Point) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2IntersectLine(FXMDVECTOR Line1Point1,
        FXMDVECTOR                                           Line1Point2,
        FXMDVECTOR                                           Line2Point1,
        GXMDVECTOR                                           Line2Point2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2Transform(FXMDVECTOR V, FXMDMATRIX M) noexcept;
    XMDOUBLE4* XM_CALLCONV XMDVector2TransformStream(_Out_writes_bytes_(sizeof(XMDOUBLE4) + OutputStride * (VectorCount - 1))
                                                         XMDOUBLE4*                            pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE2) + InputStride * (VectorCount - 1)) const XMDOUBLE2* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ FXMDMATRIX                                                                        M) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2TransformCoord(FXMDVECTOR V, FXMDMATRIX M) noexcept;
    XMDOUBLE2* XM_CALLCONV XMDVector2TransformCoordStream(_Out_writes_bytes_(sizeof(XMDOUBLE2) + OutputStride * (VectorCount - 1))
                                                              XMDOUBLE2*                       pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE2) + InputStride * (VectorCount - 1)) const XMDOUBLE2* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ FXMDMATRIX                                                                        M) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector2TransformNormal(FXMDVECTOR V, FXMDMATRIX M) noexcept;
    XMDOUBLE2* XM_CALLCONV XMDVector2TransformNormalStream(_Out_writes_bytes_(sizeof(XMDOUBLE2) + OutputStride * (VectorCount - 1))
                                                               XMDOUBLE2*                      pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE2) + InputStride * (VectorCount - 1)) const XMDOUBLE2* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ FXMDMATRIX                                                                        M) noexcept;

    /****************************************************************************
     *
     * 3D vector operations
     *
     ****************************************************************************/

    bool XM_CALLCONV     XMDVector3Equal(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector3EqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector3EqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector3EqualIntR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector3NearEqual(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Epsilon) noexcept;
    bool XM_CALLCONV     XMDVector3NotEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector3NotEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector3Greater(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector3GreaterR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector3GreaterOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector3GreaterOrEqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector3Less(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector3LessOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector3InBounds(FXMDVECTOR V, FXMDVECTOR Bounds) noexcept;

    bool XM_CALLCONV XMDVector3IsNaN(FXMDVECTOR V) noexcept;
    bool XM_CALLCONV XMDVector3IsInfinite(FXMDVECTOR V) noexcept;

    XMDVECTOR XM_CALLCONV  XMDVector3Dot(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Cross(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3LengthSq(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3ReciprocalLengthEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3ReciprocalLength(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3LengthEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Length(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3NormalizeEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Normalize(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3ClampLength(FXMDVECTOR V, double LengthMin, double LengthMax) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3ClampLengthV(FXMDVECTOR V, FXMDVECTOR LengthMin, FXMDVECTOR LengthMax) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Reflect(FXMDVECTOR Incident, FXMDVECTOR Normal) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Refract(FXMDVECTOR Incident, FXMDVECTOR Normal, double RefractionIndex) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3RefractV(FXMDVECTOR Incident, FXMDVECTOR Normal, FXMDVECTOR RefractionIndex) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Orthogonal(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3AngleBetweenNormalsEst(FXMDVECTOR N1, FXMDVECTOR N2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3AngleBetweenNormals(FXMDVECTOR N1, FXMDVECTOR N2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3AngleBetweenVectors(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3LinePointDistance(FXMDVECTOR LinePoint1, FXMDVECTOR LinePoint2, FXMDVECTOR Point) noexcept;
    void XM_CALLCONV       XMDVector3ComponentsFromNormal(_Out_ XMDVECTOR* pParallel,
        _Out_ XMDVECTOR*                                             pPerpendicular,
        _In_ FXMDVECTOR                                              V,
        _In_ FXMDVECTOR                                              Normal) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Rotate(FXMDVECTOR V, FXMDVECTOR RotationQuaternion) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3InverseRotate(FXMDVECTOR V, FXMDVECTOR RotationQuaternion) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Transform(FXMDVECTOR V, FXMDMATRIX M) noexcept;
    XMDOUBLE4* XM_CALLCONV XMDVector3TransformStream(_Out_writes_bytes_(sizeof(XMDOUBLE4) + OutputStride * (VectorCount - 1))
                                                         XMDOUBLE4*                            pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE3) + InputStride * (VectorCount - 1)) const XMDOUBLE3* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ FXMDMATRIX                                                                        M) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3TransformCoord(FXMDVECTOR V, FXMDMATRIX M) noexcept;
    XMDOUBLE3* XM_CALLCONV XMDVector3TransformCoordStream(_Out_writes_bytes_(sizeof(XMDOUBLE3) + OutputStride * (VectorCount - 1))
                                                              XMDOUBLE3*                       pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE3) + InputStride * (VectorCount - 1)) const XMDOUBLE3* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ FXMDMATRIX                                                                        M) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3TransformNormal(FXMDVECTOR V, FXMDMATRIX M) noexcept;
    XMDOUBLE3* XM_CALLCONV XMDVector3TransformNormalStream(_Out_writes_bytes_(sizeof(XMDOUBLE3) + OutputStride * (VectorCount - 1))
                                                               XMDOUBLE3*                      pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE3) + InputStride * (VectorCount - 1)) const XMDOUBLE3* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ FXMDMATRIX                                                                        M) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Project(FXMDVECTOR V,
        double                                         ViewportX,
        double                                         ViewportY,
        double                                         ViewportWidth,
        double                                         ViewportHeight,
        double                                         ViewportMinZ,
        double                                         ViewportMaxZ,
        FXMDMATRIX                                     Projection,
        CXMDMATRIX                                     View,
        CXMDMATRIX                                     World) noexcept;
    XMDOUBLE3* XM_CALLCONV XMDVector3ProjectStream(_Out_writes_bytes_(sizeof(XMDOUBLE3) + OutputStride * (VectorCount - 1))
                                                       XMDOUBLE3*                              pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE3) + InputStride * (VectorCount - 1)) const XMDOUBLE3* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ double                                                                            ViewportX,
        _In_ double                                                                            ViewportY,
        _In_ double                                                                            ViewportWidth,
        _In_ double                                                                            ViewportHeight,
        _In_ double                                                                            ViewportMinZ,
        _In_ double                                                                            ViewportMaxZ,
        _In_ FXMDMATRIX                                                                        Projection,
        _In_ CXMDMATRIX                                                                        View,
        _In_ CXMDMATRIX                                                                        World) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector3Unproject(FXMDVECTOR V,
        double                                           ViewportX,
        double                                           ViewportY,
        double                                           ViewportWidth,
        double                                           ViewportHeight,
        double                                           ViewportMinZ,
        double                                           ViewportMaxZ,
        FXMDMATRIX                                       Projection,
        CXMDMATRIX                                       View,
        CXMDMATRIX                                       World) noexcept;
    XMDOUBLE3* XM_CALLCONV XMDVector3UnprojectStream(_Out_writes_bytes_(sizeof(XMDOUBLE3) + OutputStride * (VectorCount - 1))
                                                         XMDOUBLE3*                            pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE3) + InputStride * (VectorCount - 1)) const XMDOUBLE3* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ double                                                                            ViewportX,
        _In_ double                                                                            ViewportY,
        _In_ double                                                                            ViewportWidth,
        _In_ double                                                                            ViewportHeight,
        _In_ double                                                                            ViewportMinZ,
        _In_ double                                                                            ViewportMaxZ,
        _In_ FXMDMATRIX                                                                        Projection,
        _In_ CXMDMATRIX                                                                        View,
        _In_ CXMDMATRIX                                                                        World) noexcept;

    /****************************************************************************
     *
     * 4D vector operations
     *
     ****************************************************************************/

    bool XM_CALLCONV     XMDVector4Equal(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector4EqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector4EqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector4EqualIntR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector4NearEqual(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR Epsilon) noexcept;
    bool XM_CALLCONV     XMDVector4NotEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector4NotEqualInt(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector4Greater(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector4GreaterR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector4GreaterOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    uint32_t XM_CALLCONV XMDVector4GreaterOrEqualR(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector4Less(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector4LessOrEqual(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    bool XM_CALLCONV     XMDVector4InBounds(FXMDVECTOR V, FXMDVECTOR Bounds) noexcept;

    bool XM_CALLCONV XMDVector4IsNaN(FXMDVECTOR V) noexcept;
    bool XM_CALLCONV XMDVector4IsInfinite(FXMDVECTOR V) noexcept;

    XMDVECTOR XM_CALLCONV  XMDVector4Dot(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4Cross(FXMDVECTOR V1, FXMDVECTOR V2, FXMDVECTOR V3) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4LengthSq(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4ReciprocalLengthEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4ReciprocalLength(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4LengthEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4Length(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4NormalizeEst(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4Normalize(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4ClampLength(FXMDVECTOR V, double LengthMin, double LengthMax) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4ClampLengthV(FXMDVECTOR V, FXMDVECTOR LengthMin, FXMDVECTOR LengthMax) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4Reflect(FXMDVECTOR Incident, FXMDVECTOR Normal) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4Refract(FXMDVECTOR Incident, FXMDVECTOR Normal, double RefractionIndex) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4RefractV(FXMDVECTOR Incident, FXMDVECTOR Normal, FXMDVECTOR RefractionIndex) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4Orthogonal(FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4AngleBetweenNormalsEst(FXMDVECTOR N1, FXMDVECTOR N2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4AngleBetweenNormals(FXMDVECTOR N1, FXMDVECTOR N2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4AngleBetweenVectors(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV  XMDVector4Transform(FXMDVECTOR V, FXMDMATRIX M) noexcept;
    XMDOUBLE4* XM_CALLCONV XMDVector4TransformStream(_Out_writes_bytes_(sizeof(XMDOUBLE4) + OutputStride * (VectorCount - 1))
                                                         XMDOUBLE4*                            pOutputStream,
        _In_ size_t                                                                            OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE4) + InputStride * (VectorCount - 1)) const XMDOUBLE4* pInputStream,
        _In_ size_t                                                                            InputStride,
        _In_ size_t                                                                            VectorCount,
        _In_ FXMDMATRIX                                                                        M) noexcept;

    /****************************************************************************
     *
     * Matrix operations
     *
     ****************************************************************************/

    bool XM_CALLCONV XMDMatrixIsNaN(FXMDMATRIX M) noexcept;
    bool XM_CALLCONV XMDMatrixIsInfinite(FXMDMATRIX M) noexcept;
    bool XM_CALLCONV XMDMatrixIsIdentity(FXMDMATRIX M) noexcept;

    XMDMATRIX XM_CALLCONV XMDMatrixMultiply(FXMDMATRIX M1, CXMDMATRIX M2) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixMultiplyTranspose(FXMDMATRIX M1, CXMDMATRIX M2) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixTranspose(FXMDMATRIX M) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixInverse(_Out_opt_ XMDVECTOR* pDeterminant, _In_ FXMDMATRIX M) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixVectorTensorProduct(FXMDVECTOR V1, FXMDVECTOR V2) noexcept;
    XMDVECTOR XM_CALLCONV XMDMatrixDeterminant(FXMDMATRIX M) noexcept;

    _Success_(return) bool XM_CALLCONV
        XMDMatrixDecompose(_Out_ XMDVECTOR* outScale, _Out_ XMDVECTOR* outRotQuat, _Out_ XMDVECTOR* outTrans, _In_ FXMDMATRIX M) noexcept;

    XMDMATRIX XM_CALLCONV XMDMatrixIdentity() noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixSet(double m00,
        double                                m01,
        double                                m02,
        double                                m03,
        double                                m10,
        double                                m11,
        double                                m12,
        double                                m13,
        double                                m20,
        double                                m21,
        double                                m22,
        double                                m23,
        double                                m30,
        double                                m31,
        double                                m32,
        double                                m33) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixTranslation(double OffsetX, double OffsetY, double OffsetZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixTranslationFromVector(FXMDVECTOR Offset) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixScaling(double ScaleX, double ScaleY, double ScaleZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixScalingFromVector(FXMDVECTOR Scale) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixRotationX(double Angle) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixRotationY(double Angle) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixRotationZ(double Angle) noexcept;

    // Rotates about y-axis (Yaw), then x-axis (Pitch), then z-axis (Roll)
    XMDMATRIX XM_CALLCONV XMDMatrixRotationRollPitchYaw(double Pitch, double Yaw, double Roll) noexcept;

    // Rotates about y-axis (Angles.y), then x-axis (Angles.x), then z-axis (Angles.z)
    XMDMATRIX XM_CALLCONV XMDMatrixRotationRollPitchYawFromVector(FXMDVECTOR Angles) noexcept;

    XMDMATRIX XM_CALLCONV XMDMatrixRotationNormal(FXMDVECTOR NormalAxis, double Angle) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixRotationAxis(FXMDVECTOR Axis, double Angle) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixRotationQuaternion(FXMDVECTOR Quaternion) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixTransformation2D(FXMDVECTOR ScalingOrigin,
        double                                                 ScalingOrientation,
        FXMDVECTOR                                             Scaling,
        FXMDVECTOR                                             RotationOrigin,
        double                                                 Rotation,
        GXMDVECTOR                                             Translation) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixTransformation(FXMDVECTOR ScalingOrigin,
        FXMDVECTOR                                           ScalingOrientationQuaternion,
        FXMDVECTOR                                           Scaling,
        GXMDVECTOR                                           RotationOrigin,
        HXMDVECTOR                                           RotationQuaternion,
        HXMDVECTOR                                           Translation) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixAffineTransformation2D(FXMDVECTOR Scaling,
        FXMDVECTOR                                                   RotationOrigin,
        double                                                       Rotation,
        FXMDVECTOR                                                   Translation) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixAffineTransformation(FXMDVECTOR Scaling,
        FXMDVECTOR                                                 RotationOrigin,
        FXMDVECTOR                                                 RotationQuaternion,
        GXMDVECTOR                                                 Translation) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixReflect(FXMDVECTOR ReflectionPlane) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixShadow(FXMDVECTOR ShadowPlane, FXMDVECTOR LightPosition) noexcept;

    XMDMATRIX XM_CALLCONV XMDMatrixLookAtLH(FXMDVECTOR EyePosition, FXMDVECTOR FocusPosition, FXMDVECTOR UpDirection) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixLookAtRH(FXMDVECTOR EyePosition, FXMDVECTOR FocusPosition, FXMDVECTOR UpDirection) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixLookToLH(FXMDVECTOR EyePosition, FXMDVECTOR EyeDirection, FXMDVECTOR UpDirection) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixLookToRH(FXMDVECTOR EyePosition, FXMDVECTOR EyeDirection, FXMDVECTOR UpDirection) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveLH(double ViewWidth, double ViewHeight, double NearZ, double FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveRH(double ViewWidth, double ViewHeight, double NearZ, double FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveFovLH(double FovAngleY, double AspectRatio, double NearZ, double FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveFovRH(double FovAngleY, double AspectRatio, double NearZ, double FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveOffCenterLH(double ViewLeft,
        double                                                   ViewRight,
        double                                                   ViewBottom,
        double                                                   ViewTop,
        double                                                   NearZ,
        double                                                   FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixPerspectiveOffCenterRH(double ViewLeft,
        double                                                   ViewRight,
        double                                                   ViewBottom,
        double                                                   ViewTop,
        double                                                   NearZ,
        double                                                   FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixOrthographicLH(double ViewWidth, double ViewHeight, double NearZ, double FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixOrthographicRH(double ViewWidth, double ViewHeight, double NearZ, double FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixOrthographicOffCenterLH(double ViewLeft,
        double                                                    ViewRight,
        double                                                    ViewBottom,
        double                                                    ViewTop,
        double                                                    NearZ,
        double                                                    FarZ) noexcept;
    XMDMATRIX XM_CALLCONV XMDMatrixOrthographicOffCenterRH(double ViewLeft,
        double                                                    ViewRight,
        double                                                    ViewBottom,
        double                                                    ViewTop,
        double                                                    NearZ,
        double                                                    FarZ) noexcept;

    /****************************************************************************
     *
     * Quaternion operations
     *
     ****************************************************************************/

    bool XM_CALLCONV XMDQuaternionEqual(FXMDVECTOR Q1, FXMDVECTOR Q2) noexcept;
    bool XM_CALLCONV XMDQuaternionNotEqual(FXMDVECTOR Q1, FXMDVECTOR Q2) noexcept;

    bool XM_CALLCONV XMDQuaternionIsNaN(FXMDVECTOR Q) noexcept;
    bool XM_CALLCONV XMDQuaternionIsInfinite(FXMDVECTOR Q) noexcept;
    bool XM_CALLCONV XMDQuaternionIsIdentity(FXMDVECTOR Q) noexcept;

    XMDVECTOR XM_CALLCONV XMDQuaternionDot(FXMDVECTOR Q1, FXMDVECTOR Q2) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionMultiply(FXMDVECTOR Q1, FXMDVECTOR Q2) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionLengthSq(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionReciprocalLength(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionLength(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionNormalizeEst(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionNormalize(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionConjugate(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionInverse(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionLn(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionExp(FXMDVECTOR Q) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionSlerp(FXMDVECTOR Q0, FXMDVECTOR Q1, double t) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionSlerpV(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR T) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionSquad(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, GXMDVECTOR Q3, double t) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionSquadV(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, GXMDVECTOR Q3, HXMDVECTOR T) noexcept;
    void XM_CALLCONV      XMDQuaternionSquadSetup(_Out_ XMDVECTOR* pA,
        _Out_ XMDVECTOR*                                      pB,
        _Out_ XMDVECTOR*                                      pC,
        _In_ FXMDVECTOR                                       Q0,
        _In_ FXMDVECTOR                                       Q1,
        _In_ FXMDVECTOR                                       Q2,
        _In_ GXMDVECTOR                                       Q3) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionBaryCentric(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, double f, double g) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionBaryCentricV(FXMDVECTOR Q0, FXMDVECTOR Q1, FXMDVECTOR Q2, GXMDVECTOR F, HXMDVECTOR G) noexcept;

    XMDVECTOR XM_CALLCONV XMDQuaternionIdentity() noexcept;

    // Rotates about y-axis (Yaw), then x-axis (Pitch), then z-axis (Roll)
    XMDVECTOR XM_CALLCONV XMDQuaternionRotationRollPitchYaw(double Pitch, double Yaw, double Roll) noexcept;

    // Rotates about y-axis (Angles.y), then x-axis (Angles.x), then z-axis (Angles.z)
    XMDVECTOR XM_CALLCONV XMDQuaternionRotationRollPitchYawFromVector(FXMDVECTOR Angles) noexcept;

    XMDVECTOR XM_CALLCONV XMDQuaternionRotationNormal(FXMDVECTOR NormalAxis, double Angle) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionRotationAxis(FXMDVECTOR Axis, double Angle) noexcept;
    XMDVECTOR XM_CALLCONV XMDQuaternionRotationMatrix(FXMDMATRIX M) noexcept;

    void XM_CALLCONV XMDQuaternionToAxisAngle(_Out_ XMDVECTOR* pAxis, _Out_ double* pAngle, _In_ FXMDVECTOR Q) noexcept;

    /****************************************************************************
     *
     * Plane operations
     *
     ****************************************************************************/

    bool XM_CALLCONV XMDPlaneEqual(FXMDVECTOR P1, FXMDVECTOR P2) noexcept;
    bool XM_CALLCONV XMDPlaneNearEqual(FXMDVECTOR P1, FXMDVECTOR P2, FXMDVECTOR Epsilon) noexcept;
    bool XM_CALLCONV XMDPlaneNotEqual(FXMDVECTOR P1, FXMDVECTOR P2) noexcept;

    bool XM_CALLCONV XMDPlaneIsNaN(FXMDVECTOR P) noexcept;
    bool XM_CALLCONV XMDPlaneIsInfinite(FXMDVECTOR P) noexcept;

    XMDVECTOR XM_CALLCONV XMDPlaneDot(FXMDVECTOR P, FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDPlaneDotCoord(FXMDVECTOR P, FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDPlaneDotNormal(FXMDVECTOR P, FXMDVECTOR V) noexcept;
    XMDVECTOR XM_CALLCONV XMDPlaneNormalizeEst(FXMDVECTOR P) noexcept;
    XMDVECTOR XM_CALLCONV XMDPlaneNormalize(FXMDVECTOR P) noexcept;
    XMDVECTOR XM_CALLCONV XMDPlaneIntersectLine(FXMDVECTOR P, FXMDVECTOR LinePoint1, FXMDVECTOR LinePoint2) noexcept;
    void XM_CALLCONV      XMDPlaneIntersectPlane(_Out_ XMDVECTOR* pLinePoint1,
        _Out_ XMDVECTOR*                                     pLinePoint2,
        _In_ FXMDVECTOR                                      P1,
        _In_ FXMDVECTOR                                      P2) noexcept;

    // Transforms a plane given an inverse transpose matrix
    XMDVECTOR XM_CALLCONV XMDPlaneTransform(FXMDVECTOR P, FXMDMATRIX ITM) noexcept;

    // Transforms an array of planes given an inverse transpose matrix
    XMDOUBLE4* XM_CALLCONV XMDPlaneTransformStream(_Out_writes_bytes_(sizeof(XMDOUBLE4) + OutputStride * (PlaneCount - 1))
                                                       XMDOUBLE4*                             pOutputStream,
        _In_ size_t                                                                           OutputStride,
        _In_reads_bytes_(sizeof(XMDOUBLE4) + InputStride * (PlaneCount - 1)) const XMDOUBLE4* pInputStream,
        _In_ size_t                                                                           InputStride,
        _In_ size_t                                                                           PlaneCount,
        _In_ FXMDMATRIX                                                                       ITM) noexcept;

    XMDVECTOR XM_CALLCONV XMDPlaneFromPointNormal(FXMDVECTOR Point, FXMDVECTOR Normal) noexcept;
    XMDVECTOR XM_CALLCONV XMDPlaneFromPoints(FXMDVECTOR Point1, FXMDVECTOR Point2, FXMDVECTOR Point3) noexcept;

    /****************************************************************************
     *
     * Color operations
     *
     ****************************************************************************/

    bool XM_CALLCONV XMDColorEqual(FXMDVECTOR C1, FXMDVECTOR C2) noexcept;
    bool XM_CALLCONV XMDColorNotEqual(FXMDVECTOR C1, FXMDVECTOR C2) noexcept;
    bool XM_CALLCONV XMDColorGreater(FXMDVECTOR C1, FXMDVECTOR C2) noexcept;
    bool XM_CALLCONV XMDColorGreaterOrEqual(FXMDVECTOR C1, FXMDVECTOR C2) noexcept;
    bool XM_CALLCONV XMDColorLess(FXMDVECTOR C1, FXMDVECTOR C2) noexcept;
    bool XM_CALLCONV XMDColorLessOrEqual(FXMDVECTOR C1, FXMDVECTOR C2) noexcept;

    bool XM_CALLCONV XMDColorIsNaN(FXMDVECTOR C) noexcept;
    bool XM_CALLCONV XMDColorIsInfinite(FXMDVECTOR C) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorNegative(FXMDVECTOR C) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorModulate(FXMDVECTOR C1, FXMDVECTOR C2) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorAdjustSaturation(FXMDVECTOR C, double Saturation) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorAdjustContrast(FXMDVECTOR C, double Contrast) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorRGBToHSL(FXMDVECTOR rgb) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorHSLToRGB(FXMDVECTOR hsl) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorRGBToHSV(FXMDVECTOR rgb) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorHSVToRGB(FXMDVECTOR hsv) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorRGBToYUV(FXMDVECTOR rgb) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorYUVToRGB(FXMDVECTOR yuv) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorRGBToYUV_HD(FXMDVECTOR rgb) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorYUVToRGB_HD(FXMDVECTOR yuv) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorRGBToYUV_UHD(FXMDVECTOR rgb) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorYUVToRGB_UHD(FXMDVECTOR yuv) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorRGBToXYZ(FXMDVECTOR rgb) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorXYZToRGB(FXMDVECTOR xyz) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorXYZToSRGB(FXMDVECTOR xyz) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorSRGBToXYZ(FXMDVECTOR srgb) noexcept;

    XMDVECTOR XM_CALLCONV XMDColorRGBToSRGB(FXMDVECTOR rgb) noexcept;
    XMDVECTOR XM_CALLCONV XMDColorSRGBToRGB(FXMDVECTOR srgb) noexcept;

    /****************************************************************************
     *
     * Miscellaneous operations
     *
     ****************************************************************************/

    bool XMDVerifyCPUSupport() noexcept;

    XMDVECTOR XM_CALLCONV XMDFresnelTerm(FXMDVECTOR CosIncidentAngle, FXMDVECTOR RefractionIndex) noexcept;

    bool   XMDScalarNearEqual(double S1, double S2, double Epsilon) noexcept;
    double XMDScalarModAngle(double Value) noexcept;

    double XMDScalarSin(double Value) noexcept;
    double XMDScalarSinEst(double Value) noexcept;

    double XMDScalarCos(double Value) noexcept;
    double XMDScalarCosEst(double Value) noexcept;

    void XMDScalarSinCos(_Out_ double* pSin, _Out_ double* pCos, double Value) noexcept;
    void XMDScalarSinCosEst(_Out_ double* pSin, _Out_ double* pCos, double Value) noexcept;

    double XMDScalarASin(double Value) noexcept;
    double XMDScalarASinEst(double Value) noexcept;

    double XMDScalarACos(double Value) noexcept;
    double XMDScalarACosEst(double Value) noexcept;

    /****************************************************************************
     *
     * Templates
     *
     ****************************************************************************/

    template<uint32_t SwizzleX, uint32_t SwizzleY, uint32_t SwizzleZ, uint32_t SwizzleW>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle(FXMDVECTOR V) noexcept;

    namespace MathInternal
    {
#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
        template<uint32_t X, uint32_t Y, uint32_t Z, uint32_t W>
        constexpr int XMDPermuteCategory() noexcept
        {
            return (X < 4U && Y < 4U && Z < 4U && W < 4U)                                   ? 0 :
                   (X >= 4U && Y >= 4U && Z >= 4U && W >= 4U)                               ? 1 :
                   ((X & 3U) == 0U && (Y & 3U) == 1U && (Z & 3U) == 2U && (W & 3U) == 3U)   ? 2 :
                   ((Y == X + 1U) && (W == Z + 1U) && ((X & 1U) == 0U) && ((Z & 1U) == 0U)) ? 3 :
                                                                                              4;
        }

        template<uint32_t X, uint32_t Y, uint32_t Z, uint32_t W, int Category>
        struct XMDPermuteHelper;

        // Permutes that read every element from value1.
        template<uint32_t X, uint32_t Y, uint32_t Z, uint32_t W>
        struct XMDPermuteHelper<X, Y, Z, W, 0>
        {
            static XMDVECTOR XM_CALLCONV Permute(FXMDVECTOR value1, FXMDVECTOR) noexcept { return XMDVectorSwizzle<X, Y, Z, W>(value1); }
        };

        // Permutes that read every element from value2.
        template<uint32_t X, uint32_t Y, uint32_t Z, uint32_t W>
        struct XMDPermuteHelper<X, Y, Z, W, 1>
        {
            static XMDVECTOR XM_CALLCONV Permute(FXMDVECTOR, FXMDVECTOR value2) noexcept
            {
                return XMDVectorSwizzle<X - 4U, Y - 4U, Z - 4U, W - 4U>(value2);
            }
        };

        // Permutes that keep every element in its own lane.
        template<uint32_t X, uint32_t Y, uint32_t Z, uint32_t W>
        struct XMDPermuteHelper<X, Y, Z, W, 2>
        {
            static XMDVECTOR XM_CALLCONV Permute(FXMDVECTOR value1, FXMDVECTOR value2) noexcept
            {
                constexpr int blendMask
                    = static_cast<int>(((X >> 2U) & 1U) | (((Y >> 2U) & 1U) << 1U) | (((Z >> 2U) & 1U) << 2U) | (((W >> 2U) & 1U) << 3U));
                return _mm256_blend_pd(value1, value2, blendMask);
            }
        };

        // Permutes built from two aligned contiguous pairs.
        template<uint32_t X, uint32_t Y, uint32_t Z, uint32_t W>
        struct XMDPermuteHelper<X, Y, Z, W, 3>
        {
            static XMDVECTOR XM_CALLCONV Permute(FXMDVECTOR value1, FXMDVECTOR value2) noexcept
            {
                return _mm256_permute2f128_pd(value1, value2, (X / 2) | ((Z / 2) << 4));
            }
        };

        // Slow path fallback for permutes that do not map to a cheaper sequence.
        template<uint32_t X, uint32_t Y, uint32_t Z, uint32_t W>
        struct XMDPermuteHelper<X, Y, Z, W, 4>
        {
            static XMDVECTOR XM_CALLCONV Permute(FXMDVECTOR value1, FXMDVECTOR value2) noexcept
            {
                constexpr int halfControl0 = (X / 2) | ((Z / 2) << 4);
                constexpr int halfControl1 = (Y / 2) | ((W / 2) << 4);
                constexpr int laneControl  = static_cast<int>((X & 1U) | ((Y & 1U) << 1U) | ((Z & 1U) << 2U) | ((W & 1U) << 3U));
                const __m256d evenSources  = (halfControl0 == 0x10) ? value1 :
                                             (halfControl0 == 0x32) ? value2 :
                                                                      _mm256_permute2f128_pd(value1, value2, halfControl0);
                const __m256d oddSources   = (halfControl1 == halfControl0) ? evenSources :
                                             (halfControl1 == 0x10)         ? value1 :
                                             (halfControl1 == 0x32)         ? value2 :
                                                                              _mm256_permute2f128_pd(value1, value2, halfControl1);
                return _mm256_shuffle_pd(evenSources, oddSources, laneControl);
            }
        };

#elif defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
        template<uint32_t A, uint32_t B>
        inline v128_t XM_CALLCONV XMDPermutePair(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
        {
            const v128_t vA = (A < 4) ? V1.val[(A / 2) & 1] : V2.val[(A / 2) & 1];
            const v128_t vB = (B < 4) ? V1.val[(B / 2) & 1] : V2.val[(B / 2) & 1];
            return wasm_i64x2_shuffle(vA, vB, A & 1, 2 + (B & 1));
        }
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)
        template<uint32_t A, uint32_t B>
        inline float64x2_t XM_CALLCONV XMDPermutePair(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
        {
            const float64x2_t vA = (A < 4) ? V1.val[(A / 2) & 1] : V2.val[(A / 2) & 1];
            const float64x2_t vB = (B < 4) ? V1.val[(B / 2) & 1] : V2.val[(B / 2) & 1];
            if ((A & 1) == 0 && (B & 1) == 0)
                return vzip1q_f64(vA, vB);
            if ((A & 1) != 0 && (B & 1) != 0)
                return vzip2q_f64(vA, vB);
            if ((A & 1) != 0)
                return vextq_f64(vA, vB, 1);
            return (A / 2 == B / 2) ? vA : vcopyq_laneq_f64(vA, 1, vB, 1);
        }
#endif
    } // namespace MathInternal

    //------------------------------------------------------------------------------

    // General permute template
    template<uint32_t PermuteX, uint32_t PermuteY, uint32_t PermuteZ, uint32_t PermuteW>
    inline XMDVECTOR XM_CALLCONV XMDVectorPermute(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
    {
        static_assert(PermuteX <= 7, "PermuteX template parameter out of range");
        static_assert(PermuteY <= 7, "PermuteY template parameter out of range");
        static_assert(PermuteZ <= 7, "PermuteZ template parameter out of range");
        static_assert(PermuteW <= 7, "PermuteW template parameter out of range");
#if defined(_XM_DOUBLE_NO_INTRINSICS_)
        return XMDVectorPermute(V1, V2, PermuteX, PermuteY, PermuteZ, PermuteW);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
        return XMDVECTOR{ { MathInternal::XMDPermutePair<PermuteX, PermuteY>(V1, V2),
            MathInternal::XMDPermutePair<PermuteZ, PermuteW>(V1, V2) } };
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
        return MathInternal::XMDPermuteHelper<PermuteX,
            PermuteY,
            PermuteZ,
            PermuteW,
            MathInternal::XMDPermuteCategory<PermuteX, PermuteY, PermuteZ, PermuteW>()>::Permute(V1, V2);
#endif
    }

    // Special-case permute templates
    template<>
    constexpr XMDVECTOR XM_CALLCONV XMDVectorPermute<0, 1, 2, 3>(FXMDVECTOR V1, FXMDVECTOR) noexcept
    {
        return V1;
    }
    template<>
    constexpr XMDVECTOR XM_CALLCONV XMDVectorPermute<4, 5, 6, 7>(FXMDVECTOR, FXMDVECTOR V2) noexcept
    {
        return V2;
    }

    //------------------------------------------------------------------------------

    // General swizzle template
    template<uint32_t SwizzleX, uint32_t SwizzleY, uint32_t SwizzleZ, uint32_t SwizzleW>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle(FXMDVECTOR V) noexcept
    {
        static_assert(SwizzleX <= 3, "SwizzleX template parameter out of range");
        static_assert(SwizzleY <= 3, "SwizzleY template parameter out of range");
        static_assert(SwizzleZ <= 3, "SwizzleZ template parameter out of range");
        static_assert(SwizzleW <= 3, "SwizzleW template parameter out of range");

#if defined(_XM_DOUBLE_NO_INTRINSICS_)
        return XMDVectorSet(V.vector4_f64[SwizzleX], V.vector4_f64[SwizzleY], V.vector4_f64[SwizzleZ], V.vector4_f64[SwizzleW]);
#elif defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_) || defined(_XM_DOUBLE_WASM_SIMD_INTRINSICS_)
        return XMDVECTOR{ { MathInternal::XMDPermutePair<SwizzleX, SwizzleY>(V, V),
            MathInternal::XMDPermutePair<SwizzleZ, SwizzleW>(V, V) } };
#elif defined(_XM_DOUBLE_AVX2_INTRINSICS_)
        return _mm256_permute4x64_pd(V, _MM_SHUFFLE(SwizzleW, SwizzleZ, SwizzleY, SwizzleX));
#elif defined(_XM_DOUBLE_AVX_INTRINSICS_)
        constexpr int HalfControl0 = static_cast<int>((SwizzleX >> 1U) | ((SwizzleZ >> 1U) << 4U));
        constexpr int HalfControl1 = static_cast<int>((SwizzleY >> 1U) | ((SwizzleW >> 1U) << 4U));
        constexpr int LaneControl
            = static_cast<int>((SwizzleX & 1U) | ((SwizzleY & 1U) << 1U) | ((SwizzleZ & 1U) << 2U) | ((SwizzleW & 1U) << 3U));
        const __m256d EvenSources = (HalfControl0 == 0x10) ? V : _mm256_permute2f128_pd(V, V, HalfControl0);
        const __m256d OddSources  = (HalfControl1 == HalfControl0) ? EvenSources :
                                    (HalfControl1 == 0x10)         ? V :
                                                                     _mm256_permute2f128_pd(V, V, HalfControl1);
        return _mm256_shuffle_pd(EvenSources, OddSources, LaneControl);
#endif
    }

    // Specialized swizzles
    template<>
    constexpr XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 1, 2, 3>(FXMDVECTOR V) noexcept
    {
        return V;
    }

#if defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 0, 0>(FXMDVECTOR V) noexcept
    {
        return _mm256_broadcastsd_pd(_mm256_castpd256_pd128(V));
    }
#endif

#if defined(_XM_DOUBLE_AVX_INTRINSICS_) && !defined(_XM_DOUBLE_AVX2_INTRINSICS_)
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 0, 0>(FXMDVECTOR V) noexcept
    {
        return _mm256_permute_pd(_mm256_permute2f128_pd(V, V, 0x00), 0x0);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 1, 1, 1>(FXMDVECTOR V) noexcept
    {
        return _mm256_permute_pd(_mm256_permute2f128_pd(V, V, 0x00), 0xF);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<2, 2, 2, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_permute_pd(_mm256_permute2f128_pd(V, V, 0x11), 0x0);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<3, 3, 3, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_permute_pd(_mm256_permute2f128_pd(V, V, 0x11), 0xF);
    }
#endif

#if defined(_XM_DOUBLE_AVX_INTRINSICS_)
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<2, 3, 0, 1>(FXMDVECTOR V) noexcept
    {
        return _mm256_permute2f128_pd(V, V, 0x01);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 1, 0, 1>(FXMDVECTOR V) noexcept
    {
        const __m128d v = _mm256_castpd256_pd128(V);
        return _mm256_insertf128_pd(_mm256_castpd128_pd256(v), v, 1);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<2, 3, 2, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_permute2f128_pd(V, V, 0x11);
    }

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 2, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_movedup_pd(V);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 2, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x8);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 3, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x4);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 3, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0xC);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 1, 2, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x2);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 1, 3, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x6);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 1, 3, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0xE);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 0, 2, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x1);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 0, 2, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x9);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 0, 3, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x5);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 0, 3, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0xD);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 1, 2, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x3);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 1, 2, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0xB);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 1, 3, 2>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0x7);
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 1, 3, 3>(FXMDVECTOR V) noexcept
    {
        return _mm256_shuffle_pd(V, V, 0xF);
    }
#endif

#if defined(_XM_DOUBLE_ARM_NEON_INTRINSICS_)

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 0, 0>(FXMDVECTOR V) noexcept
    {
        const float64x2_t vt = vdupq_laneq_f64(V.val[0], 0);
        return XMDVECTOR{ { vt, vt } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 1, 1, 1>(FXMDVECTOR V) noexcept
    {
        const float64x2_t vt = vdupq_laneq_f64(V.val[0], 1);
        return XMDVECTOR{ { vt, vt } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<2, 2, 2, 2>(FXMDVECTOR V) noexcept
    {
        const float64x2_t vt = vdupq_laneq_f64(V.val[1], 0);
        return XMDVECTOR{ { vt, vt } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<3, 3, 3, 3>(FXMDVECTOR V) noexcept
    {
        const float64x2_t vt = vdupq_laneq_f64(V.val[1], 1);
        return XMDVECTOR{ { vt, vt } };
    }

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 0, 3, 2>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vextq_f64(V.val[0], V.val[0], 1), vextq_f64(V.val[1], V.val[1], 1) } };
    }

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 1, 0, 1>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { V.val[0], V.val[0] } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<2, 3, 2, 3>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { V.val[1], V.val[1] } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 0, 1, 0>(FXMDVECTOR V) noexcept
    {
        const float64x2_t vt = vextq_f64(V.val[0], V.val[0], 1);
        return XMDVECTOR{ { vt, vt } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<3, 2, 3, 2>(FXMDVECTOR V) noexcept
    {
        const float64x2_t vt = vextq_f64(V.val[1], V.val[1], 1);
        return XMDVECTOR{ { vt, vt } };
    }

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 1, 3, 2>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { V.val[0], vextq_f64(V.val[1], V.val[1], 1) } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 0, 2, 3>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vextq_f64(V.val[0], V.val[0], 1), V.val[1] } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<2, 3, 1, 0>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { V.val[1], vextq_f64(V.val[0], V.val[0], 1) } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<3, 2, 0, 1>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vextq_f64(V.val[1], V.val[1], 1), V.val[0] } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<3, 2, 1, 0>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vextq_f64(V.val[1], V.val[1], 1), vextq_f64(V.val[0], V.val[0], 1) } };
    }

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 2, 2>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vzip1q_f64(V.val[0], V.val[0]), vzip1q_f64(V.val[1], V.val[1]) } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 1, 3, 3>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vzip2q_f64(V.val[0], V.val[0]), vzip2q_f64(V.val[1], V.val[1]) } };
    }

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 0, 1, 1>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vzip1q_f64(V.val[0], V.val[0]), vzip2q_f64(V.val[0], V.val[0]) } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<2, 2, 3, 3>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vzip1q_f64(V.val[1], V.val[1]), vzip2q_f64(V.val[1], V.val[1]) } };
    }

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<0, 2, 0, 2>(FXMDVECTOR V) noexcept
    {
        const float64x2_t vt = vzip1q_f64(V.val[0], V.val[1]);
        return XMDVECTOR{ { vt, vt } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 3, 1, 3>(FXMDVECTOR V) noexcept
    {
        const float64x2_t vt = vzip2q_f64(V.val[0], V.val[1]);
        return XMDVECTOR{ { vt, vt } };
    }

    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<1, 2, 3, 0>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vextq_f64(V.val[0], V.val[1], 1), vextq_f64(V.val[1], V.val[0], 1) } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<2, 3, 0, 1>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { V.val[1], V.val[0] } };
    }
    template<>
    inline XMDVECTOR XM_CALLCONV XMDVectorSwizzle<3, 0, 1, 2>(FXMDVECTOR V) noexcept
    {
        return XMDVECTOR{ { vextq_f64(V.val[1], V.val[0], 1), vextq_f64(V.val[0], V.val[1], 1) } };
    }

#endif // _XM_DOUBLE_ARM_NEON_INTRINSICS_

    //------------------------------------------------------------------------------

    template<uint32_t Elements>
    inline XMDVECTOR XM_CALLCONV XMDVectorShiftLeft(FXMDVECTOR V1, FXMDVECTOR V2) noexcept
    {
        static_assert(Elements < 4, "Elements template parameter out of range");
        return XMDVectorPermute<Elements, (Elements + 1), (Elements + 2), (Elements + 3)>(V1, V2);
    }

    template<uint32_t Elements>
    inline XMDVECTOR XM_CALLCONV XMDVectorRotateLeft(FXMDVECTOR V) noexcept
    {
        static_assert(Elements < 4, "Elements template parameter out of range");
        return XMDVectorSwizzle<Elements & 3, (Elements + 1) & 3, (Elements + 2) & 3, (Elements + 3) & 3>(V);
    }

    template<uint32_t Elements>
    inline XMDVECTOR XM_CALLCONV XMDVectorRotateRight(FXMDVECTOR V) noexcept
    {
        static_assert(Elements < 4, "Elements template parameter out of range");
        return XMDVectorSwizzle<(4 - Elements) & 3, (5 - Elements) & 3, (6 - Elements) & 3, (7 - Elements) & 3>(V);
    }

    template<uint32_t VSLeftRotateElements, uint32_t Select0, uint32_t Select1, uint32_t Select2, uint32_t Select3>
    inline XMDVECTOR XM_CALLCONV XMDVectorInsert(FXMDVECTOR VD, FXMDVECTOR VS) noexcept
    {
        XMDVECTOR Control = XMDVectorSelectControl(Select0 & 1, Select1 & 1, Select2 & 1, Select3 & 1);
        return XMDVectorSelect(VD, XMDVectorRotateLeft<VSLeftRotateElements>(VS), Control);
    }

    /****************************************************************************
     *
     * Globals
     *
     ****************************************************************************/

    // The purpose of the following global constants is to prevent redundant
    // reloading of the constants when they are referenced by more than one
    // separate inline math routine called within the same function.  Declaring
    // a constant locally within a routine is sufficient to prevent redundant
    // reloads of that constant when that single routine is called multiple
    // times in a function, but if the constant is used (and declared) in a
    // separate math routine it would be reloaded.

    XMGLOBALCONST XMDVECTORF64 g_XMDIdentityR0    = { { { 1.0, 0.0, 0.0, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDIdentityR1    = { { { 0.0, 1.0, 0.0, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDIdentityR2    = { { { 0.0, 0.0, 1.0, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDIdentityR3    = { { { 0.0, 0.0, 0.0, 1.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegIdentityR0 = { { { -1.0, 0.0, 0.0, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegIdentityR1 = { { { 0.0, -1.0, 0.0, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegIdentityR2 = { { { 0.0, 0.0, -1.0, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegIdentityR3 = { { { 0.0, 0.0, 0.0, -1.0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDNegativeZero
        = { { { 0x8000000000000000ULL, 0x8000000000000000ULL, 0x8000000000000000ULL, 0x8000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDNegate3
        = { { { 0x8000000000000000ULL, 0x8000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDMaskXY
        = { { { 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL, 0x0000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDMask3
        = { { { 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDMaskX
        = { { { 0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDMaskY
        = { { { 0x0000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL, 0x0000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDMaskZ
        = { { { 0x0000000000000000ULL, 0x0000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDMaskW
        = { { { 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDOne             = { { { 1.0, 1.0, 1.0, 1.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDOne3            = { { { 1.0, 1.0, 1.0, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDZero            = { { { 0.0, 0.0, 0.0, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDTwo             = { { { 2.0, 2.0, 2.0, 2.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDFour            = { { { 4.0, 4.0, 4.0, 4.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDSix             = { { { 6.0, 6.0, 6.0, 6.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegativeOne     = { { { -1.0, -1.0, -1.0, -1.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDOneHalf         = { { { 0.5, 0.5, 0.5, 0.5 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegativeOneHalf = { { { -0.5, -0.5, -0.5, -0.5 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegativeTwoPi   = { { { -XMD_2PI, -XMD_2PI, -XMD_2PI, -XMD_2PI } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegativePi      = { { { -XMD_PI, -XMD_PI, -XMD_PI, -XMD_PI } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDHalfPi          = { { { XMD_PIDIV2, XMD_PIDIV2, XMD_PIDIV2, XMD_PIDIV2 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDPi              = { { { XMD_PI, XMD_PI, XMD_PI, XMD_PI } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDReciprocalPi    = { { { XMD_1DIVPI, XMD_1DIVPI, XMD_1DIVPI, XMD_1DIVPI } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDTwoPi           = { { { XMD_2PI, XMD_2PI, XMD_2PI, XMD_2PI } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDReciprocalTwoPi = { { { XMD_1DIV2PI, XMD_1DIV2PI, XMD_1DIV2PI, XMD_1DIV2PI } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDEpsilon
        = { { { 2.2204460492503131e-16, 2.2204460492503131e-16, 2.2204460492503131e-16, 2.2204460492503131e-16 } } };
    XMGLOBALCONST XMDVECTORI64 g_XMDInfinity = { { { 0x7FF0000000000000, 0x7FF0000000000000, 0x7FF0000000000000, 0x7FF0000000000000 } } };
    XMGLOBALCONST XMDVECTORI64 g_XMDQNaN     = { { { 0x7FF8000000000000, 0x7FF8000000000000, 0x7FF8000000000000, 0x7FF8000000000000 } } };
    XMGLOBALCONST XMDVECTORI64 g_XMDQNaNTest = { { { 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF } } };
    XMGLOBALCONST XMDVECTORI64 g_XMDAbsMask  = { { { 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF } } };
    XMGLOBALCONST XMDVECTORI64 g_XMDDblMin   = { { { 0x0010000000000000, 0x0010000000000000, 0x0010000000000000, 0x0010000000000000 } } };
    XMGLOBALCONST XMDVECTORI64 g_XMDDblMax   = { { { 0x7FEFFFFFFFFFFFFF, 0x7FEFFFFFFFFFFFFF, 0x7FEFFFFFFFFFFFFF, 0x7FEFFFFFFFFFFFFF } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDNegOneMask
        = { { { 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNoFraction = { { { 4503599627370496.0, 4503599627370496.0, 4503599627370496.0, 4503599627370496.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegateX    = { { { -1.0, 1.0, 1.0, 1.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegateY    = { { { 1.0, -1.0, 1.0, 1.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegateZ    = { { { 1.0, 1.0, -1.0, 1.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDNegateW    = { { { 1.0, 1.0, 1.0, -1.0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDSelect0101 = { { { XMD_SELECT_0, XMD_SELECT_1, XMD_SELECT_0, XMD_SELECT_1 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDSelect1010 = { { { XMD_SELECT_1, XMD_SELECT_0, XMD_SELECT_1, XMD_SELECT_0 } } };
    XMGLOBALCONST XMDVECTORI64 g_XMDOneHalfMinusEpsilon
        = { { { 0x3FDFFFFFFFFFFFFD, 0x3FDFFFFFFFFFFFFD, 0x3FDFFFFFFFFFFFFD, 0x3FDFFFFFFFFFFFFD } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDSelect1000  = { { { XMD_SELECT_1, XMD_SELECT_0, XMD_SELECT_0, XMD_SELECT_0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDSelect1100  = { { { XMD_SELECT_1, XMD_SELECT_1, XMD_SELECT_0, XMD_SELECT_0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDSelect1110  = { { { XMD_SELECT_1, XMD_SELECT_1, XMD_SELECT_1, XMD_SELECT_0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDSelect1011  = { { { XMD_SELECT_1, XMD_SELECT_0, XMD_SELECT_1, XMD_SELECT_1 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDFlipY       = { { { 0, 0x8000000000000000ULL, 0, 0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDFlipZ       = { { { 0, 0, 0x8000000000000000ULL, 0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDFlipW       = { { { 0, 0, 0, 0x8000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDFlipYZ      = { { { 0, 0x8000000000000000ULL, 0x8000000000000000ULL, 0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDFlipZW      = { { { 0, 0, 0x8000000000000000ULL, 0x8000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDFlipYW      = { { { 0, 0x8000000000000000ULL, 0, 0x8000000000000000ULL } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDFixUnsigned = { { { 32768.0 * 65536.0 * 65536.0 * 65536.0,
        32768.0 * 65536.0 * 65536.0 * 65536.0,
        32768.0 * 65536.0 * 65536.0 * 65536.0,
        32768.0 * 65536.0 * 65536.0 * 65536.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDMaxInt      = { { { 65536.0 * 65536.0 * 65536.0 * 32768.0 - 1024.0,
        65536.0 * 65536.0 * 65536.0 * 32768.0 - 1024.0,
        65536.0 * 65536.0 * 65536.0 * 32768.0 - 1024.0,
        65536.0 * 65536.0 * 65536.0 * 32768.0 - 1024.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDMaxUInt     = { { { 65536.0 * 65536.0 * 65536.0 * 65536.0 - 2048.0,
        65536.0 * 65536.0 * 65536.0 * 65536.0 - 2048.0,
        65536.0 * 65536.0 * 65536.0 * 65536.0 - 2048.0,
        65536.0 * 65536.0 * 65536.0 * 65536.0 - 2048.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDUnsignedFix = { { { 32768.0 * 65536.0 * 65536.0 * 65536.0,
        32768.0 * 65536.0 * 65536.0 * 65536.0,
        32768.0 * 65536.0 * 65536.0 * 65536.0,
        32768.0 * 65536.0 * 65536.0 * 65536.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDsrgbScale   = { { { 12.92, 12.92, 12.92, 1.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDsrgbA       = { { { 0.055, 0.055, 0.055, 0.0 } } };
    XMGLOBALCONST XMDVECTORF64 g_XMDsrgbA1      = { { { 1.055, 1.055, 1.055, 1.0 } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDNegInfinity
        = { { { 0xFFF0000000000000ULL, 0xFFF0000000000000ULL, 0xFFF0000000000000ULL, 0xFFF0000000000000ULL } } };
    XMGLOBALCONST XMDVECTORU64 g_XMDNegQNaN
        = { { { 0xFFF8000000000000ULL, 0xFFF8000000000000ULL, 0xFFF8000000000000ULL, 0xFFF8000000000000ULL } } };

    /****************************************************************************
     *
     * Implementation
     *
     ****************************************************************************/

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4068 4214 4204 4365 4616 4640 6001 6101)
    // C4068/4616: ignore unknown pragmas
    // C4214/4204: nonstandard extension used
    // C4365/4640: Off by default noise
    // C6001/6101: False positives
#endif

#ifdef _PREFAST_
#pragma prefast(push)
#pragma prefast(disable : 25000, "FXMDVECTOR is 32 bytes")
#pragma prefast(disable : 26495, "Union initialization confuses /analyze")
#endif

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#pragma clang diagnostic ignored "-Wunsafe-buffer-usage"
#endif

    //------------------------------------------------------------------------------

    namespace MathInternal
    {
        // For exponents 0 to 63 both the scale and its reciprocal are normal.
        // Adjust the exponent of 1.0 directly to avoid an integer conversion and divide.
        template<bool Divide>
        inline double XMDConversionScale(uint32_t Exponent) noexcept
        {
            const uint64_t One    = 0x3FF0000000000000ULL;
            const uint64_t Offset = static_cast<uint64_t>(Exponent) << 52;
            const uint64_t Bits   = Divide ? One - Offset : One + Offset;
            double         Scale;
            memcpy(&Scale, &Bits, sizeof(Scale));
            return Scale;
        }
    } // namespace MathInternal

    //------------------------------------------------------------------------------

    inline XMDVECTOR XM_CALLCONV XMDVectorSetBinaryConstant(uint32_t C0, uint32_t C1, uint32_t C2, uint32_t C3) noexcept
    {
        return XMDVectorSet(static_cast<double>(C0 & 1),
            static_cast<double>(C1 & 1),
            static_cast<double>(C2 & 1),
            static_cast<double>(C3 & 1));
    }

    //------------------------------------------------------------------------------

    inline XMDVECTOR XM_CALLCONV XMDVectorSplatConstant(int32_t IntConstant, uint32_t DivExponent) noexcept
    {
        assert(IntConstant >= -16 && IntConstant <= 15);
        assert(DivExponent < 64);
        const double Scale = MathInternal::XMDConversionScale<true>(DivExponent);
        return XMDVectorReplicate(static_cast<double>(IntConstant) * Scale);
    }

    //------------------------------------------------------------------------------

    inline XMDVECTOR XM_CALLCONV XMDVectorSplatConstantInt(int32_t IntConstant) noexcept
    {
        assert(IntConstant >= -16 && IntConstant <= 15);
        return XMDVectorReplicateInt(static_cast<uint64_t>(static_cast<int64_t>(IntConstant)));
    }

#include "DirectXMathDoubleConvert.inl"
#include "DirectXMathDoubleVector.inl"
#include "DirectXMathDoubleMatrix.inl"
#include "DirectXMathDoubleMisc.inl"

#ifdef __clang__
#pragma clang diagnostic pop
#endif
#ifdef _PREFAST_
#pragma prefast(pop)
#endif

#ifdef _MSC_VER
#pragma warning(pop)
#endif

} // namespace DirectX
