# Double-precision implementation notes

`DirectXMathDouble.h` adds four-component binary64 vectors and 4x4 matrices in the
`DirectX` namespace. The float API remains available in the same translation unit.
The minimum language standard is C++11.

## Configuration and ABI

The double backend follows the float configuration. AArch64 uses two NEON
registers, native WebAssembly SIMD128 uses two 128-bit vectors, and AVX uses
one 256-bit register. Other targets use scalar doubles.
AVX2 and FMA are enabled only when enabled for float. Defining
`_XM_DOUBLE_NO_INTRINSICS_` selects scalar doubles while retaining the float SIMD
backend. `_XM_NO_INTRINSICS_` selects scalar implementations for both APIs.
`_XM_DOUBLE_NO_XMDVECTOR_OVERLOADS_` disables the double vector operators; the
float `_XM_NO_XMVECTOR_OVERLOADS_` switch also disables them.

`XMDVECTOR` is 32 bytes and aligned to 8 bytes for scalar, 16 for NEON or
WebAssembly SIMD128, and 32 for AVX.
`XMDMATRIX` is 128 bytes with the same alignment as `XMDVECTOR`. Do not exchange
these types across translation units built with different backend flags. Use
`XMDOUBLE*` storage types for persistent data or interfaces. The `A` storage
variants are always 32-byte aligned. Before C++17, ordinary dynamic allocation
does not necessarily supply that alignment; use a suitable aligned allocator.

The `FXMDVECTOR`, `GXMDVECTOR`, `HXMDVECTOR`, and `CXMDVECTOR` aliases preserve
DirectXMath's register-passing conventions, adjusted for the larger vector.
An AArch64 matrix is passed by reference because its eight vector registers
exceed the homogeneous aggregate limit. `XMDVerifyCPUSupport` checks the backend
selected in its translation unit. An AVX build checks CPU features and OS support
for saving YMM state. A baseline build selects scalar doubles on x86 and returns
true. Applications dispatching to separately compiled AVX code must check its
required features and OS state in their baseline entry point before calling it.

For WebAssembly, use `-msimd128` to select native SIMD in both headers.
An Emscripten build with `-msimd128 -mavx` instead uses AVX compatibility
intrinsics. Both modes require SIMD128 in the runtime. WebAssembly validates
the module before execution, so `XMDVerifyCPUSupport` returns true.

## Numerical behavior

- SVML is the only optional vector math provider. It follows the float
  `_XM_SVML_INTRINSICS_` selection and requires AVX; opt out with
  `_XM_DISABLE_INTEL_SVML_`. No Apple simd, SLEEF, or ArmPL headers are included.
- Without SVML, SIMD sine and cosine use fdlibm-derived coefficients and split
  range reduction for bounded inputs. The source preserves the fdlibm notice.
  Large and non-finite inputs use the scalar sine and cosine paths. Other
  transcendental functions use scalar C math calls per lane. This limits throughput, particularly
  on x86. Float polynomial coefficients cannot simply be promoted to binary64
  without losing the precision expected of this API.
- Scalar trigonometric functions use the C math library. On 32-bit Windows,
  sine, cosine, and tangent reduce the argument to a quadrant before calling
  the CRT. The large-angle reduction uses a 1280-bit fixed-point value of
  2/π to preserve phase across the binary64 exponent range. Scalar `ASin` and
  `ACos` clamp out-of-domain finite values as their float counterparts do. Vector
  `ASin` and `ACos` follow the selected math provider, including NaN for values outside
  the domain in the C math fallback.
- `Est` functions use full-precision operations on all backends. Reciprocal,
  reciprocal square root, and square root estimates are aliases of their regular
  forms. Normalize estimates may differ through operation ordering. The API does
  not promise an estimate speedup or a correctly rounded transcendental result.
- SIMD multiply-add can be fused. Results need not be bit-identical between
  backends. Three-component dot products use `(x + y) + z` after multiplying each
  component, matching the float association.
- AVX `Min` and `Max` select their second operand for unordered comparisons;
  NEON and WebAssembly SIMD128 propagate NaN. AVX `Saturate(NaN)` is zero, matching float
  SSE, while scalar, NEON and WebAssembly SIMD128 saturation propagate NaN. Consequently degenerate
  Fresnel inputs and NaN color channels can also differ between backends.
- Signed integer conversions return zero for NaN on NEON and `INT64_MIN` on
  scalar, AVX and WebAssembly SIMD128. Finite overflow is saturated. Signed zero and NaN payload behavior
  of arithmetic is backend-dependent; integer loads, stores, selects, swizzles,
  and permutes preserve bits. `Sin(-0)` preserves the sign in the built-in path.
- `XMDScalarModAngle` returns angles strictly between `-pi` and `pi` unchanged,
  preserving signed zero and tiny angles. Other inputs use remainder reduction
  with the endpoint convention `[-pi, pi)`.
- `XMDColorHSVToRGB` preserves alpha and returns NaN for each RGB channel when
  the hue is non-finite or scaling it by six would overflow binary64.

## Differences from the float implementation

The API order, declarations, storage types, and composite formulas follow float.
Shared double vector operations implement some functions that float spells out
separately for scalar, NEON, and SSE. Repeated comparison-mask reductions,
replicated square roots, and permutation dispatch remain private helpers.

Lengths, normalized-dot angles, and quaternion interpolation compute expensive
operations once when all four lanes contain the same value. Slerp uses scalar
weights and `sqrt((1-c)*(1+c))` to retain precision near identity without FMA;
its linear fallback begins at `c >= 1-1e-15`. Quaternion logarithm retains its
separate endpoint bound. Quaternion exponential computes its replicated angle
once. Color transfer functions retain an all-linear early exit and evaluate
nonlinear RGB powers without evaluating alpha.

Matrix decomposition keeps the float dimensionless shear tolerance (`1e-4` for
the squared determinant error). It additionally rescales extreme finite rows
before normalization, treats only exact zero scale as degenerate, and rejects
non-finite input. These changes preserve small and large binary64 scales. Matrix
inverse retains the float cofactor construction, with one reciprocal determinant
calculation; singular matrices retain the float special-value behavior.

Stream functions accept arbitrary valid strides and unaligned storage. NEON
retains pair batching for packed 2D/3D coordinate and normal streams. AVX streams
that write four components use one output vector at a time with explicit memory
broadcasts. The float non-temporal stores, prefetch schedules, and SSE packing
are not carried over. Packed three-component AVX streams retain their dedicated
packing path. Project and unproject streams compose their matrix once and batch
packed inputs on NEON and AVX. Unproject applies the viewport mapping before the
transform. Project applies it after the homogeneous divide. Three-element integer
loads read exactly three elements, including the aligned form. Two- and
three-element integer stores convert only the used components.
