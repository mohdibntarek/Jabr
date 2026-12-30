# Matrices and vectors

The C++ wrapper provides two owned dynamic types, `Matrix<T>` and `Vector<T>`,
generic over `float`, `double`, `std::complex<float>` and
`std::complex<double>`. Matrices are always dense, contiguous and
**row-major**; indices are **0-based** and use the signed `Index` type
(`std::ptrdiff_t`).

## Matrix construction and access

| API | Behavior |
|---|---|
| `Matrix()` | Empty `0 × 0` matrix. |
| `Matrix(rows, cols)` | Allocate a zeroed `rows × cols` matrix; negative dimensions throw `std::invalid_argument`. |
| `Matrix(std::initializer_list<std::initializer_list<T>> rows)` | Nested initializer-list construction, e.g. `MatrixF64 A = {{1, 2}, {3, 4}};`; ragged rows throw `std::invalid_argument`. |
| `Matrix(const Matrix<U>&)` | Converting copy construction when `U` converts to `T`. |
| `Matrix::zeros(rows, cols)` | Zero matrix. |
| `Matrix::ones(rows, cols)` | Matrix of ones. |
| `Matrix::constant(rows, cols, value)` | Matrix filled with `value`. |
| `Matrix::identity(n)` | `n × n` identity matrix. |

| Accessor / method | Meaning |
|---|---|
| `rows()`, `cols()`, `size()`, `empty()` | Dimensions (rows × cols), element count, emptiness. |
| `data()`, `data()` const | Pointer to the contiguous row-major storage. |
| `operator()(i, j)` | Element access; `assert`-checked in debug builds and unchecked in release builds. |
| `resize(rows, cols)` | Reallocate and zero the matrix (negative dimensions throw). |
| `fill(value)`, `fillZero()` | Fill all elements. |
| `transpose()`, `adjoint()`, `conjugate()` | Return row-major copies. `adjoint()` is the conjugate transpose. |
| `transposeInPlace()` | Replace the matrix with its transpose; returns `*this`. |
| `norm()` | Frobenius/Euclidean norm as `Real` (`float` for `f32`/`c32`, `double` for `f64`/`c64`). |
| `dot(other)` | Conjugating dot product of the flattened matrices; throws `std::invalid_argument` on shape mismatch. |
| `cholesky()`, `ldlt()`, `lu()`, `qr(bool pivot = false)`, `lq()` | Julia `LinearAlgebra`-style factor objects (see [factorizations](factorizations.md)). |
| `solve(b)`, `det()`, `inv()` | LU-based square solves, determinant and inverse. |

```cpp
#include <jabr/jabr.hpp>

using namespace jabr;

MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
MatrixF64 Z = MatrixF64::zeros(2, 3);
MatrixF64 I = MatrixF64::identity(3);
MatrixF64 B = A;
B(1, 2) = 9.0;
std::cout << A.rows() << "x" << A.cols() << " " << A(0, 1) << "\n"; // 2x3 2
std::cout << A.transpose()(2, 1) << "\n";                           // 6
```

`transpose()`, `adjoint()` and `conjugate()` return new matrices rather than
views. For column-major buffers, zero-copy views, strided operands, packed
triangles and band storage, call the C ABI directly via `native/include/jabr.h`;
the high-level `Matrix<T>` type is a row-major owned matrix.

## Arithmetic and products

Operators are provided as free functions in namespace `jabr`:

| Expression | Meaning |
|---|---|
| `A + B`, `A - B`, `-A` | Elementwise arithmetic; shape mismatches throw `std::invalid_argument`. |
| `A += B`, `A -= B` | In-place elementwise updates. |
| `A * s`, `s * A`, `A / s` | Scalar multiplication/division (also `*=` and `/=`). |
| `A * B` | Matrix product via the per-thread default `Workspace<T>` (dense GEMM). |
| `A * x` | Matrix-vector product via the default workspace, returning `Vector<T>`. |
| `A.norm()`, `x.norm()` | Euclidean/Frobenius norm. |
| `A.dot(B)`, `x.dot(y)` | Conjugating dot product (`dotc`) over flattened elements. |

```cpp
MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
MatrixF64 B = {{1, 0}, {0, 1}, {1, 1}};
MatrixF64 C = A * B;                    // 2x2: [[4, 5], [10, 11]]
MatrixF64 D = A * A.transpose();        // [[14, 32], [32, 77]]
MatrixF64 E = 2.0 * A;
MatrixF64 F = A + MatrixF64::zeros(2, 3);
```

Use an explicit `Workspace<T>` for BLAS calls, thread control or custom
factorization options; see [operations and BLAS](operations.md).

## Vectors

`Vector<T>` is a dynamic column vector (a contiguous `std::vector<T>`):

| API | Behavior |
|---|---|
| `Vector()` | Empty vector. |
| `Vector(n)` | Zero vector of length `n`; negative sizes throw. |
| `Vector(std::initializer_list<T>)` | `VectorF64 x = {1, 2, 3};`. |
| `Vector(const std::vector<T>&)` | Copy a `std::vector`. |
| `Vector(const Matrix<T>&)` | Copy a matrix with exactly one column; otherwise throws `std::invalid_argument`. |
| `size()`, `empty()`, `data()` | Length, emptiness and contiguous storage. |
| `operator()(i, j)` and `operator[](i)` | Element access (0-based; `assert`-checked). |
| `resize(n)`, `fill(value)`, `fillZero()` | Size and fill operations. |
| `norm()`, `normalize()`, `dot(other)` | Norm, normalized copy and conjugating dot product. |
| `x += y`, `x -= y`, `-x`, `x * s`, `s * x`, `x / s` | Elementwise arithmetic; mismatched sizes throw. |

```cpp
VectorF64 x = {1, 2, 3};
VectorF64 y = {4, 5, 6};
double d = x.dot(y);        // 32
double n = x.norm();        // 3.7416573867739413
VectorF64 u = x.normalize();
VectorF64 z = x + y;
MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
VectorF64 Ax = A * x;       // {14, 32}
```

Vectors are dense and contiguous. For strided vectors (including negative
strides) or advanced BLAS-1/2 band and packed routines, use the
[`Workspace` methods](operations.md) or the C ABI with explicit descriptors.
`jabr::Vector<T>` converts to matrix descriptors with stride 1 for all
workspace operations.

## Complex scalars

`MatrixC32`/`MatrixC64` are `Matrix<std::complex<float>>` and
`Matrix<std::complex<double>>`; `VectorC32`/`VectorC64` are the matching
vectors. The header static-asserts that `std::complex<float>` and
`std::complex<double>` match the C ABI `c32`/`c64` layout.

```cpp
#include <complex>

MatrixC64 H = {
    {{2.0, 0.0}, {1.0, 1.0}},
    {{1.0, -1.0}, {3.0, 0.0}},
};
MatrixC64 Hh = H.adjoint(); // conjugate transpose
std::cout << Hh(1, 1) << "\n"; // (3,0)
```

For a real-valued complex operation, operators and accessors use standard
`std::complex` functions (`std::conj`, `std::real`, `std::imag`).

## Aliases and helper types

```cpp
using MatrixF32 = Matrix<float>;
using MatrixF64 = Matrix<double>;
using MatrixC32 = Matrix<std::complex<float>>;
using MatrixC64 = Matrix<std::complex<double>>;
using VectorF32 = Vector<float>;
using VectorF64 = Vector<double>;
using VectorC32 = Vector<std::complex<float>>;
using VectorC64 = Vector<std::complex<double>>;
```

`jabr::Op` is also provided for BLAS operand transformations: `Op::N` (none),
`Op::T` (transpose), `Op::J` (conjugate) and `Op::C` (conjugate transpose).

## Structured and packed storage

The high-level C++ wrapper exposes dense `Matrix<T>` and `Vector<T>` only.
Structured BLAS operations are selected by flags on `Workspace` methods
(`upper`/`lower`, `hermitian`, `conjA`, `unit`, `sideLeft`) for dense matrices.
Packed symmetric/Hermitian/triangular and band matrices, arbitrary strided
views, and column-major storage are available through the C ABI in
`native/include/jabr.h`; see the [C ABI conventions](../capi.md#conventions)
for the storage layouts. `jabr::Error` is thrown for invalid dimensions and
status failures; C++ standard exceptions (`std::invalid_argument`) are used for
local shape checks in arithmetic and constructors.
