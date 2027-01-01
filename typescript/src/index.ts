/** Jabr for TypeScript and JavaScript (WASI frontend + native C ABI backend). */

export {
  loadJabr,
  createJabr,
  initJabr,
  Jabr,
  Workspace,
  DenseFactorization,
  CholeskyFactor,
  LDLTFactor,
  LUFactor,
  QRFactor,
  LQFactor,
  EigenFactor,
  SVDFactor,
  type LoadOptions,
  type OperationOptions,
  type WorkspaceLike,
} from "./jabr.js";

export {
  SparseMatrixCSC,
  SparseMatrixCSC as SparseCSC,
  SparseFactorization,
  SparseCholeskyFactor,
  SparseLDLTFactor,
  SparseLUFactor,
  SparseQRFactor,
  type SparseMatrixOptions,
  type SparseCSCInput,
  type SparseFactorOptions,
  type SparseFactorInput,
} from "./sparse.js";

export { NumpyAPI, NumpyLinalgAPI, type NumpyArrayOptions } from "./numpy.js";

export {
  MatrixLike,
  JabrMatrix,
  RowMajorMatrix,
  ColMajorMatrix,
  JabrVector,
  OpView,
  TriangularView,
  SymmetricView,
  allocateMatrix,
  allocateVector,
  matrixFromNested,
  matrixFromFlat,
  makeOpView,
  materializeMatrixLike,
  isMatrixLike,
  isJabrVector,
  matrixFromRef,
  type MatrixOptions,
} from "./matrix.js";

// NumPy/ndarray-style alias: 2-D arrays are JabrMatrix instances with the
// NumPy conveniences added by MatrixLike; 1-D arrays are JabrVector.
export { JabrMatrix as ndarray } from "./matrix.js";

export {
  PackedMatrix,
  PackedSymmetric,
  PackedHermitian,
  PackedTriangular,
  packedLength,
  isPacked,
} from "./packed.js";

export { BLAS } from "./blas.js";

export {
  JabrError,
  NativeUnavailable,
  DimensionMismatch,
  InvalidArgument,
  InvalidThreadCount,
  OutOfMemory,
  LinAlgError,
  SingularError,
  PosDefError,
  ConvergenceError,
  statusName,
} from "./errors.js";

export {
  SUPPORTED_DTYPES,
  isComplex,
  components,
  componentBytes,
  elementBytes,
  realBytes,
  realDtype,
  toComplex,
  promoteDtype,
  type Dtype,
  type RealDtype,
  type Complex,
  type ScalarValue,
  type LayoutName,
  type MatRef,
  type VecRef,
  type SparseCscRef,
} from "./types.js";
