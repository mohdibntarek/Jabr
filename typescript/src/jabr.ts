/** High-level Julia-like interface to Jabr (matrices, operations, BLAS, factorizations). */

import {
  ABI,
  type Arg,
  type CallOptions,
  type NativeRuntime,
  type Runtime,
  type WasmExports,
  type WasmRuntime,
} from "./abi.js";
import {
  JabrError,
  NativeUnavailable,
  InvalidArgument,
  InvalidThreadCount,
  DimensionMismatch,
  SingularError,
  PosDefError,
  ConvergenceError,
  boolOpt,
  checkOptions,
  checkStatus,
  errorFromStatus,
} from "./errors.js";
import {
  type Complex,
  type Dtype,
  type LayoutCode,
  type LayoutName,
  type MatRef,
  type RealDtype,
  type RealTypedArray,
  type ScalarValue,
  type VecRef,
  absScalar,
  addScalar,
  componentBytes,
  components,
  conjValue,
  divScalar,
  elementBytes,
  isComplex,
  isComplexValue,
  isOneScalar,
  isZeroScalar,
  mulScalar,
  negScalar,
  normalizeDiag,
  normalizeOp,
  normalizeSide,
  normalizeUplo,
  promoteDtype,
  readScalarAt,
  realBytes,
  realDtype,
  spanElements,
  subScalar,
  toComplex,
  unitComplex,
  typedArrayFor,
  validateShape,
  writeScalarAt,
} from "./types.js";
import {
  type DenseInfo,
  type JabrOwner,
  type MatrixLike,
  type MatrixOptions,
  type SymInfo,
  type TriInfo,
  ColMajorMatrix,
  JabrMatrix,
  JabrVector,
  RowMajorMatrix,
  SymmetricView,
  TriangularView,
  allocateMatrix,
  allocateVector,
  copyAsDtypeMatrix,
  copyAsDtypeVector,
  isJabrVector,
  isMatrixLike,
  layoutCode,
  makeOpView,
  materializeMatrixLike,
  matrixFromFlat,
  matrixFromNested,
  OpView,
} from "./matrix.js";
import { createBLAS, type BLAS } from "./blas.js";
import { computeNorm, createNumpy, type NumpyAPI } from "./numpy.js";
import {
  PackedMatrix,
  PackedSymmetric,
  PackedHermitian,
  PackedTriangular,
  isPacked,
  rankUpdate as packedRankUpdate,
} from "./packed.js";
import {
  SparseMatrixCSC,
  SparseFactorization,
  SparseCholeskyFactor,
  SparseLDLTFactor,
  SparseLUFactor,
  SparseQRFactor,
  type SparseFactorOptions,
  type SparseMatrixOptions,
} from "./sparse.js";

declare const __dirname: string | undefined;

function moduleBaseUrl(): URL | undefined {
  try {
    const meta = import.meta as any;
    if (meta && typeof meta.url === "string" && meta.url) return new URL(".", meta.url);
  } catch {
    // not ESM
  }
  if (typeof __dirname === "string") {
    let p = __dirname.replace(/\\/g, "/");
    if (/^[A-Za-z]:\//.test(p)) p = "/" + p;
    else if (!p.startsWith("/")) p = "/" + p;
    const encoded = p
      .split("/")
      .map((seg, i) => (i === 0 ? "" : encodeURIComponent(seg)))
      .join("/");
    try {
      return new URL("file://" + encoded + "/");
    } catch {
      return undefined;
    }
  }
  return undefined;
}

async function fileUrlToPath(url: URL | string): Promise<string> {
  const u = typeof url === "string" ? new URL(url) : url;
  if (u.protocol === "file:") {
    try {
      const spec = "node:url";
      const urlMod = await import(/* @vite-ignore */ spec);
      if (urlMod && typeof urlMod.fileURLToPath === "function") return urlMod.fileURLToPath(u);
    } catch {
      // fall through to manual decoding
    }
  }
  let p = decodeURIComponent(u.pathname);
  if (/^\/[A-Za-z]:\//.test(p)) p = p.slice(1);
  return p;
}

export interface LoadOptions {
  /** Load the WASI module for frontend/any-JS use, or the native C ABI for backend use. */
  target?: "frontend" | "backend" | "auto";
  /** Alias for `target`. */
  mode?: "frontend" | "backend" | "auto";
  /** Backend shared library path (`libjabr.so`, `.dylib`, `.dll`); defaults to JABR_LIB or auto-discovery. */
  library?: string;
  /** Frontend WASM bytes/URL/Response/module; defaults to the bundled `jabr.wasm`. */
  wasm?: Uint8Array | ArrayBuffer | WebAssembly.Module | Response | URL | string;
  /** Also accept a pre-instantiated WebAssembly instance (frontend only). */
  instance?: WebAssembly.Instance;
  /** Default thread count used by BLAS-3 calls (default 1). */
  threads?: number;
  /** Maximum cached workspace threads (grows automatically when `threads` rises). */
  maxThreads?: number;
  /** Build libjabr with Zig automatically in backend mode if it is missing (default true). */
  autoBuild?: boolean;
  /**
   * Zig executable for automatic native builds (default JABR_ZIG, else the
   * pinned Zig release, downloaded once; `zig` on PATH with JABR_ZIG_DOWNLOAD=0).
   */
  zig?: string;
  /** Comma-separated scalar type list passed to `zig build` (default `all`). */
  types?: string;
  /** Koffi-compatible FFI override (reserved for custom backends). */
  ffi?: unknown;
}

export interface OperationOptions {
  threads?: number;
  ws?: Workspace;
  check?: boolean;
  upper?: boolean;
  uplo?: "U" | "L" | string | boolean;
  pivot?: boolean;
  full?: boolean;
  herm?: boolean;
  /** eigen/eigvals: `true` for the Hermitian solver, `false` for the general one. */
  hermitian?: boolean;
}

export interface WorkspaceLike {
  dtype: Dtype;
  maxThreads: number;
  readonly closed: boolean;
  _handle(): any;
}

export class Workspace implements WorkspaceLike {
  readonly dtype: Dtype;
  readonly maxThreads: number;
  private handle: any;
  private _closed = false;
  private owner: Jabr;

  constructor(owner: Jabr, dtype: Dtype, maxThreads = 1) {
    if (!Number.isInteger(maxThreads) || maxThreads < 1) {
      throw new RangeError("maxThreads must be a positive integer");
    }
    if (!owner._abi.hasType(dtype)) {
      throw new InvalidArgument(`libjabr was not compiled with scalar type ${dtype}`);
    }
    this.owner = owner;
    this.dtype = dtype;
    this.maxThreads = maxThreads;
    this.handle = owner._abi.workspaceCreate(dtype, maxThreads);
  }

  get closed(): boolean {
    return this._closed;
  }

  _handle(): any {
    if (this._closed) throw new InvalidArgument("workspace is closed");
    return this.handle;
  }

  close(): void {
    if (this._closed) return;
    this._closed = true;
    this.owner._abi.workspaceDestroy(this.dtype, this.handle);
    this.handle = null;
  }

  dispose(): void {
    this.close();
  }
}

interface ResolvedDense {
  kind: "dense";
  info: DenseInfo;
  rows: number;
  cols: number;
  dtype: Dtype;
  layout: LayoutCode;
  original: MatrixLike;
}
interface ResolvedTri {
  kind: "tri";
  tri: TriInfo;
  rows: number;
  cols: number;
  dtype: Dtype;
  layout: LayoutCode;
  original: MatrixLike;
}
interface ResolvedSym {
  kind: "sym";
  sym: SymInfo;
  herm: boolean;
  rows: number;
  cols: number;
  dtype: Dtype;
  layout: LayoutCode;
  original: MatrixLike;
}
type Resolved = ResolvedDense | ResolvedTri | ResolvedSym;

function opCode(transpose: boolean, conj: boolean): number {
  return (transpose ? 1 : 0) | (conj ? 2 : 0);
}

/** The layout of a dense descriptor: 0/"row" (row-major) or 1/"col" (column-major). */
function descriptorLayout(v: unknown): LayoutCode {
  if (v === 0 || v === 1) return v;
  if (typeof v === "string") {
    const s = v.toLowerCase();
    if (s === "row" || s === "rowmajor" || s === "r") return 0;
    if (s === "col" || s === "column" || s === "colmajor" || s === "c") return 1;
  }
  throw new InvalidArgument(
    `matrix: descriptor layout must be 0/"row" or 1/"col", got ${String(v)}`,
  );
}

/** Options of factorization `solve`/`ldiv` calls. */
const FACTOR_SOLVE_KEYS = ["threads", "ws"];
const EIGEN_KEYS = ["threads", "ws", "hermitian", "uplo", "upper"];
const LDLT_KEYS = ["threads", "ws", "check", "uplo", "upper", "pivot"];
const GEMM_KEYS = ["alpha", "beta", "transa", "transb", "threads", "ws"];
const RANKK_KEYS = ["alpha", "beta", "uplo", "trans", "transa", "threads", "ws"];
const RANK2K_KEYS = [...RANKK_KEYS, "transb"];
const SYMM_KEYS = ["alpha", "beta", "side", "uplo", "transa", "transb", "threads", "ws"];
const TRI_KEYS = ["alpha", "side", "uplo", "trans", "transa", "diag", "threads", "ws"];

/**
 * The `uplo` of an options object, also accepting `upper: boolean`; both
 * given and contradictory throws.
 */
function uploOption(opts: OperationOptions, what: string): unknown {
  const upper = boolOpt(opts.upper, undefined, `${what}: upper`);
  if (upper === undefined) return opts.uplo;
  if (opts.uplo !== undefined && (normalizeUplo(opts.uplo) === "U") !== upper)
    throw new InvalidArgument(
      `${what}: contradictory uplo=${String(opts.uplo)} and upper=${String(upper)}`,
    );
  return upper ? "U" : "L";
}

function denseOpCode(info: DenseInfo): number {
  return opCode(info.transpose, info.conj);
}

/** C ABI op code of a BLAS trans flag (bit 0 transposes, bit 1 conjugates). */
function transCode(op: "N" | "T" | "C"): number {
  return op === "N" ? 0 : op === "T" ? 1 : 3;
}

function triOpCode(tri: TriInfo): number {
  return opCode(tri.transpose, tri.conj);
}

function scalarOne(dtype: Dtype): ScalarValue {
  return isComplex(dtype) ? { re: 1, im: 0 } : 1;
}
// log|det| and sign; a zero pivot (log|det| = -Infinity) means a singular
// matrix, whose sign is 0 as in LinearAlgebra.logabsdet. A NaN pivot (any NaN
// component, which leaves a NaN sign), or a zero pivot alongside an infinite
// one (-Inf + Inf), makes both NaN, as in numpy.slogdet and Julia.
function signedLogabs(dtype: Dtype, logabs: number, sign: ScalarValue): [number, number | Complex] {
  const sc = toComplex(sign);
  if (Number.isNaN(logabs) || Number.isNaN(sc.re) || Number.isNaN(sc.im)) {
    return [NaN, isComplex(dtype) ? { re: NaN, im: NaN } : NaN];
  }
  if (logabs === -Infinity) return [-Infinity, isComplex(dtype) ? { re: 0, im: 0 } : 0];
  if (!isComplex(dtype)) return [logabs, sign as number];
  // Rounding over many unit factors drifts |sign| from 1; renormalize, as
  // the Python and R bindings do.
  const m = Math.hypot(sc.re, sc.im);
  return [logabs, m > 0 && Number.isFinite(m) ? { re: sc.re / m, im: sc.im / m } : sc];
}

// log(det) from logabsdet's parts: complex for complex sign, -Infinity for a
// singular matrix, and an error for a negative real determinant (whose
// logarithm is not real).
function logdetFromParts(la: number, s: number | Complex): number | Complex {
  if (typeof s === "number") {
    if (s === 0) return -Infinity;
    if (s < 0) {
      throw new InvalidArgument(
        "logdet: the determinant is negative, so its logarithm is not real; use logabsdet",
      );
    }
    return la;
  }
  if (s.re === 0 && s.im === 0) return { re: -Infinity, im: 0 };
  return { re: la, im: Math.atan2(s.im, s.re) };
}

function scalarZero(dtype: Dtype): ScalarValue {
  return isComplex(dtype) ? { re: 0, im: 0 } : 0;
}

function permParity(p: ArrayLike<number>, n: number): number {
  const seen = new Uint8Array(n);
  let parity = 0;
  for (let i = 0; i < n; i++) {
    if (seen[i]) continue;
    let len = 0;
    let j = i;
    while (!seen[j]) {
      seen[j] = 1;
      j = p[j];
      len++;
    }
    parity += len - 1;
  }
  return parity;
}

// An in-place operand must already have the result dtype: writing a converted
// result back would narrow it (f64 into f32, complex into real).
function requireInplaceDtype(have: Dtype, want: Dtype, name: string): void {
  if (have !== want)
    throw new InvalidArgument(
      `${name}: the right-hand side has dtype ${have} but the solution has dtype ${want}; ` +
        "it is updated in place and Jabr never narrows or converts results. Pass " +
        `rhs.astype("${want}") (or matching dtypes) and use it`,
    );
}

/**
 * An in-place solve overwrites every element of its right-hand side: a
 * structured view (which can only store one triangle) would fail part-way
 * through, after some elements were already written.
 */
function requireDenseInplace(rhs: unknown, name: string): void {
  if (isMatrixLike(rhs) && rhs._kind() !== "dense")
    throw new InvalidArgument(
      `${name}: the right-hand side is a ${rhs._kind()} view, which cannot hold the full ` +
        "solution; pass a dense matrix",
    );
}

function copyLogicalInto(src: MatrixLike | JabrVector, dst: MatrixLike): void {
  if (isJabrVector(src)) {
    if (dst.cols !== 1 || dst.rows !== src.length) {
      throw new DimensionMismatch(
        `vector copy: destination is ${dst.rows}\u00d7${dst.cols}, vector length ${src.length}`,
      );
    }
    for (let i = 0; i < src.length; i++) dst.set(i, 0, src.get(i));
    return;
  }
  if (dst.rows !== src.rows || dst.cols !== src.cols) {
    throw new DimensionMismatch(
      `copy: destination ${dst.rows}\u00d7${dst.cols} != source ${src.rows}\u00d7${src.cols}`,
    );
  }
  for (let i = 0; i < src.rows; i++) {
    for (let j = 0; j < src.cols; j++) dst.set(i, j, src.get(i, j));
  }
}

function vectorAsColumnMatrix(v: JabrVector, owner: Jabr, dtype?: Dtype): JabrMatrix {
  const tag = dtype ?? v.dtype;
  const m = allocateMatrix(1, v.length, 1, tag, owner);
  for (let i = 0; i < v.length; i++) {
    let value: any = v.get(i);
    if (isComplex(tag) && !isComplex(v.dtype)) value = { re: value as number, im: 0 };
    else if (!isComplex(tag) && isComplex(v.dtype)) value = (value as Complex).re;
    m.set(i, 0, value);
  }
  return m;
}

function matrixAsVector(m: MatrixLike, owner: Jabr): JabrVector {
  if (m.cols !== 1)
    throw new DimensionMismatch(
      `expected a column matrix for vector result, got ${m.rows}\u00d7${m.cols}`,
    );
  const v = allocateVector(m.rows, m.dtype, owner);
  for (let i = 0; i < m.rows; i++) v.set(i, m.get(i, 0));
  return v;
}

function nestedFromAny(value: any): any[][] {
  if (isMatrixLike(value)) return value.toArray();
  if (!Array.isArray(value))
    throw new InvalidArgument("expected a nested array, typed array or matrix");
  if (value.length === 0) return [];
  if (!Array.isArray(value[0]) && !ArrayBuffer.isView(value[0])) {
    return [value.slice()];
  }
  return value;
}

function factorDenseInput(A: MatrixLike, owner: Jabr): JabrMatrix {
  if (A instanceof JabrMatrix) return A;
  if (A instanceof OpView) {
    return materializeMatrixLike(A);
  }
  if (A instanceof TriangularView || A instanceof SymmetricView) {
    return materializeMatrixLike(A);
  }
  return materializeMatrixLike(A);
}

function symmetrySource(
  A: MatrixLike,
  uploOption?: unknown,
): { input: JabrMatrix; upper: boolean; herm: boolean; dtype: Dtype } {
  let upper: boolean;
  let herm: boolean;
  if (A instanceof SymmetricView) {
    upper = A.isUpper;
    herm = A.isHermitian;
  } else if (A._kind() === "sym") {
    const s = (A as any)._resolveSym() as SymInfo;
    upper = s.upper;
    herm = s.herm;
  } else if (A._kind() === "packed-sym" || A._kind() === "packed-herm") {
    // Packed symmetric/Hermitian matrices carry their own symmetry: a complex
    // packed-sym matrix is complex symmetric, not Hermitian.
    upper = (A as any).isUpper;
    herm = A._kind() === "packed-herm";
  } else {
    upper = normalizeUplo(uploOption ?? "U") === "U";
    herm = true;
  }
  // Materialize so input can be row- or column-major and any view.
  const input = A instanceof JabrMatrix ? A : materializeMatrixLike(A);
  return { input, upper, herm, dtype: A.dtype };
}

// ---------------------------------------------------------------------------
// Factorizations
// ---------------------------------------------------------------------------

export abstract class DenseFactorization {
  readonly dtype: Dtype;
  readonly info: number;
  protected owner: Jabr;
  protected threads: number;

  constructor(owner: Jabr, dtype: Dtype, info: number, threads: number) {
    this.owner = owner;
    this.dtype = dtype;
    this.info = info;
    this.threads = threads;
  }

  abstract get rows(): number;
  abstract get cols(): number;
  abstract get uplo(): "U" | "L" | undefined;

  get issuccess(): boolean {
    return this.info === 0;
  }

  abstract reconstruct(): JabrMatrix;
  abstract solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any;
  abstract det(): number | Complex;
  abstract logabsdet(): [number, number | Complex];

  ldiv(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any {
    return this.solve(rhs, opts);
  }

  ldivInto(rhs: MatrixLike | JabrVector, opts?: OperationOptions): any {
    if (!isJabrVector(rhs) && !isMatrixLike(rhs))
      throw new InvalidArgument(
        "ldivInto solves in place and needs a JabrVector/JabrMatrix right-hand side; " +
          "use solve() for a new result",
      );
    requireInplaceDtype(rhs.dtype, this.dtype, "ldivInto");
    requireDenseInplace(rhs, "ldivInto");
    const sol = this.solve(rhs, opts);
    if (isJabrVector(rhs)) {
      if (!isJabrVector(sol)) throw new InvalidArgument("internal: expected vector solution");
      for (let i = 0; i < rhs.length; i++) rhs.set(i, sol.get(i));
      return rhs;
    }
    if (!isMatrixLike(sol) || !isMatrixLike(rhs))
      throw new InvalidArgument("expected a matrix right-hand side");
    for (let i = 0; i < rhs.rows; i++) {
      for (let j = 0; j < rhs.cols; j++) rhs.set(i, j, sol.get(i, j));
    }
    return rhs;
  }

  solveInto(rhs: MatrixLike | JabrVector, opts?: OperationOptions): any {
    return this.ldivInto(rhs, opts);
  }
}

export class CholeskyFactor extends DenseFactorization {
  private _data: JabrMatrix;
  private _uplo: "U" | "L";
  private _n: number;

  constructor(owner: Jabr, data: JabrMatrix, uplo: "U" | "L", info: number, threads: number) {
    super(owner, data.dtype, info, threads);
    this._data = data;
    this._uplo = uplo;
    this._n = data.rows;
  }

  get rows(): number {
    return this._n;
  }
  get cols(): number {
    return this._n;
  }
  get uplo(): "U" | "L" {
    return this._uplo;
  }
  get factors(): JabrMatrix {
    return this._data;
  }
  get L(): MatrixLike {
    return new TriangularView(this._data, false, false);
  }
  get U(): MatrixLike {
    return new TriangularView(this._data, false, false).adjoint();
  }

  reconstruct(): JabrMatrix {
    const n = this._n;
    const L = this._data;
    const out = allocateMatrix("col", n, n, this.dtype, this.owner);
    const herm = isComplex(this.dtype);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        let s: ScalarValue = scalarZero(this.dtype);
        const kMax = Math.min(i, j);
        for (let k = 0; k <= kMax; k++) {
          const lik = i >= k ? L.get(i, k) : scalarZero(this.dtype);
          let ljk = j >= k ? L.get(j, k) : scalarZero(this.dtype);
          if (herm) ljk = conjValue(this.dtype, ljk) as any;
          s = addScalar(this.dtype, s, mulScalar(this.dtype, lik, ljk));
        }
        out.set(i, j, s);
      }
    }
    return out;
  }

  solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts: OperationOptions = {}): any {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    let X: JabrMatrix;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs as any, this.dtype);
      if (v.length !== this._n)
        throw new DimensionMismatch(`Cholesky solve: rhs length ${v.length} != ${this._n}`);
      X = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs as any, this.dtype);
      if (M.rows !== this._n)
        throw new DimensionMismatch(`Cholesky solve: rhs rows ${M.rows} != ${this._n}`);
      X = allocateMatrix(M.layout, M.rows, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, X);
    }
    const xref = X._denseInfo().ref;
    this.owner._abi.trsm(
      this.dtype,
      ws,
      this._data._denseInfo().ref,
      false,
      0,
      false,
      xref,
      scalarOne(this.dtype),
      true,
      threads,
    );
    this.owner._abi.trsm(
      this.dtype,
      ws,
      this._data._denseInfo().ref,
      false,
      3,
      false,
      xref,
      scalarOne(this.dtype),
      true,
      threads,
    );
    if (rhsIsVector) return matrixAsVector(X, this.owner);
    return X;
  }

  det(): number | Complex {
    const vals: ScalarValue[] = [];
    for (let i = 0; i < this._n; i++) {
      const v = this._data.get(i, i);
      vals.push(v, v);
    }
    let d: ScalarValue = scalarOne(this.dtype);
    for (const v of vals) d = mulScalar(this.dtype, d, v);
    return d as any;
  }

  logabsdet(): [number, number | Complex] {
    const vals: ScalarValue[] = [];
    for (let i = 0; i < this._n; i++) {
      const v = this._data.get(i, i);
      vals.push(v, v);
    }
    let logabs = 0;
    let sign: ScalarValue = scalarOne(this.dtype);
    for (const v of vals) {
      const a = absScalar(this.dtype, v);
      logabs += Math.log(a);
      const z = toComplex(v);
      if (a !== 0) {
        sign = mulScalar(this.dtype, sign, unitComplex(z) as any);
      }
    }
    return signedLogabs(this.dtype, logabs, sign);
  }

  logdet(): number {
    // det(A) = |prod(diag L)|^2 is real and non-negative even for complex
    // Hermitian A, so the log is real (-Infinity for a singular factor).
    return this.logabsdet()[0];
  }
}

export class LDLTFactor extends DenseFactorization {
  private _Lmat: JabrMatrix;
  private _Ddiag: ScalarValue[];
  private _Dsub: ScalarValue[];
  private _p: number[];
  private _block2: boolean[];
  private _uplo: "U" | "L";
  private _herm: boolean;
  private _n: number;

  constructor(
    owner: Jabr,
    Lmat: JabrMatrix,
    Ddiag: ScalarValue[],
    Dsub: ScalarValue[],
    p: number[],
    block2: boolean[],
    uplo: "U" | "L",
    herm: boolean,
    info: number,
    threads: number,
  ) {
    super(owner, Lmat.dtype, info, threads);
    this._Lmat = Lmat;
    this._Ddiag = Ddiag;
    this._Dsub = Dsub;
    this._p = p;
    this._block2 = block2;
    this._uplo = uplo;
    this._herm = herm;
    this._n = Lmat.rows;
  }

  get rows(): number {
    return this._n;
  }
  get cols(): number {
    return this._n;
  }
  get uplo(): "U" | "L" {
    return this._uplo;
  }
  get herm(): boolean {
    return this._herm;
  }
  get p(): number[] {
    return this._p.slice();
  }
  get perm(): number[] {
    return this.p;
  }
  get block2(): boolean[] {
    return this._block2.slice();
  }
  get Lmat(): JabrMatrix {
    return this._Lmat;
  }
  get L(): MatrixLike {
    return new TriangularView(this._Lmat, false, true);
  }
  get D(): JabrMatrix {
    const n = this._n;
    const D = allocateMatrix("col", n, n, this.dtype, this.owner);
    let i = 0;
    while (i < n) {
      if (i + 1 < n && this._block2[i]) {
        D.set(i, i, this._Ddiag[i]);
        D.set(i + 1, i + 1, this._Ddiag[i + 1]);
        D.set(i + 1, i, this._Dsub[i]);
        const upper = this._herm ? conjValue(this.dtype, this._Dsub[i]) : this._Dsub[i];
        D.set(i, i + 1, upper);
        i += 2;
      } else {
        D.set(i, i, this._Ddiag[i]);
        i += 1;
      }
    }
    return D;
  }
  get Dmat(): JabrMatrix {
    return this.D;
  }

  reconstruct(): JabrMatrix {
    const n = this._n;
    const D = this.D;
    const L = this._Lmat;
    const LD = allocateMatrix("col", n, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        let s: ScalarValue = scalarZero(this.dtype);
        for (let l = 0; l < n; l++) {
          const v = i === l ? scalarOne(this.dtype) : i > l ? L.get(i, l) : scalarZero(this.dtype);
          s = addScalar(this.dtype, s, mulScalar(this.dtype, v, D.get(l, j)));
        }
        LD.set(i, j, s);
      }
    }
    const B = allocateMatrix("col", n, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        let s: ScalarValue = scalarZero(this.dtype);
        for (let l = 0; l < n; l++) {
          const v = j === l ? scalarOne(this.dtype) : j > l ? L.get(j, l) : scalarZero(this.dtype);
          const adj = this._herm ? (conjValue(this.dtype, v) as any) : v;
          s = addScalar(this.dtype, s, mulScalar(this.dtype, LD.get(i, l), adj));
        }
        B.set(i, j, s);
      }
    }
    const out = allocateMatrix("col", n, n, this.dtype, this.owner);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        out.set(this._p[i], this._p[j], B.get(i, j));
      }
    }
    return out;
  }

  solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts: OperationOptions = {}): any {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    const n = this._n;
    let X: JabrMatrix;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs as any, this.dtype);
      if (v.length !== n) throw new DimensionMismatch(`LDLT solve: rhs length ${v.length} != ${n}`);
      X = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs as any, this.dtype);
      if (M.rows !== n) throw new DimensionMismatch(`LDLT solve: rhs rows ${M.rows} != ${n}`);
      X = allocateMatrix("col", n, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, X);
    }
    // Permute rows: X = B[p, :]
    const permuted = allocateMatrix("col", n, X.cols, this.dtype, this.owner);
    for (let j = 0; j < X.cols; j++) {
      for (let i = 0; i < n; i++) permuted.set(i, j, X.get(this._p[i], j));
    }
    X = permuted;
    const xref = X._denseInfo().ref;
    const lref = this._Lmat._denseInfo().ref;
    // L Y = B_perm (unit lower)
    this.owner._abi.trsm(
      this.dtype,
      ws,
      lref,
      false,
      0,
      true,
      xref,
      scalarOne(this.dtype),
      true,
      threads,
    );
    // D Z = Y (1x1 / 2x2 blocks)
    const comps = components(this.dtype);
    for (let j = 0; j < X.cols; j++) {
      let k = 0;
      while (k < n) {
        if (k + 1 < n && this._block2[k]) {
          const a = this._Ddiag[k];
          const c = this._Ddiag[k + 1];
          const b = this._Dsub[k];
          const bbar = this._herm ? (conjValue(this.dtype, b) as any) : b;
          const y1 = X.get(k, j);
          const y2 = X.get(k + 1, j);
          if (isZeroScalar(this.dtype, b)) {
            if (isZeroScalar(this.dtype, a) || isZeroScalar(this.dtype, c)) {
              throw new SingularError("LDLT solve: singular 2x2 block", k + 1);
            }
            X.set(k, j, divScalar(this.dtype, y1, a));
            X.set(k + 1, j, divScalar(this.dtype, y2, c));
          } else {
            const pp = divScalar(this.dtype, a, b);
            const qq = divScalar(this.dtype, c, bbar);
            const tden = subScalar(
              this.dtype,
              mulScalar(this.dtype, pp, qq),
              scalarOne(this.dtype),
            );
            if (isZeroScalar(this.dtype, tden)) {
              throw new SingularError("LDLT solve: singular 2x2 block", k + 1);
            }
            const t = divScalar(this.dtype, scalarOne(this.dtype), tden);
            const y1b = divScalar(this.dtype, y1, b);
            const y2b = divScalar(this.dtype, y2, b);
            const y1bb = divScalar(this.dtype, y1, bbar);
            const y2bb = divScalar(this.dtype, y2, bbar);
            X.set(
              k,
              j,
              mulScalar(this.dtype, t, subScalar(this.dtype, mulScalar(this.dtype, qq, y1b), y2b)),
            );
            X.set(
              k + 1,
              j,
              mulScalar(
                this.dtype,
                t,
                subScalar(this.dtype, mulScalar(this.dtype, pp, y2bb), y1bb),
              ),
            );
          }
          k += 2;
        } else {
          const d = this._Ddiag[k];
          if (isZeroScalar(this.dtype, d))
            throw new SingularError("LDLT solve: singular pivot", k + 1);
          X.set(k, j, divScalar(this.dtype, X.get(k, j), d));
          k += 1;
        }
      }
    }
    // L^H Z = W (Hermitian) or L^T Z = W (complex symmetric)
    this.owner._abi.trsm(
      this.dtype,
      ws,
      lref,
      false,
      this._herm ? 3 : 1,
      true,
      xref,
      scalarOne(this.dtype),
      true,
      threads,
    );
    const out = allocateMatrix("col", n, X.cols, this.dtype, this.owner);
    for (let j = 0; j < X.cols; j++) {
      for (let i = 0; i < n; i++) out.set(this._p[i], j, X.get(i, j));
    }
    if (rhsIsVector) return matrixAsVector(out, this.owner);
    return out;
  }

  det(): number | Complex {
    const vals = this.detParts();
    let d: ScalarValue = scalarOne(this.dtype);
    for (const v of vals) d = mulScalar(this.dtype, d, v);
    return d as any;
  }

  logabsdet(): [number, number | Complex] {
    const vals = this.detParts();
    let logabs = 0;
    let sign: ScalarValue = scalarOne(this.dtype);
    for (const v of vals) {
      const a = absScalar(this.dtype, v);
      logabs += Math.log(a);
      if (a !== 0) {
        const z = toComplex(v);
        sign = mulScalar(this.dtype, sign, unitComplex(z) as any);
      }
    }
    return signedLogabs(this.dtype, logabs, sign);
  }

  private detParts(): ScalarValue[] {
    const n = this._n;
    const vals: ScalarValue[] = [];
    let k = 0;
    while (k < n) {
      if (k + 1 < n && this._block2[k]) {
        const a = this._Ddiag[k];
        const c = this._Ddiag[k + 1];
        const b = this._Dsub[k];
        const bbar = this._herm ? (conjValue(this.dtype, b) as any) : b;
        if (isZeroScalar(this.dtype, b)) {
          vals.push(a, c);
        } else {
          const pq1 = subScalar(
            this.dtype,
            mulScalar(this.dtype, divScalar(this.dtype, a, b), divScalar(this.dtype, c, bbar)),
            scalarOne(this.dtype),
          );
          if (this._herm) {
            const ab = absScalar(this.dtype, b);
            vals.push(ab, ab, isComplex(this.dtype) ? { re: toComplex(pq1).re, im: 0 } : pq1);
          } else {
            vals.push(b, bbar, pq1);
          }
        }
        k += 2;
      } else {
        vals.push(this._Ddiag[k]);
        k += 1;
      }
    }
    return vals;
  }
}

export class LUFactor extends DenseFactorization {
  private _data: JabrMatrix;
  private _p: number[];
  private _ipiv: number[];
  private _m: number;
  private _n: number;

  constructor(
    owner: Jabr,
    data: JabrMatrix,
    p: number[],
    ipiv: number[],
    info: number,
    threads: number,
  ) {
    super(owner, data.dtype, info, threads);
    this._data = data;
    this._p = p;
    this._ipiv = ipiv;
    this._m = data.rows;
    this._n = data.cols;
  }

  get rows(): number {
    return this._m;
  }
  get cols(): number {
    return this._n;
  }
  get uplo(): undefined {
    return undefined;
  }
  get p(): number[] {
    return this._p.slice();
  }
  get ipiv(): number[] {
    return this._ipiv.slice();
  }
  get factors(): JabrMatrix {
    return this._data;
  }
  get L(): MatrixLike {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    if (m === n) return new TriangularView(this._data, false, true);
    const L = allocateMatrix("col", m, k, this.dtype, this.owner);
    for (let j = 0; j < k; j++) {
      L.set(j, j, scalarOne(this.dtype));
      for (let i = j + 1; i < m; i++) L.set(i, j, this._data.get(i, j));
    }
    // A rectangular factor is trapezoidal: a TriangularView needs a square
    // matrix, so return the dense m x k factor.
    return L;
  }
  get U(): MatrixLike {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    if (m === n) return new TriangularView(this._data, true, false);
    const U = allocateMatrix("col", k, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < Math.min(j + 1, k); i++) U.set(i, j, this._data.get(i, j));
    }
    // The k x n upper trapezoidal factor, dense (see L).
    return U;
  }

  reconstruct(): JabrMatrix {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    const X = allocateMatrix("col", m, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < m; i++) {
        let s: ScalarValue = scalarZero(this.dtype);
        for (let l = 0; l < k; l++) {
          const lik =
            i === l ? scalarOne(this.dtype) : i > l ? this._data.get(i, l) : scalarZero(this.dtype);
          const ulj = l <= j ? this._data.get(l, j) : scalarZero(this.dtype);
          s = addScalar(this.dtype, s, mulScalar(this.dtype, lik, ulj));
        }
        X.set(i, j, s);
      }
    }
    const out = allocateMatrix("col", m, n, this.dtype, this.owner);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) out.set(this._p[i], j, X.get(i, j));
    }
    return out;
  }

  solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts: OperationOptions = {}): any {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const m = this._m;
    const n = this._n;
    if (m !== n)
      throw new DimensionMismatch(`LU solve requires a square factor, got ${m}\u00d7${n}`);
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    let X: JabrMatrix;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs as any, this.dtype);
      if (v.length !== n) throw new DimensionMismatch(`LU solve: rhs length ${v.length} != ${n}`);
      X = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs as any, this.dtype);
      if (M.rows !== n) throw new DimensionMismatch(`LU solve: rhs rows ${M.rows} != ${n}`);
      X = allocateMatrix("col", n, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, X);
    }
    // Apply row interchanges.
    for (let k = 0; k < Math.min(m, n); k++) {
      const p = this._ipiv[k];
      if (p !== k) {
        for (let j = 0; j < X.cols; j++) {
          const a = X.get(k, j);
          X.set(k, j, X.get(p, j));
          X.set(p, j, a);
        }
      }
    }
    const xref = X._denseInfo().ref;
    const dref = this._data._denseInfo().ref;
    this.owner._abi.trsm(
      this.dtype,
      ws,
      dref,
      false,
      0,
      true,
      xref,
      scalarOne(this.dtype),
      true,
      threads,
    );
    this.owner._abi.trsm(
      this.dtype,
      ws,
      dref,
      true,
      0,
      false,
      xref,
      scalarOne(this.dtype),
      true,
      threads,
    );
    if (rhsIsVector) return matrixAsVector(X, this.owner);
    return X;
  }

  det(): number | Complex {
    const m = this._m;
    const n = this._n;
    if (m !== n) throw new DimensionMismatch("det requires a square LU factor");
    let d: ScalarValue = scalarOne(this.dtype);
    for (let i = 0; i < n; i++) d = mulScalar(this.dtype, d, this._data.get(i, i));
    if (permParity(this._p, n) % 2 !== 0) d = negScalar(this.dtype, d);
    return d as any;
  }

  logabsdet(): [number, number | Complex] {
    const m = this._m;
    const n = this._n;
    if (m !== n) throw new DimensionMismatch("logabsdet requires a square LU factor");
    let logabs = 0;
    let sign: ScalarValue =
      permParity(this._p, n) % 2 !== 0
        ? negScalar(this.dtype, scalarOne(this.dtype))
        : scalarOne(this.dtype);
    for (let i = 0; i < n; i++) {
      const v = this._data.get(i, i);
      const a = absScalar(this.dtype, v);
      logabs += Math.log(a);
      if (a !== 0) {
        const z = toComplex(v);
        sign = mulScalar(this.dtype, sign, unitComplex(z) as any);
      }
    }
    return signedLogabs(this.dtype, logabs, sign);
  }
}

export class QRFactor extends DenseFactorization {
  private _data: JabrMatrix;
  private _tauArr: RealTypedArray;
  private _p: number[];
  private _m: number;
  private _n: number;
  private _full: boolean;
  private _pivoted: boolean;

  constructor(
    owner: Jabr,
    data: JabrMatrix,
    tau: RealTypedArray,
    p: number[],
    full: boolean,
    pivoted: boolean,
    info: number,
    threads: number,
  ) {
    super(owner, data.dtype, info, threads);
    this._data = data;
    this._tauArr = tau;
    this._p = p;
    this._m = data.rows;
    this._n = data.cols;
    this._full = full;
    this._pivoted = pivoted;
  }

  get rows(): number {
    return this._m;
  }
  get cols(): number {
    return this._n;
  }
  get uplo(): undefined {
    return undefined;
  }
  get full(): boolean {
    return this._full;
  }
  get pivoted(): boolean {
    return this._pivoted;
  }
  get p(): number[] {
    return this._p.slice();
  }
  get perm(): number[] {
    return this.p;
  }
  get tau(): Array<number | Complex> {
    const out: Array<number | Complex> = [];
    const comps = components(this.dtype);
    for (let i = 0; i < Math.min(this._m, this._n); i++) {
      out.push(readScalarAt(this._tauArr, i * comps, this.dtype));
    }
    return out;
  }
  get factors(): JabrMatrix {
    return this._data;
  }
  private tauAt(i: number): ScalarValue {
    return readScalarAt(this._tauArr, i * components(this.dtype), this.dtype);
  }

  private qMatrix(full: boolean): JabrMatrix {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    const rows = full ? m : k;
    const Q = allocateMatrix("col", m, full ? m : k, this.dtype, this.owner);
    for (let j = 0; j < Q.cols; j++) Q.set(j, j, scalarOne(this.dtype));
    const data = this._data;
    const dtype = this.dtype;
    for (let idx = k - 1; idx >= 0; idx--) {
      const tau = this.tauAt(idx);
      if (isZeroScalar(dtype, tau)) continue;
      for (let col = 0; col < Q.cols; col++) {
        let s: ScalarValue = Q.get(idx, col);
        for (let r = idx + 1; r < m; r++) {
          const v = conjValue(dtype, data.get(r, idx)) as any;
          s = addScalar(dtype, s, mulScalar(dtype, v, Q.get(r, col)));
        }
        const w = mulScalar(dtype, tau, s);
        Q.set(idx, col, subScalar(dtype, Q.get(idx, col), w));
        for (let r = idx + 1; r < m; r++) {
          Q.set(r, col, subScalar(dtype, Q.get(r, col), mulScalar(dtype, w, data.get(r, idx))));
        }
      }
    }
    return Q;
  }

  private rMatrix(): JabrMatrix {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    const rows = this._full ? m : k;
    const R = allocateMatrix("col", rows, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < rows; i++) {
        if (i <= j && i < k) R.set(i, j, this._data.get(i, j));
      }
    }
    return R;
  }

  get Q(): JabrMatrix {
    return this.qMatrix(this._full);
  }
  get R(): JabrMatrix {
    return this.rMatrix();
  }

  reconstruct(): JabrMatrix {
    const m = this._m;
    const n = this._n;
    const Q = this.qMatrix(this._full);
    const R = this.rMatrix();
    const X = this.owner.mul(Q, R);
    const out = allocateMatrix("col", m, n, this.dtype, this.owner);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        if (this._pivoted) out.set(i, this._p[j], X.get(i, j));
        else out.set(i, j, X.get(i, j));
      }
    }
    return out;
  }

  solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts: OperationOptions = {}): any {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const m = this._m;
    const n = this._n;
    if (m < n) throw new DimensionMismatch(`QR solve requires rows >= columns, got ${m}\u00d7${n}`);
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    let X: JabrMatrix;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs as any, this.dtype);
      if (v.length !== m) throw new DimensionMismatch(`QR solve: rhs length ${v.length} != ${m}`);
      X = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs as any, this.dtype);
      if (M.rows !== m) throw new DimensionMismatch(`QR solve: rhs rows ${M.rows} != ${m}`);
      X = allocateMatrix("col", m, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, X);
    }
    const k = Math.min(m, n);
    const dtype = this.dtype;
    const data = this._data;
    // Apply Q^H = H_k ... H_1 to the RHS.
    for (let idx = 0; idx < k; idx++) {
      const tau = this.tauAt(idx);
      if (isZeroScalar(dtype, tau)) continue;
      for (let col = 0; col < X.cols; col++) {
        let s: ScalarValue = X.get(idx, col);
        for (let r = idx + 1; r < m; r++) {
          s = addScalar(
            dtype,
            s,
            mulScalar(dtype, conjValue(dtype, data.get(r, idx)) as any, X.get(r, col)),
          );
        }
        const w = mulScalar(dtype, tau, s);
        X.set(idx, col, subScalar(dtype, X.get(idx, col), w));
        for (let r = idx + 1; r < m; r++) {
          X.set(r, col, subScalar(dtype, X.get(r, col), mulScalar(dtype, w, data.get(r, idx))));
        }
      }
    }
    // Extract top n x n rhs and solve R Y = Q^H B.
    const Y = allocateMatrix("col", n, X.cols, dtype, this.owner);
    for (let j = 0; j < X.cols; j++) {
      for (let i = 0; i < n; i++) Y.set(i, j, X.get(i, j));
    }
    const yref = Y._denseInfo().ref;
    const rref = {
      data: data.data,
      offset: data.offset,
      rows: n,
      cols: n,
      ld: data.ld,
      layout: data.layout,
    };
    this.owner._abi.trsm(dtype, ws, rref, true, 0, false, yref, scalarOne(dtype), true, threads);
    const out = allocateMatrix("col", n, X.cols, dtype, this.owner);
    for (let j = 0; j < X.cols; j++) {
      for (let i = 0; i < n; i++) {
        if (this._pivoted) out.set(this._p[i], j, Y.get(i, j));
        else out.set(i, j, Y.get(i, j));
      }
    }
    if (rhsIsVector) return matrixAsVector(out, this.owner);
    return out;
  }

  det(): number | Complex {
    const m = this._m;
    const n = this._n;
    if (m !== n) throw new DimensionMismatch("det requires a square QR factor");
    let d: ScalarValue = scalarOne(this.dtype);
    for (let i = 0; i < n; i++) d = mulScalar(this.dtype, d, this._data.get(i, i));
    let neg = false;
    for (let i = 0; i < n; i++) if (!isZeroScalar(this.dtype, this.tauAt(i))) neg = !neg;
    if (this._pivoted && permParity(this._p, n) % 2 !== 0) neg = !neg;
    if (neg) d = negScalar(this.dtype, d);
    return d as any;
  }

  logabsdet(): [number, number | Complex] {
    const m = this._m;
    const n = this._n;
    if (m !== n) throw new DimensionMismatch("logabsdet requires a square QR factor");
    let logabs = 0;
    let neg = false;
    for (let i = 0; i < n; i++) {
      const v = this._data.get(i, i);
      logabs += Math.log(absScalar(this.dtype, v));
      if (!isZeroScalar(this.dtype, this.tauAt(i))) neg = !neg;
    }
    if (this._pivoted && permParity(this._p, n) % 2 !== 0) neg = !neg;
    let sign: any = scalarOne(this.dtype);
    for (let i = 0; i < n; i++) {
      const v = this._data.get(i, i);
      const a = absScalar(this.dtype, v);
      if (a !== 0) {
        const z = toComplex(v);
        sign = mulScalar(this.dtype, sign, unitComplex(z) as any);
      }
    }
    if (neg) sign = negScalar(this.dtype, sign);
    return signedLogabs(this.dtype, logabs, sign);
  }
}

export class LQFactor extends DenseFactorization {
  private _qr: QRFactor;
  private _m: number;
  private _n: number;

  constructor(owner: Jabr, qr: QRFactor, m: number, n: number) {
    super(owner, qr.dtype, qr.info, 1);
    this._qr = qr;
    this._m = m;
    this._n = n;
  }

  get rows(): number {
    return this._m;
  }
  get cols(): number {
    return this._n;
  }
  get uplo(): undefined {
    return undefined;
  }
  get qr(): QRFactor {
    return this._qr;
  }
  get p(): number[] {
    return this._qr.p;
  }
  get perm(): number[] {
    return this.p;
  }
  get tau(): Array<number | Complex> {
    return this._qr.tau;
  }
  get factors(): JabrMatrix {
    return this._qr.factors;
  }

  get L(): JabrMatrix {
    const qr = this._qr;
    const R = qr.R;
    const lrows = R.cols;
    const lcols = R.rows;
    const L = allocateMatrix("col", lrows, lcols, this.dtype, this.owner);
    const herm = isComplex(this.dtype);
    for (let j = 0; j < lcols; j++) {
      for (let i = 0; i < lrows; i++) {
        let v = R.get(j, i);
        if (herm) v = conjValue(this.dtype, v) as any;
        L.set(i, j, v);
      }
    }
    return L;
  }

  get Q(): JabrMatrix {
    const qr = this._qr as any;
    const m = this._m;
    const n = this._n;
    const Qfull = qr.qMatrix(true) as JabrMatrix;
    const qrows = m <= n ? m : n;
    const Q = allocateMatrix("col", qrows, n, this.dtype, this.owner);
    const herm = isComplex(this.dtype);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < qrows; i++) {
        let v = Qfull.get(j, i);
        if (herm) v = conjValue(this.dtype, v) as any;
        Q.set(i, j, v);
      }
    }
    return Q;
  }

  reconstruct(): JabrMatrix {
    const L = this.L;
    const Q = this.Q;
    return this.owner.mul(L, Q);
  }

  solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts: OperationOptions = {}): any {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const m = this._m;
    const n = this._n;
    if (m > n) throw new DimensionMismatch(`LQ solve requires rows <= columns, got ${m}\u00d7${n}`);
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    let B: JabrMatrix;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs as any, this.dtype);
      if (v.length !== m) throw new DimensionMismatch(`LQ solve: rhs length ${v.length} != ${m}`);
      B = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs as any, this.dtype);
      if (M.rows !== m) throw new DimensionMismatch(`LQ solve: rhs rows ${M.rows} != ${m}`);
      B = allocateMatrix("col", m, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, B);
    }
    const L = this.L;
    const L11 = this.mulSquare(L);
    const Y = allocateMatrix("col", m, B.cols, this.dtype, this.owner);
    copyLogicalInto(B, Y);
    const yref = Y._denseInfo().ref;
    const lref = L._denseInfo().ref;
    this.owner._abi.trsm(
      this.dtype,
      ws,
      lref,
      false,
      0,
      false,
      yref,
      scalarOne(this.dtype),
      true,
      threads,
    );
    const qr = this._qr;
    const qrData = qr.factors;
    const k = Math.min(qr.rows, qr.cols);
    const Z = allocateMatrix("col", n, B.cols, this.dtype, this.owner);
    for (let j = 0; j < B.cols; j++) {
      for (let i = 0; i < m; i++) Z.set(i, j, Y.get(i, j));
    }
    const dtype = this.dtype;
    const tau = qr.tau;
    for (let idx = k - 1; idx >= 0; idx--) {
      const t = tau[idx];
      if (isZeroScalar(dtype, t)) continue;
      for (let col = 0; col < Z.cols; col++) {
        let s: ScalarValue = Z.get(idx, col);
        for (let r = idx + 1; r < n; r++) {
          s = addScalar(
            dtype,
            s,
            mulScalar(dtype, conjValue(dtype, qrData.get(r, idx)) as any, Z.get(r, col)),
          );
        }
        const w = mulScalar(dtype, t, s);
        Z.set(idx, col, subScalar(dtype, Z.get(idx, col), w));
        for (let r = idx + 1; r < n; r++) {
          Z.set(r, col, subScalar(dtype, Z.get(r, col), mulScalar(dtype, w, qrData.get(r, idx))));
        }
      }
    }
    if (rhsIsVector) return matrixAsVector(Z, this.owner);
    return Z;
  }

  private mulSquare(L: JabrMatrix): MatrixLike {
    // L is m x n with m <= n and its leading m x m lower block is invertible.
    if (L.rows === L.cols) return L;
    const M = allocateMatrix("col", this._m, this._m, this.dtype, this.owner);
    for (let i = 0; i < this._m; i++) {
      for (let j = 0; j < this._m; j++) M.set(i, j, L.get(i, j));
    }
    return M;
  }

  det(): number | Complex {
    if (this._m !== this._n) throw new DimensionMismatch("det requires a square LQ factor");
    const L = this.L;
    let d: ScalarValue = scalarOne(this.dtype);
    for (let i = 0; i < this._n; i++) d = mulScalar(this.dtype, d, L.get(i, i));
    let neg = false;
    for (const t of this._qr.tau) if (!isZeroScalar(this.dtype, t)) neg = !neg;
    if (neg) d = negScalar(this.dtype, d);
    return d as any;
  }

  logabsdet(): [number, number | Complex] {
    if (this._m !== this._n) throw new DimensionMismatch("logabsdet requires a square LQ factor");
    const L = this.L;
    let logabs = 0;
    let sign: ScalarValue = scalarOne(this.dtype);
    for (let i = 0; i < this._n; i++) {
      const v = L.get(i, i);
      const a = absScalar(this.dtype, v);
      logabs += Math.log(a);
      if (a !== 0) {
        const z = toComplex(v);
        sign = mulScalar(this.dtype, sign, unitComplex(z) as any);
      }
    }
    let neg = false;
    for (const t of this._qr.tau) if (!isZeroScalar(this.dtype, t)) neg = !neg;
    if (neg) sign = negScalar(this.dtype, sign);
    return signedLogabs(this.dtype, logabs, sign);
  }
}

// ---------------------------------------------------------------------------
// Jabr runtime and high-level API
// ---------------------------------------------------------------------------

/** Complex dtype holding the eigenpairs of a general `tag` matrix. */
function complexDtypeOf(tag: Dtype): Dtype {
  return tag === "f32" ? "c32" : tag === "f64" ? "c64" : tag;
}

/**
 * Eigendecomposition `A * vectors = vectors * diag(values)`. Hermitian
 * factors have real ascending `values` and orthonormal `vectors`; general
 * factors have complex eigenpairs.
 */
export class EigenFactor {
  readonly dtype: Dtype;
  readonly info: number;
  readonly hermitian: boolean;
  private owner: Jabr;
  private _values: RealTypedArray;
  private _vectors: JabrMatrix | null;
  private _n: number;

  constructor(
    owner: Jabr,
    dtype: Dtype,
    values: RealTypedArray,
    vectors: JabrMatrix | null,
    hermitian: boolean,
    n: number,
    info: number,
  ) {
    this.owner = owner;
    this.dtype = dtype;
    this._values = values;
    this._vectors = vectors;
    this.hermitian = hermitian;
    this._n = n;
    this.info = info;
  }

  get rows(): number {
    return this._n;
  }
  get cols(): number {
    return this._n;
  }
  get issuccess(): boolean {
    return this.info === 0;
  }
  /** Eigenvalues: real numbers (Hermitian) or `Complex` values (general). */
  get values(): Array<number | Complex> {
    const out: Array<number | Complex> = [];
    if (this.hermitian) {
      for (let i = 0; i < this._n; i++) out.push(this._values[i]);
    } else {
      const ctag = complexDtypeOf(this.dtype);
      for (let i = 0; i < this._n; i++) out.push(readScalarAt(this._values, 2 * i, ctag));
    }
    return out;
  }
  /** Eigenvectors as columns (complex for the general solver). */
  get vectors(): JabrMatrix {
    if (!this._vectors) throw new InvalidArgument("eigen: eigenvectors were not computed");
    return this._vectors;
  }
  /** `[values, vectors]`, for destructuring. */
  [Symbol.iterator](): Iterator<any> {
    return [this.values, this.vectors][Symbol.iterator]();
  }
  /** Rebuild `A` (`V diag(values) V^H`, or `V diag(values) V^-1` for general factors). */
  reconstruct(): JabrMatrix {
    const V = this.vectors;
    const tag = V.dtype;
    const n = this._n;
    const values = this.values;
    const VD = allocateMatrix("col", n, n, tag, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) VD.set(i, j, mulScalar(tag, V.get(i, j), values[j] as any));
    }
    if (this.hermitian) return this.owner.gemm(VD, V.adjoint()) as JabrMatrix;
    return this.owner.rdiv(VD, V) as JabrMatrix;
  }
}

/**
 * Singular value decomposition `A = U * diag(S) * Vt` with `S` descending.
 * Thin by default (`U` is m x k, `Vt` is k x n, k = min(m, n)); `full: true`
 * gives square orthogonal/unitary factors.
 */
export class SVDFactor {
  readonly dtype: Dtype;
  readonly info: number;
  readonly full: boolean;
  private owner: Jabr;
  private _U: JabrMatrix | null;
  private _S: RealTypedArray;
  private _Vt: JabrMatrix | null;
  private _m: number;
  private _n: number;

  constructor(
    owner: Jabr,
    dtype: Dtype,
    U: JabrMatrix | null,
    S: RealTypedArray,
    Vt: JabrMatrix | null,
    full: boolean,
    m: number,
    n: number,
    info: number,
  ) {
    this.owner = owner;
    this.dtype = dtype;
    this._U = U;
    this._S = S;
    this._Vt = Vt;
    this.full = full;
    this._m = m;
    this._n = n;
    this.info = info;
  }

  get rows(): number {
    return this._m;
  }
  get cols(): number {
    return this._n;
  }
  get issuccess(): boolean {
    return this.info === 0;
  }
  private need(x: JabrMatrix | null): JabrMatrix {
    if (!x) throw new InvalidArgument("svd: singular vectors were not computed");
    return x;
  }
  /** Left singular vectors. */
  get U(): JabrMatrix {
    return this.need(this._U);
  }
  /** Singular values, descending. */
  get S(): number[] {
    return Array.from(this._S);
  }
  /** Adjoint of the right singular vectors. */
  get Vt(): JabrMatrix {
    return this.need(this._Vt);
  }
  /** Right singular vectors (`Vt` adjoint). */
  get V(): JabrMatrix {
    const Vt = this.Vt;
    const V = allocateMatrix("col", Vt.cols, Vt.rows, this.dtype, this.owner);
    for (let i = 0; i < Vt.rows; i++) {
      for (let j = 0; j < Vt.cols; j++) V.set(j, i, conjValue(this.dtype, Vt.get(i, j)) as any);
    }
    return V;
  }
  /** `[U, S, Vt]`, for destructuring. */
  [Symbol.iterator](): Iterator<any> {
    return [this.U, this.S, this.Vt][Symbol.iterator]();
  }
  /** Rebuild `A = U[:, 1:k] * diag(S) * Vt[1:k, :]`. */
  reconstruct(): JabrMatrix {
    const U = this.U;
    const Vt = this.Vt;
    const k = this._S.length;
    const US = allocateMatrix("col", this._m, k, this.dtype, this.owner);
    const Vk = allocateMatrix("col", k, this._n, this.dtype, this.owner);
    for (let j = 0; j < k; j++) {
      for (let i = 0; i < this._m; i++)
        US.set(i, j, mulScalar(this.dtype, U.get(i, j), this._S[j]));
      for (let c = 0; c < this._n; c++) Vk.set(j, c, Vt.get(j, c));
    }
    return this.owner.gemm(US, Vk) as JabrMatrix;
  }
}

export class Jabr implements JabrOwner {
  readonly _abi: ABI;
  readonly target: "frontend" | "backend";
  readonly libraryPath?: string;
  readonly BLAS: BLAS;
  readonly numpy!: NumpyAPI;
  readonly np!: NumpyAPI;
  readonly LinearAlgebra!: Record<string, any>;
  readonly Workspace!: new (dtype: Dtype, maxThreads?: number) => Workspace;
  private _defaultThreads: number;
  private _workspaces = new Map<Dtype, { handle: any; maxThreads: number }>();
  private _sparseFactors = new Set<SparseFactorization>();
  private _closed = false;

  constructor(runtime: Runtime, options: LoadOptions = {}) {
    this._abi = new ABI(runtime);
    this.target = runtime.target;
    this.libraryPath = runtime.libraryPath;
    const t = options.threads ?? 1;
    if (!Number.isInteger(t) || t < 1) throw new RangeError("threads must be a positive integer");
    this._defaultThreads = t;
    this.BLAS = createBLAS(this);
    this._bindMethods();
    const owner = this;
    this.Workspace = class extends Workspace {
      constructor(dtype: Dtype, maxThreads = 1) {
        super(owner, dtype, maxThreads);
      }
    } as any;
    this.numpy = createNumpy(this);
    this.np = this.numpy;
    this.LinearAlgebra = this._makeLinearAlgebra();
  }

  private _makeLinearAlgebra(): Record<string, any> {
    return {
      mul: this.mul,
      mulInto: this.mulInto,
      lmul: this.lmul,
      lmulInto: this.lmulInto,
      rmul: this.rmul,
      rmulInto: this.rmulInto,
      ldiv: this.ldiv,
      ldivInto: this.ldivInto,
      solve: this.solve,
      solveInto: this.solveInto,
      rdiv: this.rdiv,
      rdivInto: this.rdivInto,
      dot: this.dot,
      norm: this.norm,
      normalize: this.normalize,
      inv: this.inv,
      det: this.det,
      logdet: this.logdet,
      logabsdet: this.logabsdet,
      tr: this.tr,
      diag: this.diag,
      diagm: this.diagm,
      triu: this.triu,
      tril: this.tril,
      issymmetric: this.issymmetric,
      ishermitian: this.ishermitian,
      istriu: this.istriu,
      istril: this.istril,
      isdiag: this.isdiag,
      isposdef: this.isposdef,
      sparse: this.sparse,
      sparseMatrix: this.sparseMatrix,
      sparseCholesky: this.sparseCholesky,
      sparseLdlt: this.sparseLdlt,
      sparseLDLT: this.sparseLDLT,
      sparseLU: this.sparseLU,
      sparseLu: this.sparseLu,
      sparseQR: this.sparseQR,
      sparseQr: this.sparseQr,
      cholesky: this.cholesky,
      ldlt: this.ldlt,
      bunchkaufman: this.bunchkaufman,
      lu: this.lu,
      qr: this.qr,
      lq: this.lq,
      eigen: this.eigen,
      eigvals: this.eigvals,
      svd: this.svd,
      svdvals: this.svdvals,
      factorize: this.factorize,
      issuccess: this.issuccess,
      gemm: this.gemm,
      gemmInto: this.gemmInto,
      gemmt: this.gemmt,
      gemmtInto: this.gemmtInto,
      syrk: this.syrk,
      syrkInto: this.syrkInto,
      syr2k: this.syr2k,
      syr2kInto: this.syr2kInto,
      herk: this.herk,
      herkInto: this.herkInto,
      her2k: this.her2k,
      her2kInto: this.her2kInto,
      symm: this.symm,
      symmInto: this.symmInto,
      hemm: this.hemm,
      hemmInto: this.hemmInto,
      trmm: this.trmm,
      trmmInto: this.trmmInto,
      trsm: this.trsm,
      trsmInto: this.trsmInto,
      rankUpdate: this.rankUpdate,
      transpose: this.transpose,
      adjoint: this.adjoint,
      conj: this.conj,
      lower: this.lower,
      upper: this.upper,
      symmetric: this.symmetric,
      hermitian: this.hermitian,
      BLAS: this.BLAS,
    };
  }

  private _bindMethods(): void {
    const names = [
      "rowMajor",
      "colMajor",
      "matrix",
      "zeros",
      "ones",
      "eye",
      "vector",
      "array",
      "asarray",
      "matmul",
      "dot",
      "vdot",
      "outer",
      "norm",
      "inv",
      "tr",
      "diag",
      "diagm",
      "triu",
      "tril",
      "issymmetric",
      "ishermitian",
      "istriu",
      "istril",
      "isdiag",
      "isposdef",
      "normalize",
      "slogdet",
      "solve_triangular",
      "transpose",
      "adjoint",
      "conj",
      "lower",
      "upper",
      "unitlower",
      "unitupper",
      "symmetric",
      "hermitian",
      "packedSymmetric",
      "packedHermitian",
      "packedTriangular",
      "mul",
      "mulInto",
      "lmul",
      "rmul",
      "ldiv",
      "ldivInto",
      "rdiv",
      "rdivInto",
      "solve",
      "gemm",
      "gemmInto",
      "gemmt",
      "gemmtInto",
      "syrk",
      "syrkInto",
      "syr2k",
      "syr2kInto",
      "herk",
      "herkInto",
      "her2k",
      "her2kInto",
      "symm",
      "symmInto",
      "hemm",
      "hemmInto",
      "trmm",
      "trmmInto",
      "trsm",
      "trsmInto",
      "rankUpdate",
      "sparse",
      "sparseMatrix",
      "sparseCholesky",
      "sparseLdlt",
      "sparseLDLT",
      "sparseLU",
      "sparseLu",
      "sparseQR",
      "sparseQr",
      "cholesky",
      "ldlt",
      "bunchkaufman",
      "lu",
      "qr",
      "lq",
      "eigen",
      "eigvals",
      "svd",
      "svdvals",
      "factorize",
      "det",
      "logabsdet",
      "logdet",
      "issuccess",
      "get_num_threads",
      "set_num_threads",
    ];
    for (const name of names) {
      const fn = (this as any)[name];
      if (typeof fn === "function") (this as any)[name] = fn.bind(this);
    }
  }

  get version(): number {
    return this._abi.version;
  }

  /** True when this instance runs the standalone WASI WebAssembly module. */
  get isWasi(): boolean {
    return this._abi.runtime.isWasm;
  }

  /** True when this instance runs the native libjabr C ABI (regular host build). */
  get isNative(): boolean {
    return !this._abi.runtime.isWasm;
  }

  get hasTypes(): string[] {
    return ["f32", "f64", "c32", "c64"].filter((t) => this._abi.hasType(t));
  }

  hasType(tag: string): boolean {
    return this._abi.hasType(tag);
  }

  get_num_threads(): number {
    return this._defaultThreads;
  }

  set_num_threads(n: number): void {
    if (!Number.isInteger(n) || n < 1)
      throw new RangeError("thread count must be a positive integer");
    this._defaultThreads = n;
  }

  _resolveThreads(threads?: number): number {
    const t = threads ?? this._defaultThreads;
    if (!Number.isInteger(t) || t < 1)
      throw new InvalidThreadCount(`invalid thread count ${String(t)}`);
    return t;
  }

  _workspaceHandle(tag: Dtype, threads: number, ws?: WorkspaceLike | Workspace | any): any {
    if (ws instanceof Workspace) {
      if (ws.closed) throw new InvalidArgument("workspace is closed");
      if (ws.dtype !== tag)
        throw new InvalidArgument(`workspace dtype ${ws.dtype} does not match ${tag}`);
      if (threads > ws.maxThreads)
        throw new InvalidThreadCount(
          `workspace max_threads ${ws.maxThreads} < requested ${threads}`,
        );
      return ws._handle();
    }
    if (ws && typeof ws === "object" && "dtype" in ws && "maxThreads" in ws && "_handle" in ws) {
      if ((ws as any).closed) throw new InvalidArgument("workspace is closed");
      if ((ws as any).dtype !== tag)
        throw new InvalidArgument(`workspace dtype ${(ws as any).dtype} does not match ${tag}`);
      if (threads > (ws as any).maxThreads)
        throw new InvalidThreadCount(
          `workspace max_threads ${(ws as any).maxThreads} < requested ${threads}`,
        );
      return (ws as any)._handle();
    }
    if (ws !== undefined && ws !== null) {
      // Raw handle; trust caller.
      return ws;
    }
    if (!this._abi.hasType(tag)) {
      throw new InvalidArgument(
        `libjabr was not compiled with scalar type ${tag}; build with -Dtypes=f32,f64,c32,c64 or all`,
      );
    }
    const entry = this._workspaces.get(tag);
    if (!entry || entry.maxThreads < threads) {
      if (entry) {
        try {
          this._abi.workspaceDestroy(tag, entry.handle);
        } catch {
          // ignore
        }
      }
      const handle = this._abi.workspaceCreate(tag, Math.max(threads, 1));
      this._workspaces.set(tag, { handle, maxThreads: Math.max(threads, 1) });
      return handle;
    }
    return entry.handle;
  }

  _requireType(tag: Dtype): void {
    if (!this._abi.hasType(tag)) {
      throw new InvalidArgument(
        `libjabr was not compiled with scalar type ${tag}. ` +
          (this.target === "frontend"
            ? "Rebuild jabr.wasm with `jabr-build --types all --force` (or `zig build wasi -Dtypes=all`)."
            : "Rebuild libjabr with `jabr-build --types all --force` (or `zig build lib -Dtypes=all`)."),
      );
    }
  }

  _registerSparseFactor(factor: SparseFactorization): void {
    this._sparseFactors.add(factor);
  }

  _unregisterSparseFactor(factor: SparseFactorization): void {
    this._sparseFactors.delete(factor);
  }

  // ------------------------------------------------------------------------
  // Constructors
  // ------------------------------------------------------------------------

  rowMajor(...args: any[]): RowMajorMatrix {
    const m = this._createDense(0, args);
    return m as RowMajorMatrix;
  }

  colMajor(...args: any[]): ColMajorMatrix {
    const m = this._createDense(1, args);
    return m as ColMajorMatrix;
  }

  private _createDense(layout: LayoutCode, args: any[]): JabrMatrix {
    let m: JabrMatrix;
    if (layout === 0) {
      m = new RowMajorMatrix(...args);
    } else {
      m = new ColMajorMatrix(...args);
    }
    m._jabr = this;
    this._requireType(m.dtype);
    return m;
  }

  matrix(source?: any, options: MatrixOptions = {}): JabrMatrix {
    checkOptions(options, ["dtype", "ld", "data", "offset", "layout", "copy", "cols"], "matrix");
    if (source !== undefined && typeof source !== "number" && (options as any)?.cols !== undefined)
      throw new InvalidArgument("matrix: the cols option only applies to matrix(rows, { cols })");
    options = options ?? {};
    const layout = layoutCode(options.layout);
    if (source === undefined)
      throw new InvalidArgument("matrix(source, options) requires a source");
    if (typeof source === "number" && typeof options === "object" && "cols" in (options as any)) {
      const { cols, ...rest } = options as any;
      return this._createDense(layout, [source, cols, rest]);
    }
    if (source instanceof JabrMatrix || isMatrixLike(source)) {
      // Always a fresh copy: buffer options do not apply, and copy: false
      // cannot be honoured.
      checkOptions(options, ["dtype", "layout", "copy"], "matrix(matrix)");
      if (options.copy === false)
        throw new InvalidArgument(
          "matrix(matrix, { copy: false }): converting a matrix always copies; use the matrix itself",
        );
      const out = allocateMatrix(
        layout,
        source.rows,
        source.cols,
        (options.dtype ?? source.dtype) as Dtype,
        this,
      );
      for (let i = 0; i < source.rows; i++) {
        for (let j = 0; j < source.cols; j++) out.set(i, j, source.get(i, j));
      }
      return out;
    }
    if (
      source &&
      typeof source === "object" &&
      !Array.isArray(source) &&
      !ArrayBuffer.isView(source) &&
      "data" in source &&
      "rows" in source &&
      "cols" in source
    ) {
      const d = source as any;
      const o: any = { ...options };
      // Every descriptor field is kept; an option that contradicts the
      // descriptor is an error rather than a silent override.
      for (const key of ["ld", "dtype", "offset"] as const) {
        if (d[key] === undefined) continue;
        if (o[key] !== undefined && o[key] !== d[key])
          throw new InvalidArgument(
            `matrix: option ${key}=${String(o[key])} contradicts the descriptor's ${key}=${String(d[key])}`,
          );
        o[key] = d[key];
      }
      let descLayout: LayoutCode = layout;
      if (d.layout !== undefined) {
        descLayout = descriptorLayout(d.layout);
        if (options.layout !== undefined && layout !== descLayout)
          throw new InvalidArgument(
            `matrix: option layout=${String(options.layout)} contradicts the descriptor's layout=${String(d.layout)}`,
          );
      }
      delete o.layout;
      return this._createDense(descLayout, [d.data, d.rows, d.cols, o]);
    }
    return this._createDense(layout, [source, options]);
  }

  zeros(rows: number, cols: number, options: MatrixOptions = {}): JabrMatrix {
    checkOptions(options, ["dtype", "layout"], "zeros");
    options = options ?? {};
    const layout = layoutCode(options.layout);
    return this._createDense(layout, [rows, cols, options]);
  }

  ones(rows: number, cols: number, options: MatrixOptions = {}): JabrMatrix {
    const m = this.zeros(rows, cols, options);
    const one = scalarOne(m.dtype);
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) m.set(i, j, one);
    return m;
  }

  eye(n: number, options: MatrixOptions = {}): JabrMatrix {
    const m = this.zeros(n, n, options);
    const one = scalarOne(m.dtype);
    for (let i = 0; i < n; i++) m.set(i, i, one);
    return m;
  }

  identity(n: number, options: MatrixOptions = {}): JabrMatrix {
    return this.eye(n, options);
  }

  vector(values: ArrayLike<any> | number, options: any = {}): JabrVector {
    checkOptions(options, ["dtype", "offset", "inc"], "vector");
    options = options ?? {};
    const v =
      typeof values === "number"
        ? new JabrVector(values, options)
        : new JabrVector(values as any, options);
    v._jabr = this;
    this._requireType(v.dtype);
    return v;
  }

  // ------------------------------------------------------------------------
  // Views
  // ------------------------------------------------------------------------

  transpose(A: MatrixLike): MatrixLike {
    return A.transpose();
  }
  adjoint(A: MatrixLike): MatrixLike {
    return A.adjoint();
  }
  conj(A: MatrixLike): MatrixLike {
    return A.conj();
  }
  lower(A: MatrixLike): MatrixLike {
    return A.lower();
  }
  upper(A: MatrixLike): MatrixLike {
    return A.upper();
  }
  unitlower(A: MatrixLike): MatrixLike {
    return A.unitlower();
  }
  unitupper(A: MatrixLike): MatrixLike {
    return A.unitupper();
  }
  symmetric(A: MatrixLike, uplo: "U" | "L" | boolean = "U"): MatrixLike {
    return A.symmetric(uplo);
  }
  hermitian(A: MatrixLike, uplo: "U" | "L" | boolean = "U"): MatrixLike {
    return A.hermitian(uplo);
  }

  // NumPy-style creation aliases (high-level; see jabr.numpy for the full namespace).
  array(source: any, options: any = {}): any {
    return this.numpy.array(source, options);
  }
  asarray(source: any, options: any = {}): any {
    return this.numpy.asarray(source, options);
  }
  matmul(a: any, b: any, outOrOpts?: any): any {
    return this.numpy.matmul(a, b, outOrOpts);
  }
  vdot(a: any, b: any, out?: any): any {
    return this.numpy.vdot(a, b, out);
  }
  outer(a: any, b: any, out?: any): any {
    return this.numpy.outer(a, b, out);
  }
  slogdet(a: any, opts: any = {}): [any, number] {
    return this.numpy.linalg.slogdet(a, opts);
  }
  solve_triangular(a: any, b: any, opts: any = {}): any {
    return this.numpy.linalg.solve_triangular(a, b, opts);
  }

  // Julia LinearAlgebra-style helpers -------------------------------------

  /** Conjugating inner product (Julia `LinearAlgebra.dot`). */
  dot(a: any, b: any): number | Complex {
    const av = isJabrVector(a) || this._looksLikeVector(a);
    const bv = isJabrVector(b) || this._looksLikeVector(b);
    if (av && bv) {
      const x = this._toVector(a, undefined);
      const y = this._toVector(b, undefined);
      if (x.length !== y.length)
        throw new DimensionMismatch(`dot: lengths ${x.length} and ${y.length} differ`);
      const tag = promoteDtype(x.dtype, y.dtype);
      const xx = x.dtype === tag ? x : copyAsDtypeVector(x, tag, this);
      const yy = y.dtype === tag ? y : copyAsDtypeVector(y, tag, this);
      return this.BLAS.dot(xx, yy);
    }
    const Am = this._toMatrix(a, undefined);
    const Bm = this._toMatrix(b, undefined);
    if (Am.rows !== Bm.rows || Am.cols !== Bm.cols) {
      throw new DimensionMismatch(
        `dot: shapes (${Am.rows},${Am.cols}) and (${Bm.rows},${Bm.cols}) differ`,
      );
    }
    const tag = promoteDtype(Am.dtype, Bm.dtype);
    let sum: ScalarValue = isComplex(tag) ? { re: 0, im: 0 } : 0;
    for (let i = 0; i < Am.rows; i++) {
      for (let j = 0; j < Am.cols; j++) {
        let xv: any = Am.get(i, j);
        let yv: any = Bm.get(i, j);
        if (Am.dtype !== tag) xv = isComplex(tag) ? { re: toComplex(xv).re, im: 0 } : xv;
        if (Bm.dtype !== tag) yv = isComplex(tag) ? { re: toComplex(yv).re, im: 0 } : yv;
        if (isComplex(tag)) xv = conjValue(tag, xv);
        sum = addScalar(tag, sum, mulScalar(tag, xv, yv));
      }
    }
    return sum as any;
  }

  norm(x: any, ordOrOpts: any = null, axis: number | null = null, keepdims = false): any {
    if (ordOrOpts && typeof ordOrOpts === "object" && !Array.isArray(ordOrOpts)) {
      const o = ordOrOpts as any;
      checkOptions(o, ["ord", "axis", "keepdims"], "norm");
      const kd = boolOpt(o.keepdims, false, "norm: keepdims");
      return computeNorm(this, x, o.ord ?? null, o.axis ?? null, kd);
    }
    return computeNorm(this, x, ordOrOpts, axis, boolOpt(keepdims, false, "norm: keepdims"));
  }

  normalize(x: any, ord: any = null): any {
    const n = this.norm(x, ord);
    if (n === 0) throw new InvalidArgument("normalize: zero norm");
    if (isJabrVector(x) || this._looksLikeVector(x)) {
      const v = this._toVector(x, undefined);
      const out = allocateVector(v.length, v.dtype, this);
      const inv = 1 / n;
      for (let i = 0; i < v.length; i++) out.set(i, mulScalar(v.dtype, v.get(i), inv as any));
      return out;
    }
    const M = isMatrixLike(x) ? x : this._toMatrix(x, undefined);
    const out = allocateMatrix(M.layout, M.rows, M.cols, M.dtype, this);
    const inv = 1 / n;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) out.set(i, j, mulScalar(M.dtype, M.get(i, j), inv as any));
    }
    return out;
  }

  inv(A: MatrixLike | any, opts: OperationOptions = {}): MatrixLike {
    checkOptions(opts, ["threads", "ws", "check"], "inv");
    opts = opts ?? {};
    if (!isMatrixLike(A)) A = this._toMatrix(A, undefined);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`inv requires a square matrix, got ${A.rows}\u00d7${A.cols}`);
    const tag = A.dtype;
    const I = allocateMatrix(A.layout, A.rows, A.cols, tag, this);
    const one = isComplex(tag) ? { re: 1, im: 0 } : 1;
    for (let i = 0; i < A.rows; i++) I.set(i, i, one);
    const F = this.lu(A, opts);
    const sol = F.solve(I, { threads: opts.threads, ws: opts.ws });
    const out = allocateMatrix(A.layout, A.rows, A.cols, tag, this);
    for (let i = 0; i < A.rows; i++) for (let j = 0; j < A.cols; j++) out.set(i, j, sol.get(i, j));
    return out;
  }

  tr(A: MatrixLike, k = 0): number | Complex {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    const start = Math.max(0, -k);
    const end = Math.min(M.rows, M.cols - k);
    let sum: ScalarValue = isComplex(M.dtype) ? { re: 0, im: 0 } : 0;
    for (let i = start; i < end; i++) sum = addScalar(M.dtype, sum, M.get(i, i + k));
    return sum as any;
  }

  diag(a: any, k = 0): any {
    if (isJabrVector(a) || this._looksLikeVector(a)) {
      const v = this._toVector(a, undefined);
      const n = v.length + Math.abs(k);
      const out = allocateMatrix(0, n, n, v.dtype, this);
      for (let i = 0; i < v.length; i++) {
        if (k >= 0) out.set(i, i + k, v.get(i));
        else out.set(i - k, i, v.get(i));
      }
      return out;
    }
    const M = isMatrixLike(a) ? a : this._toMatrix(a, undefined);
    const start = Math.max(0, -k);
    const end = Math.min(M.rows, M.cols - k);
    const len = Math.max(0, end - start);
    const v = allocateVector(len, M.dtype, this);
    for (let i = 0; i < len; i++) v.set(i, M.get(start + i, start + i + k));
    return v;
  }

  diagm(v: any, k = 0): JabrMatrix {
    const d = this.diag(v, k);
    if (!isMatrixLike(d)) throw new InvalidArgument("diagm expects a vector");
    return d as JabrMatrix;
  }

  triu(A: any, k = 0): JabrMatrix {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    const out = allocateMatrix(M.layout, M.rows, M.cols, M.dtype, this);
    const zero = isComplex(M.dtype) ? { re: 0, im: 0 } : 0;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) out.set(i, j, j - i >= k ? M.get(i, j) : zero);
    }
    return out;
  }

  tril(A: any, k = 0): JabrMatrix {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    const out = allocateMatrix(M.layout, M.rows, M.cols, M.dtype, this);
    const zero = isComplex(M.dtype) ? { re: 0, im: 0 } : 0;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) out.set(i, j, j - i <= k ? M.get(i, j) : zero);
    }
    return out;
  }

  private _scalarEq(tag: Dtype, a: any, b: any): boolean {
    if (isComplex(tag)) {
      const x = toComplex(a);
      const y = toComplex(b);
      return x.re === y.re && x.im === y.im;
    }
    return Number(a) === Number(b);
  }

  issymmetric(A: any): boolean {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    if (M.rows !== M.cols) return false;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < i; j++) {
        if (!this._scalarEq(M.dtype, M.get(i, j), M.get(j, i))) return false;
      }
      // As in Julia, a NaN diagonal entry is not equal to its transpose.
      const d = toComplex(M.get(i, i));
      if (Number.isNaN(d.re) || Number.isNaN(d.im)) return false;
    }
    return true;
  }

  ishermitian(A: any): boolean {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    if (M.rows !== M.cols) return false;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < i; j++) {
        const v = M.get(j, i);
        const conj = isComplex(M.dtype) ? conjValue(M.dtype, v) : v;
        if (!this._scalarEq(M.dtype, M.get(i, j), conj)) return false;
      }
      // As in Julia, a NaN diagonal entry is not equal to its conjugate.
      const d = toComplex(M.get(i, i));
      if (Number.isNaN(d.re) || Number.isNaN(d.im)) return false;
      if (isComplex(M.dtype) && d.im !== 0) return false;
    }
    return true;
  }

  istriu(A: any, k = 0): boolean {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) {
        if (j - i < k && !isZeroScalar(M.dtype, M.get(i, j))) return false;
      }
    }
    return true;
  }

  istril(A: any, k = 0): boolean {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) {
        if (j - i > k && !isZeroScalar(M.dtype, M.get(i, j))) return false;
      }
    }
    return true;
  }

  isdiag(A: any): boolean {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) {
        if (i !== j && !isZeroScalar(M.dtype, M.get(i, j))) return false;
      }
    }
    return true;
  }

  isposdef(A: any, opts: OperationOptions = {}): boolean {
    checkOptions(opts, ["threads", "ws", "uplo", "upper"], "isposdef");
    opts = opts ?? {};
    const M = isMatrixLike(A) ? A : this._toMatrix(A, undefined);
    // Inputs that cannot be positive definite (not square, complex symmetric)
    // are false up front; setup errors (a type libjabr lacks, a bad thread
    // count or workspace) propagate from cholesky.
    if (M.rows !== M.cols) return false;
    // Like Julia's isposdef, a plain matrix must be Hermitian (Cholesky reads
    // only one triangle); symmetric/Hermitian views and packed matrices are by
    // construction, but a complex symmetric one is not Hermitian.
    const kind = M._kind();
    const structured =
      M instanceof SymmetricView ||
      kind === "sym" ||
      kind === "packed-sym" ||
      kind === "packed-herm";
    if (!structured && !this.ishermitian(M)) return false;
    if (isComplex(M.dtype) && !symmetrySource(M, uploOption(opts, "isposdef")).herm) return false;
    try {
      this.cholesky(M, { ...opts, check: true });
      return true;
    } catch (err) {
      if (err instanceof PosDefError) return false;
      throw err;
    }
  }

  /**
   * Explicitly canonicalize CSC arrays (`rows, cols, colptr, rowval, values[,
   * options]`): sorts each column's rows and sums duplicates into a new matrix.
   */
  canonicalizeCSC(
    rows: number,
    cols: number,
    colptr: ArrayLike<number>,
    rowval: ArrayLike<number>,
    values: any,
    options: SparseMatrixOptions = {},
  ): SparseMatrixCSC {
    const s = SparseMatrixCSC.canonicalize(rows, cols, colptr, rowval, values, options);
    s._jabr = this;
    return s;
  }

  /**
   * Build a canonical 0-based CSC sparse matrix from explicit CSC arrays
   * (`jabr.sparse(rows, cols, colptr, rowval, values[, options])` or the
   * Julia-style `(colptr, rowval, values, rows, cols[, options])`), an object
   * `{ rows, cols, colptr, rowval, values }`, a dense matrix, or a nested array.
   */
  sparse(...args: any[]): SparseMatrixCSC {
    let s: SparseMatrixCSC;
    const first = args[0];
    if (typeof first === "number") {
      s = new SparseMatrixCSC(first, args[1], args[2], args[3], args[4], args[5]);
    } else if (
      args.length >= 5 &&
      first !== null &&
      typeof first === "object" &&
      (Array.isArray(first) || ArrayBuffer.isView(first)) &&
      typeof args[3] === "number" &&
      typeof args[4] === "number"
    ) {
      s = new SparseMatrixCSC(first as any, args[1], args[2], args[3], args[4], args[5]);
    } else if (first instanceof SparseMatrixCSC) {
      const opts = args[1];
      if (opts && typeof opts === "object" && Object.keys(opts).length > 0) {
        s = new SparseMatrixCSC({
          rows: first.rows,
          cols: first.cols,
          colptr: first.colptr,
          rowval: first.rowval,
          values: first.values,
          dtype: first.dtype,
          ...opts,
        });
      } else {
        s = first;
      }
    } else if (isMatrixLike(first) || Array.isArray(first) || ArrayBuffer.isView(first)) {
      s = SparseMatrixCSC.fromDense(first as any, args[1] ?? {});
    } else if (first && typeof first === "object") {
      s = new SparseMatrixCSC({ ...(first as any), ...(args[1] ?? {}) });
    } else {
      s = new SparseMatrixCSC(first, args[1], args[2], args[3], args[4], args[5]);
    }
    s._jabr = this;
    this._requireType(s.dtype);
    return s;
  }

  sparseMatrix(...args: any[]): SparseMatrixCSC {
    return this.sparse(...args);
  }

  // Packed constructors are wired in packed.ts through the owner interface.
  packedSymmetric(source: any, options: any = {}): PackedSymmetric {
    const p = new PackedSymmetric(source, options);
    p._jabr = this;
    this._requireType(p.dtype);
    return p;
  }
  packedHermitian(source: any, options: any = {}): PackedHermitian {
    const p = new PackedHermitian(source, options);
    p._jabr = this;
    this._requireType(p.dtype);
    return p;
  }
  packedTriangular(source: any, options: any = {}): PackedTriangular {
    const p = new PackedTriangular(source, options);
    p._jabr = this;
    this._requireType(p.dtype);
    return p;
  }

  // ------------------------------------------------------------------------
  // Operand conversion and resolution
  // ------------------------------------------------------------------------

  _looksLikeVector(x: unknown): boolean {
    if (isJabrVector(x)) return true;
    if (Array.isArray(x)) {
      if (x.length === 0) return true;
      const first = x[0];
      if (typeof first === "number") return true;
      if (first && typeof first === "object" && !Array.isArray(first)) {
        const o = first as any;
        return "re" in o && "im" in o;
      }
      return false;
    }
    if (x instanceof Float32Array || x instanceof Float64Array) return true;
    return false;
  }

  _toVector(x: any, dtype?: Dtype): JabrVector {
    if (isJabrVector(x)) {
      if (!dtype || x.dtype === dtype) return x as JabrVector;
      return copyAsDtypeVector(x, dtype, this);
    }
    const tag =
      dtype ??
      (x instanceof Float32Array
        ? "f32"
        : Array.isArray(x) && x.some((v: any) => isComplexValue(v))
          ? "c64"
          : "f64");
    this._requireType(tag);
    const v = new JabrVector(x, { dtype: tag });
    v._jabr = this;
    return v;
  }

  _toMatrix(x: any, dtype?: Dtype): JabrMatrix {
    if (isMatrixLike(x)) {
      if (!dtype || x.dtype === dtype) {
        if (x instanceof JabrMatrix) return x;
        return materializeMatrixLike(x);
      }
      return copyAsDtypeMatrix(x, dtype, this);
    }
    if (isJabrVector(x)) {
      const v = dtype && x.dtype !== dtype ? copyAsDtypeVector(x, dtype, this) : x;
      const col = allocateMatrix(1, v.length, 1, v.dtype, this);
      for (let i = 0; i < v.length; i++) col.set(i, 0, v.get(i));
      return col;
    }
    if (Array.isArray(x)) {
      if (
        x.length > 0 &&
        !Array.isArray(x[0]) &&
        !(x[0] && typeof x[0] === "object" && "rows" in x[0])
      ) {
        const v = this._toVector(x, dtype);
        return vectorAsColumnMatrix(v, this, dtype ?? v.dtype);
      }
      const m = this.matrix(x, { dtype });
      if (dtype && m.dtype !== dtype) return copyAsDtypeMatrix(m, dtype, this);
      return m;
    }
    if (x instanceof Float32Array || x instanceof Float64Array) {
      const v = this._toVector(x, dtype);
      return vectorAsColumnMatrix(v, this, dtype ?? v.dtype);
    }
    throw new InvalidArgument("expected a matrix, vector, nested array or typed array");
  }

  private _resolve(op: MatrixLike): Resolved {
    if (op._kind() === "dense") {
      const info = op._denseInfo();
      return {
        kind: "dense",
        info,
        rows: op.rows,
        cols: op.cols,
        dtype: op.dtype,
        layout: op.layout,
        original: op,
      };
    }
    if (op._kind() === "tri") {
      const tri = (op as any)._resolveTri() as TriInfo;
      return {
        kind: "tri",
        tri,
        rows: op.rows,
        cols: op.cols,
        dtype: op.dtype,
        layout: op.layout,
        original: op,
      };
    }
    if (op._kind() === "sym") {
      const sym = (op as any)._resolveSym() as SymInfo;
      return {
        kind: "sym",
        sym,
        herm: (op as any).isHermitian ?? true,
        rows: op.rows,
        cols: op.cols,
        dtype: op.dtype,
        layout: op.layout,
        original: op,
      };
    }
    if (isPacked(op)) {
      const materialized = (op as any).toMatrix() as JabrMatrix;
      const info = materialized._denseInfo();
      return {
        kind: "dense",
        info,
        rows: materialized.rows,
        cols: materialized.cols,
        dtype: materialized.dtype,
        layout: materialized.layout,
        original: materialized,
      };
    }
    throw new InvalidArgument(`unsupported operand kind ${op._kind()}`);
  }

  private _coerceResolved(r: Resolved, dtype: Dtype): Resolved {
    if (r.dtype === dtype) return r;
    const conv = copyAsDtypeMatrix(r.original, dtype, this);
    const info = conv._denseInfo();
    return {
      kind: "dense",
      info,
      rows: conv.rows,
      cols: conv.cols,
      dtype,
      layout: conv.layout,
      original: conv,
    };
  }

  private _resultLayout(r: Resolved): LayoutCode {
    return r.layout;
  }

  // ------------------------------------------------------------------------
  // Matrix products and solves
  // ------------------------------------------------------------------------

  mul(A: any, B: any, opts: { alpha?: ScalarValue; threads?: number; ws?: Workspace } = {}): any {
    // No beta: mul returns a new product (use mulInto to accumulate into C).
    checkOptions(opts, ["alpha", "threads", "ws"], "mul");
    opts = opts ?? {};
    if (isMatrixLike(A) && this._looksLikeVector(B)) {
      return this._mulMatrixVector(A as MatrixLike, B, opts);
    }
    if (!isMatrixLike(A)) {
      throw new InvalidArgument("mul: left operand must be a Jabr matrix or matrix view");
    }
    if (!isMatrixLike(B)) {
      throw new InvalidArgument("mul: right operand must be a Jabr matrix/view (or use a vector)");
    }
    const tag = promoteDtype(A.dtype, B.dtype);
    this._requireType(tag);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (ra.cols !== rb.rows) {
      throw new DimensionMismatch(
        `mul: dimension mismatch (${ra.rows}\u00d7${ra.cols} * ${rb.rows}\u00d7${rb.cols})`,
      );
    }
    const alpha = opts.alpha ?? scalarOne(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const layout = this._resultLayout(ra);
    const C = allocateMatrix(layout, ra.rows, rb.cols, tag, this);
    const cref = C._denseInfo().ref;

    if (ra.kind === "dense" && rb.kind === "dense") {
      this._abi.gemm(
        tag,
        ws,
        cref,
        ra.info.ref,
        denseOpCode(ra.info),
        rb.info.ref,
        denseOpCode(rb.info),
        alpha,
        scalarZero(tag),
        threads,
      );
      return C;
    }
    if (ra.kind === "sym") {
      const Bmat =
        rb.kind === "dense"
          ? rb
          : (this._coerceResolved(
              this._resolve(materializeMatrixLike((rb as any).original)),
              tag,
            ) as ResolvedDense);
      if (Bmat.kind !== "dense")
        throw new InvalidArgument("internal: expected dense right operand");
      this._abi.symm(
        tag,
        ws,
        cref,
        ra.sym.ref,
        ra.sym.upper,
        ra.herm,
        ra.sym.conjA,
        Bmat.info.ref,
        denseOpCode(Bmat.info),
        alpha,
        scalarZero(tag),
        true,
        threads,
      );
      return C;
    }
    if (rb.kind === "sym") {
      const Amat =
        ra.kind === "dense"
          ? ra
          : (this._coerceResolved(
              this._resolve(materializeMatrixLike((ra as any).original)),
              tag,
            ) as ResolvedDense);
      if (Amat.kind !== "dense") throw new InvalidArgument("internal: expected dense left operand");
      this._abi.symm(
        tag,
        ws,
        cref,
        rb.sym.ref,
        rb.sym.upper,
        rb.herm,
        rb.sym.conjA,
        Amat.info.ref,
        denseOpCode(Amat.info),
        alpha,
        scalarZero(tag),
        false,
        threads,
      );
      return C;
    }
    if (ra.kind === "tri") {
      const Bmat =
        rb.kind === "dense"
          ? rb
          : (this._coerceResolved(
              this._resolve(materializeMatrixLike((rb as any).original)),
              tag,
            ) as ResolvedDense);
      if (Bmat.kind !== "dense")
        throw new InvalidArgument("internal: expected dense right operand");
      copyLogicalInto(Bmat.original, C);
      this._abi.trmm(
        tag,
        ws,
        ra.tri.ref,
        ra.tri.upper,
        triOpCode(ra.tri),
        ra.tri.unit,
        cref,
        alpha,
        true,
        threads,
      );
      return C;
    }
    if (rb.kind === "tri") {
      const Amat =
        ra.kind === "dense"
          ? ra
          : (this._coerceResolved(
              this._resolve(materializeMatrixLike((ra as any).original)),
              tag,
            ) as ResolvedDense);
      if (Amat.kind !== "dense") throw new InvalidArgument("internal: expected dense left operand");
      copyLogicalInto(Amat.original, C);
      this._abi.trmm(
        tag,
        ws,
        rb.tri.ref,
        rb.tri.upper,
        triOpCode(rb.tri),
        rb.tri.unit,
        cref,
        alpha,
        false,
        threads,
      );
      return C;
    }
    throw new InvalidArgument("unsupported operands for mul");
  }

  private _mulMatrixVector(
    A: MatrixLike,
    B: any,
    opts: { alpha?: ScalarValue; beta?: ScalarValue; threads?: number; ws?: Workspace } = {},
  ): JabrVector {
    const v = this._looksLikeVector(B) ? this._toVector(B, undefined) : null;
    if (!v) throw new InvalidArgument("expected a vector right-hand side");
    const tag = promoteDtype(A.dtype, v.dtype);
    this._requireType(tag);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rv = v.dtype === tag ? v : copyAsDtypeVector(v, tag, this);
    if (ra.cols !== rv.length) {
      throw new DimensionMismatch(
        `mul: dimension mismatch (${ra.rows}\u00d7${ra.cols} * vector length ${rv.length})`,
      );
    }
    if (ra.kind !== "dense") {
      const col = allocateMatrix(1, rv.length, 1, tag, this);
      for (let i = 0; i < rv.length; i++) col.set(i, 0, rv.get(i));
      const res = this.mul(ra.original, col, opts) as JabrMatrix;
      const out = allocateVector(ra.rows, tag, this);
      for (let i = 0; i < ra.rows; i++) out.set(i, res.get(i, 0));
      return out;
    }
    const alpha = opts.alpha ?? scalarOne(tag);
    const out = allocateVector(ra.rows, tag, this);
    // gemv: y = alpha op(A) x + beta y; beta = 0 strong zero.
    this._abi.callStatus(
      tag,
      "gemv",
      [
        { kind: "mat", value: ra.info.ref },
        { kind: "int", value: denseOpCode(ra.info) },
        { kind: "vec", value: rv._vecRef() },
        { kind: "vec", value: out._vecRef(), dir: "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: scalarZero(tag), tag },
      ],
      "i32",
      "gemv",
    );
    return out;
  }

  mulInto(
    C: MatrixLike,
    A: any,
    B: any,
    alpha: ScalarValue = 1,
    beta: ScalarValue = 0,
    opts: OperationOptions = {},
  ): MatrixLike {
    checkOptions(opts, ["threads", "ws"], "mulInto");
    opts = opts ?? {};
    if (!isMatrixLike(C)) throw new InvalidArgument("mulInto: destination must be a matrix");
    if (!isMatrixLike(A) || !isMatrixLike(B))
      throw new InvalidArgument("mulInto: A and B must be matrices");
    const tag = promoteDtype(C.dtype, A.dtype, B.dtype);
    this._requireType(tag);
    if (C.dtype !== tag)
      throw new InvalidArgument(
        `mulInto: destination dtype ${C.dtype} must be the promoted dtype ${tag}`,
      );
    if (C.rows !== (A as any).rows || C.cols !== (B as any).cols) {
      throw new DimensionMismatch(
        `mulInto: destination ${C.rows}\u00d7${C.cols} does not match result ${(A as any).rows}\u00d7${(B as any).cols}`,
      );
    }
    // A structured destination (triangular/symmetric view) cannot hold a
    // general product: reject it before anything is written, rather than
    // failing part-way through the element-wise update below.
    if (C._kind() !== "dense")
      throw new InvalidArgument("mulInto: destination must be a dense matrix or dense view");
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._coerceResolved(this._resolve(A as MatrixLike), tag);
    const rb = this._coerceResolved(this._resolve(B as MatrixLike), tag);
    if (ra.kind === "dense" && rb.kind === "dense") {
      // A dense destination or transposed dense view is written directly; a
      // conjugated view or structured destination throws (no hidden copy).
      const cref = this._outputRef(C, tag);
      this._abi.gemm(
        tag,
        ws,
        cref,
        ra.info.ref,
        denseOpCode(ra.info),
        rb.info.ref,
        denseOpCode(rb.info),
        alpha,
        beta,
        threads,
      );
      return C;
    }
    // General destination (view) or structured operands: compute product and combine.
    const result = this.mul(A as MatrixLike, B as MatrixLike, { alpha: 1, threads, ws });
    const Cview = C;
    for (let i = 0; i < C.rows; i++) {
      for (let j = 0; j < C.cols; j++) {
        let v = mulScalar(tag, alpha, result.get(i, j));
        if (!isZeroScalar(tag, beta)) v = addScalar(tag, v, mulScalar(tag, beta, Cview.get(i, j)));
        Cview.set(i, j, v);
      }
    }
    return C;
  }

  // In-place B = A*B (lmul) / B = B*A (rmul) is only defined for triangular A,
  // computed in place with TRMM. A general A would overwrite B while the
  // product still reads it, needing a hidden temporary copy: that throws.
  private _triInplace(A: MatrixLike, B: MatrixLike, side: "L" | "R", name: string, opts: any) {
    if (!isMatrixLike(A) || !isMatrixLike(B))
      throw new InvalidArgument(`${name}: A and B must be matrices`);
    if (this._resolve(A).kind !== "tri")
      throw new InvalidArgument(
        `${name}: an in-place product with a general (non-triangular) matrix overwrites an ` +
          "operand it still reads, so it would need a hidden temporary and Jabr never copies " +
          "silently. Use mul()/mulInto() with a separate destination, or pass a triangular view",
      );
    if (B.rows !== (side === "L" ? A.cols : B.rows) || B.cols !== (side === "R" ? A.rows : B.cols))
      throw new DimensionMismatch(`${name}: B must have the shape of the product`);
    return this.trmmInto(A, B, { ...opts, side });
  }

  lmul(A: MatrixLike, B: MatrixLike, opts: OperationOptions = {}): MatrixLike {
    checkOptions(opts, ["threads", "ws"], "lmul");
    return this._triInplace(A, B, "L", "lmul", opts);
  }

  lmulInto(A: MatrixLike, B: MatrixLike, opts: OperationOptions = {}): MatrixLike {
    return this.lmul(A, B, opts);
  }

  rmul(B: MatrixLike, A: MatrixLike, opts: OperationOptions = {}): MatrixLike {
    checkOptions(opts, ["threads", "ws"], "rmul");
    return this._triInplace(A, B, "R", "rmul", opts);
  }

  rmulInto(B: MatrixLike, A: MatrixLike, opts: OperationOptions = {}): MatrixLike {
    return this.rmul(B, A, opts);
  }

  ldiv(A: MatrixLike, B: any, opts: OperationOptions = {}): any {
    checkOptions(opts, ["threads", "ws", "check"], "ldiv");
    opts = opts ?? {};
    const solveOpts = { threads: opts.threads, ws: opts.ws };
    if (!isMatrixLike(A)) throw new InvalidArgument("ldiv: left operand must be a matrix or view");
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`ldiv: matrix must be square, got ${A.rows}\u00d7${A.cols}`);
    const rhsIsVector = this._looksLikeVector(B);
    if (rhsIsVector) {
      const v = this._toVector(B, undefined);
      const tag = promoteDtype(A.dtype, v.dtype);
      this._requireType(tag);
      const ra = this._coerceResolved(this._resolve(A), tag);
      if (v.length !== A.rows)
        throw new DimensionMismatch(`ldiv: rhs length ${v.length} != ${A.rows}`);
      if (ra.kind === "tri") {
        const threads = this._resolveThreads(opts.threads);
        const ws = this._workspaceHandle(tag, threads, opts.ws);
        const col = allocateMatrix(1, v.length, 1, tag, this);
        for (let i = 0; i < v.length; i++)
          col.set(i, 0, v.dtype === tag ? v.get(i) : this._convertScalar(v.get(i), v.dtype, tag));
        const cref = col._denseInfo().ref;
        this._abi.trsm(
          tag,
          ws,
          ra.tri.ref,
          ra.tri.upper,
          triOpCode(ra.tri),
          ra.tri.unit,
          cref,
          scalarOne(tag),
          true,
          threads,
        );
        const out = allocateVector(ra.rows, tag, this);
        for (let i = 0; i < out.length; i++) out.set(i, col.get(i, 0));
        return out;
      }
      const F = this.lu(ra.original as MatrixLike, opts);
      return F.solve(v, solveOpts);
    }
    const Bm = this._toMatrix(B, undefined);
    const tag = promoteDtype(A.dtype, Bm.dtype);
    this._requireType(tag);
    const ra = this._coerceResolved(this._resolve(A), tag);
    if (Bm.rows !== A.rows) throw new DimensionMismatch(`ldiv: rhs rows ${Bm.rows} != ${A.rows}`);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    if (ra.kind === "tri") {
      const X = allocateMatrix(Bm.layout, Bm.rows, Bm.cols, tag, this);
      copyLogicalInto(Bm, X);
      const xref = X._denseInfo().ref;
      this._abi.trsm(
        tag,
        ws,
        ra.tri.ref,
        ra.tri.upper,
        triOpCode(ra.tri),
        ra.tri.unit,
        xref,
        scalarOne(tag),
        true,
        threads,
      );
      return X;
    }
    const F = this.lu(ra.original as MatrixLike, opts);
    return F.solve(Bm, solveOpts);
  }

  ldivInto(A: MatrixLike, B: any, opts: OperationOptions = {}): any {
    if (!isJabrVector(B) && !isMatrixLike(B))
      throw new InvalidArgument(
        "ldivInto solves in place and needs a JabrVector/JabrMatrix right-hand side; " +
          "use ldiv() for a new result",
      );
    requireDenseInplace(B, "ldivInto");
    const sol = this.ldiv(A, B, opts);
    requireInplaceDtype(B.dtype, sol.dtype, "ldivInto");
    if (isJabrVector(B)) {
      for (let i = 0; i < B.length; i++) B.set(i, (sol as JabrVector).get(i));
      return B;
    }
    for (let i = 0; i < B.rows; i++) for (let j = 0; j < B.cols; j++) B.set(i, j, sol.get(i, j));
    return B;
  }

  solve(A: MatrixLike, B: any, opts: OperationOptions = {}): any {
    return this.ldiv(A, B, opts);
  }

  solveInto(A: MatrixLike, B: any, opts: OperationOptions = {}): any {
    return this.ldivInto(A, B, opts);
  }

  rdiv(B: any, A: MatrixLike, opts: OperationOptions = {}): any {
    checkOptions(opts, ["threads", "ws", "check"], "rdiv");
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("rdiv: right operand must be a matrix or view");
    const Bm = this._toMatrix(B, undefined);
    if (Bm.cols !== A.rows)
      throw new DimensionMismatch(
        `rdiv: dimension mismatch (${Bm.rows}\u00d7${Bm.cols} / ${A.rows}\u00d7${A.cols})`,
      );
    const tag = promoteDtype(A.dtype, Bm.dtype);
    this._requireType(tag);
    const ra = this._coerceResolved(this._resolve(A), tag);
    if (ra.kind === "tri") {
      const threads = this._resolveThreads(opts.threads);
      const ws = this._workspaceHandle(tag, threads, opts.ws);
      const X = allocateMatrix(Bm.layout, Bm.rows, A.cols, tag, this);
      copyLogicalInto(Bm, X);
      const xref = X._denseInfo().ref;
      this._abi.trsm(
        tag,
        ws,
        ra.tri.ref,
        ra.tri.upper,
        triOpCode(ra.tri),
        ra.tri.unit,
        xref,
        scalarOne(tag),
        false,
        threads,
      );
      return X;
    }
    // General dense: X = (A^T \ B^T)^T
    const At = A.transpose();
    const Bt = Bm.transpose();
    const sol = this.ldiv(At, Bt, opts) as MatrixLike;
    const result = allocateMatrix(Bm.layout, Bm.rows, A.cols, tag, this);
    for (let i = 0; i < result.rows; i++) {
      for (let j = 0; j < result.cols; j++) result.set(i, j, sol.get(j, i));
    }
    return result;
  }

  rdivInto(B: any, A: MatrixLike, opts: OperationOptions = {}): any {
    if (!isMatrixLike(B))
      throw new InvalidArgument(
        "rdivInto solves in place and needs a JabrMatrix left-hand side; use rdiv() for a new result",
      );
    requireDenseInplace(B, "rdivInto");
    const sol = this.rdiv(B, A, opts);
    requireInplaceDtype(B.dtype, sol.dtype, "rdivInto");
    for (let i = 0; i < B.rows; i++) for (let j = 0; j < B.cols; j++) B.set(i, j, sol.get(i, j));
    return B;
  }

  private _convertScalar(v: number | Complex, from: Dtype, to: Dtype): ScalarValue {
    if (isComplex(to) && !isComplex(from)) return { re: v as number, im: 0 };
    if (!isComplex(to) && isComplex(from)) return (v as Complex).re;
    return v as ScalarValue;
  }

  // ------------------------------------------------------------------------
  // BLAS-3 sugar
  // ------------------------------------------------------------------------

  private _parseTrans(value: unknown): "N" | "T" | "C" {
    return normalizeOp(value ?? "N", "N");
  }

  private _parseUploDefault(value: unknown, fallback: "U" | "L" = "L"): "U" | "L" {
    return normalizeUplo(value, fallback);
  }

  private _alphaBeta(
    tag: Dtype,
    opts: any,
    defaults: { alpha?: number; beta?: number } = {},
  ): [ScalarValue, ScalarValue] {
    const alpha = opts.alpha ?? defaults.alpha ?? scalarOne(tag);
    const beta = opts.beta ?? defaults.beta ?? scalarZero(tag);
    return [alpha, beta];
  }

  gemm(A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, GEMM_KEYS, "gemm");
    opts = opts ?? {};
    const rows = this._parseTrans(opts.transa) === "N" ? A.rows : A.cols;
    const cols = this._parseTrans(opts.transb) === "N" ? B.cols : B.rows;
    const C = this.zeros(rows, cols, {
      dtype: promoteDtype(A.dtype, B.dtype),
      layout: A.layout === 0 ? "row" : "col",
    });
    this.gemmInto(C, A, B, opts);
    return C;
  }

  gemmInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, GEMM_KEYS, "gemmInto");
    opts = opts ?? {};
    const tag = promoteDtype(C.dtype, A.dtype, B.dtype);
    const [alpha, beta] = this._alphaBeta(tag, opts);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (ra.kind !== "dense" || rb.kind !== "dense")
      throw new InvalidArgument("gemm requires dense operands");
    const cOut = this._outputRef(C, tag);
    // Op bits compose by XOR: the view's own transpose/conjugation and transa/transb.
    this._abi.gemm(
      tag,
      ws,
      cOut,
      ra.info.ref,
      denseOpCode(ra.info) ^ transCode(this._parseTrans(opts.transa)),
      rb.info.ref,
      denseOpCode(rb.info) ^ transCode(this._parseTrans(opts.transb)),
      alpha,
      beta,
      threads,
    );
    return C;
  }

  gemmt(A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, [...GEMM_KEYS, "uplo"], "gemmt");
    opts = opts ?? {};
    const n = this._parseTrans(opts.transa) === "N" ? A.rows : A.cols;
    const C = this.zeros(n, n, {
      dtype: promoteDtype(A.dtype, B.dtype),
      layout: A.layout === 0 ? "row" : "col",
    });
    this.gemmtInto(C, A, B, opts);
    return C;
  }

  gemmtInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, [...GEMM_KEYS, "uplo"], "gemmtInto");
    opts = opts ?? {};
    const tag = promoteDtype(C.dtype, A.dtype, B.dtype);
    const upper = this._parseUploDefault(opts.uplo, "U") === "U";
    const alpha = opts.alpha ?? scalarOne(tag);
    const beta = opts.beta ?? scalarZero(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (ra.kind !== "dense" || rb.kind !== "dense")
      throw new InvalidArgument("gemmt requires dense operands");
    const cOut = this._outputRef(C, tag);
    // Op bits compose by XOR: the view's own transpose/conjugation and transa/transb.
    this._abi.gemmt(
      tag,
      ws,
      cOut,
      upper,
      ra.info.ref,
      denseOpCode(ra.info) ^ transCode(this._parseTrans(opts.transa)),
      rb.info.ref,
      denseOpCode(rb.info) ^ transCode(this._parseTrans(opts.transb)),
      alpha,
      beta,
      threads,
    );
    return C;
  }

  syrk(A: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, RANKK_KEYS, "syrk");
    opts = opts ?? {};
    const n = this._rankkOrder(A, opts);
    const C = this.zeros(n, n, { dtype: A.dtype, layout: "row" });
    this.syrkInto(C, A, opts);
    return C;
  }

  syrkInto(C: MatrixLike, A: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, RANKK_KEYS, "syrkInto");
    opts = opts ?? {};
    return this._rankkInto(C, A, null, false, opts, "syrk");
  }

  syr2k(A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, RANK2K_KEYS, "syr2k");
    opts = opts ?? {};
    const n = this._rankkOrder(A, opts);
    const C = this.zeros(n, n, { dtype: promoteDtype(A.dtype, B.dtype), layout: "row" });
    this.syr2kInto(C, A, B, opts);
    return C;
  }

  syr2kInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, RANK2K_KEYS, "syr2kInto");
    opts = opts ?? {};
    return this._rankkInto(C, A, B, false, opts, "syr2k");
  }

  herk(A: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, RANKK_KEYS, "herk");
    opts = opts ?? {};
    const n = this._rankkOrder(A, opts);
    const C = this.zeros(n, n, { dtype: A.dtype, layout: "row" });
    this.herkInto(C, A, opts);
    return C;
  }

  herkInto(C: MatrixLike, A: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, RANKK_KEYS, "herkInto");
    opts = opts ?? {};
    return this._rankkInto(C, A, null, true, opts, "herk");
  }

  her2k(A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, RANK2K_KEYS, "her2k");
    opts = opts ?? {};
    const n = this._rankkOrder(A, opts);
    const C = this.zeros(n, n, { dtype: promoteDtype(A.dtype, B.dtype), layout: "row" });
    this.her2kInto(C, A, B, opts);
    return C;
  }

  her2kInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, RANK2K_KEYS, "her2kInto");
    opts = opts ?? {};
    return this._rankkInto(C, A, B, true, opts, "her2k");
  }

  /** Order of a rank-k result: rows of op(A) for the `trans` option. */
  private _rankkOrder(A: MatrixLike, opts: any): number {
    return this._parseTrans(opts.trans ?? opts.transa) === "N" ? A.rows : A.cols;
  }

  private _rankkInto(
    C: MatrixLike,
    A: MatrixLike,
    B: MatrixLike | null,
    herm: boolean,
    opts: any,
    what: string,
  ): MatrixLike {
    const tag = promoteDtype(C.dtype, A.dtype, ...(B ? [B.dtype] : []));
    const upper = this._parseUploDefault(opts.uplo, "L") === "U";
    const trans = opts.trans ?? opts.transa ?? "N";
    const opA = this._parseTrans(trans);
    // Hermitian updates use the conjugate transpose; a plain transpose is only
    // the same operation for real data, so 'T' on complex data is an error.
    const hermCode = (t: string, flag: string): number => {
      if (t === "N") return 0;
      if (t === "T" && isComplex(tag))
        throw new InvalidArgument(
          `${what}: ${flag}='T' is not supported for complex data; use 'C'`,
        );
      return 3;
    };
    const opCodeA = herm ? hermCode(opA, "trans") : opA === "N" ? 0 : opA === "T" ? 1 : 3;
    let opCodeB = 0;
    if (B) {
      const tb = this._parseTrans(opts.transb ?? trans);
      opCodeB = herm ? hermCode(tb, "transb") : tb === "N" ? 0 : tb === "T" ? 1 : 3;
    }
    const alpha = opts.alpha ?? scalarOne(tag);
    const beta = opts.beta ?? scalarZero(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = B ? this._coerceResolved(this._resolve(B), tag) : null;
    if (ra.kind !== "dense" || (rb && rb.kind !== "dense"))
      throw new InvalidArgument(`${what} requires dense operands`);
    const cOut = this._outputRef(C, tag);
    this._abi.rankk(
      tag,
      ws,
      cOut,
      upper,
      herm,
      ra.info.ref,
      // Op bits compose by XOR with the view's own transpose/conjugation.
      opCodeA ^ denseOpCode(ra.info),
      rb ? rb.info.ref : null,
      rb ? opCodeB ^ denseOpCode(rb.info) : opCodeB,
      alpha,
      beta,
      threads,
    );
    return C;
  }

  symm(A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, SYMM_KEYS, "symm");
    opts = opts ?? {};
    const C = this._symmOutput(A, B, opts);
    this.symmInto(C, A, B, opts);
    return C;
  }

  /** The zeroed destination of `symm`/`hemm`: A*op(B) (side L) or op(B)*A (side R). */
  private _symmOutput(A: MatrixLike, B: MatrixLike, opts: any): JabrMatrix {
    const sideLeft = normalizeSide(opts.side, "L") === "L";
    const opB = this._parseTrans(opts.transb ?? opts.transa ?? "N");
    const bRows = opB === "N" ? B.rows : B.cols;
    const bCols = opB === "N" ? B.cols : B.rows;
    return this.zeros(sideLeft ? A.rows : bRows, sideLeft ? bCols : A.cols, {
      dtype: promoteDtype(A.dtype, B.dtype),
      layout: A.layout === 0 ? "row" : "col",
    });
  }

  symmInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, SYMM_KEYS, "symmInto");
    opts = opts ?? {};
    return this._symmInto(C, A, B, false, opts);
  }

  hemm(A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, SYMM_KEYS, "hemm");
    opts = opts ?? {};
    const C = this._symmOutput(A, B, opts);
    this.hemmInto(C, A, B, opts);
    return C;
  }

  hemmInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, SYMM_KEYS, "hemmInto");
    opts = opts ?? {};
    return this._symmInto(C, A, B, true, opts);
  }

  private _symmInto(
    C: MatrixLike,
    A: MatrixLike,
    B: MatrixLike,
    herm: boolean,
    opts: any,
  ): MatrixLike {
    const tag = promoteDtype(C.dtype, A.dtype, B.dtype);
    const sideLeft = normalizeSide(opts.side, "L") === "L";
    const upper = this._parseUploDefault(opts.uplo, "L") === "U";
    const opB = this._parseTrans(opts.transb ?? opts.transa ?? "N");
    const opCodeB = opB === "N" ? 0 : opB === "T" ? 1 : 3;
    const alpha = opts.alpha ?? scalarOne(tag);
    const beta = opts.beta ?? scalarZero(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._resolve(A);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (rb.kind !== "dense") throw new InvalidArgument("symm/hemm requires a dense B");
    // hemm of a complex symmetric view would mirror it with conjugation,
    // computing with a different matrix than the view: throw instead.
    if (herm && ra.kind === "sym" && !ra.herm && isComplex(tag))
      throw new InvalidArgument("hemm: a complex symmetric view needs symm (not hemm)");
    let aRef: MatRef;
    let upperFlag = upper;
    let conjA = false;
    let hermFlag = herm;
    if (ra.kind === "sym" && ra.dtype === tag) {
      // Symmetric/Hermitian view: the descriptor, triangle and conjugation of
      // its base storage.
      aRef = ra.sym.ref;
      upperFlag = ra.sym.upper;
      conjA = ra.sym.conjA;
      hermFlag = herm || ra.herm;
    } else if (ra.kind === "dense") {
      // A dense view reads the requested triangle of its logical values: a
      // transposed view reads the opposite triangle of the base storage,
      // which for a Hermitian matrix also conjugates it.
      const da = this._coerceResolved(ra, tag) as ResolvedDense;
      aRef = da.info.ref;
      upperFlag = upper !== da.info.transpose;
      conjA = da.info.conj !== (herm && da.info.transpose);
    } else {
      // Other structured operands (or a dtype change): copy the full logical
      // matrix, whose every triangle is valid.
      const da = this._coerceResolved(
        this._resolve(materializeMatrixLike(A)),
        tag,
      ) as ResolvedDense;
      aRef = da.info.ref;
      hermFlag = herm || (ra.kind === "sym" && ra.herm);
    }
    const cOut = this._outputRef(C, tag);
    this._abi.symm(
      tag,
      ws,
      cOut,
      aRef,
      upperFlag,
      hermFlag,
      conjA,
      rb.info.ref,
      // Op bits compose by XOR with B's own transpose/conjugation view.
      opCodeB ^ denseOpCode(rb.info),
      alpha,
      beta,
      sideLeft,
      threads,
    );
    return C;
  }

  trmm(A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, TRI_KEYS, "trmm");
    opts = opts ?? {};
    const C = allocateMatrix(B.layout, B.rows, B.cols, promoteDtype(A.dtype, B.dtype), this);
    copyLogicalInto(B, C);
    this.trmmInto(A, C, opts);
    return C;
  }

  trmmInto(A: MatrixLike, X: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, TRI_KEYS, "trmmInto");
    opts = opts ?? {};
    return this._triInto(A, X, opts, true);
  }

  trsm(A: MatrixLike, B: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, TRI_KEYS, "trsm");
    opts = opts ?? {};
    const C = allocateMatrix(B.layout, B.rows, B.cols, promoteDtype(A.dtype, B.dtype), this);
    copyLogicalInto(B, C);
    this.trsmInto(A, C, opts);
    return C;
  }

  trsmInto(A: MatrixLike, X: MatrixLike, opts: any = {}): MatrixLike {
    checkOptions(opts, TRI_KEYS, "trsmInto");
    opts = opts ?? {};
    return this._triInto(A, X, opts, false);
  }

  private _triInto(A: MatrixLike, X: MatrixLike, opts: any, isTrmm: boolean): MatrixLike {
    const what = isTrmm ? "trmm" : "trsm";
    const tag = promoteDtype(A.dtype, X.dtype);
    const sideLeft = normalizeSide(opts.side, "L") === "L";
    let upperDefault = normalizeUplo(opts.uplo, "L") === "U";
    const trans = normalizeOp(opts.transa ?? opts.trans ?? "N", "N");
    let unitFlag = normalizeDiag(opts.diag, "N") === "U";
    const alpha = opts.alpha ?? scalarOne(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const xOut = this._outputRef(X, tag);
    let ra = this._resolve(A);
    if (ra.kind !== "tri" && ra.kind !== "dense")
      throw new InvalidArgument(`${what} requires a triangular or dense operand`);
    if (ra.kind === "tri") {
      // A triangular view carries its own triangle and unit flag: an explicit
      // option contradicting it throws instead of being ignored.
      const viewUpper = ra.tri.upper !== ra.tri.transpose;
      if (opts.uplo !== undefined && (normalizeUplo(opts.uplo) === "U") !== viewUpper)
        throw new InvalidArgument(
          `${what}: uplo=${String(opts.uplo)} contradicts the ${viewUpper ? "upper" : "lower"} triangular view`,
        );
      if (opts.diag !== undefined && normalizeDiag(opts.diag) === "N" && ra.tri.unit)
        throw new InvalidArgument(`${what}: diag="N" contradicts the unit-diagonal view`);
    }
    if (ra.kind === "tri" && ra.dtype !== tag) {
      // Converting a triangular view to the promoted dtype copies its
      // logical (viewed) values into a dense matrix: keep its triangle.
      upperDefault = ra.tri.upper !== ra.tri.transpose;
      unitFlag = unitFlag || ra.tri.unit;
    }
    // A factor of another dtype is converted (never reinterpreted).
    ra = this._coerceResolved(ra, tag);
    let ref: MatRef;
    let upper: boolean;
    let viewTr: boolean;
    let viewCj: boolean;
    if (ra.kind === "tri") {
      // The stored triangle the kernel reads (`upper` of the descriptor,
      // before op) does not change with the op.
      ref = ra.tri.ref;
      upper = ra.tri.upper;
      viewTr = ra.tri.transpose;
      viewCj = ra.tri.conj;
      unitFlag = unitFlag || ra.tri.unit;
    } else {
      const info = (ra as ResolvedDense).info;
      ref = info.ref;
      // `uplo` names a triangle of the logical (viewed) matrix; a transposed
      // view stores it as the opposite triangle of its base.
      upper = upperDefault !== info.transpose;
      viewTr = info.transpose;
      viewCj = info.conj;
    }
    // The requested op composes with the view's own transpose/conjugation.
    const reqTr = trans === "T" || trans === "C";
    const reqCj = trans === "C";
    const opA = opCode(viewTr !== reqTr, viewCj !== reqCj);
    if (isTrmm) this._abi.trmm(tag, ws, ref, upper, opA, unitFlag, xOut, alpha, sideLeft, threads);
    else this._abi.trsm(tag, ws, ref, upper, opA, unitFlag, xOut, alpha, sideLeft, threads);
    return X;
  }

  rankUpdate(P: any, x: any, y?: any, alphaOrOpts: any = {}): any {
    return packedRankUpdate(this, P, x, y, alphaOrOpts);
  }

  private _outputRef(C: MatrixLike, tag: Dtype): MatRef {
    if (C.dtype !== tag)
      throw new InvalidArgument(`destination dtype ${C.dtype} does not match ${tag}`);
    if (C instanceof JabrMatrix) {
      return {
        data: C.data,
        offset: C.offset,
        rows: C.rows,
        cols: C.cols,
        ld: C.ld,
        layout: C.layout,
      };
    }
    if (C._kind() === "dense") {
      const info = C._denseInfo();
      if (info.conj)
        throw new InvalidArgument("cannot write through a conjugated view as an output");
      if (!info.transpose) {
        return info.ref;
      }
      // A transposed view is the physical descriptor with rows/cols and layout swapped.
      const ref = info.ref;
      return {
        data: ref.data,
        offset: ref.offset,
        rows: ref.cols,
        cols: ref.rows,
        ld: ref.ld,
        layout: ref.layout === 0 ? 1 : 0,
      };
    }
    throw new InvalidArgument("destination must be a dense matrix or dense view");
  }

  // ------------------------------------------------------------------------
  // Factorizations
  // ------------------------------------------------------------------------

  /** Sparse Cholesky `A = L L^H` of a square SPD sparse matrix. */
  sparseCholesky(A: any, opts: SparseFactorOptions = {}): SparseCholeskyFactor {
    return new SparseCholeskyFactor(this, A, opts);
  }

  /** Sparse `L D L^T` factorization of a square symmetric sparse matrix. */
  sparseLdlt(A: any, opts: SparseFactorOptions = {}): SparseLDLTFactor {
    return new SparseLDLTFactor(this, A, opts);
  }

  sparseLDLT(A: any, opts: SparseFactorOptions = {}): SparseLDLTFactor {
    return this.sparseLdlt(A, opts);
  }

  /** Sparse partial-pivoting LU factorization of a square sparse matrix. */
  sparseLU(A: any, opts: SparseFactorOptions = {}): SparseLUFactor {
    return new SparseLUFactor(this, A, opts);
  }

  sparseLu(A: any, opts: SparseFactorOptions = {}): SparseLUFactor {
    return this.sparseLU(A, opts);
  }

  /** Sparse Householder QR factorization (`rows >= cols`; least-squares solves). */
  sparseQR(A: any, opts: SparseFactorOptions = {}): SparseQRFactor {
    return new SparseQRFactor(this, A, opts);
  }

  sparseQr(A: any, opts: SparseFactorOptions = {}): SparseQRFactor {
    return this.sparseQR(A, opts);
  }

  cholesky(A: MatrixLike, opts: OperationOptions = {}): CholeskyFactor {
    checkOptions(opts, ["threads", "ws", "check", "uplo", "upper"], "cholesky");
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("cholesky: expected a matrix");
    if (A.rows !== A.cols)
      throw new DimensionMismatch(
        `cholesky requires a square matrix, got ${A.rows}\u00d7${A.cols}`,
      );
    const tag = A.dtype;
    this._requireType(tag);
    const { input, upper, herm } = symmetrySource(A, uploOption(opts, "cholesky"));
    if (isComplex(tag) && !herm) {
      throw new InvalidArgument(
        "cholesky needs a Hermitian matrix; got a complex symmetric (non-Hermitian) one",
      );
    }
    const n = A.rows;
    const L = allocateMatrix("col", n, n, tag, this);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const check = boolOpt(opts.check, true, "cholesky: check");
    const res = this._abi.raw(tag, "cholesky_factor", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: L._denseInfo().ref, dir: "out" },
      { kind: "int", value: upper ? 1 : 0 },
      { kind: "int", value: herm ? 1 : 0 },
      { kind: "int", value: check ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" },
    ]);
    const info = Number(res.outs[0] ?? 0);
    const st = Number(res.value);
    if (st !== 0) throw errorFromStatus(st, "cholesky_factor", info);
    return new CholeskyFactor(this, L, upper ? "U" : "L", info, threads);
  }

  ldlt(A: MatrixLike, opts: OperationOptions = {}): LDLTFactor {
    checkOptions(opts, LDLT_KEYS, "ldlt");
    opts = opts ?? {};
    const pivot = opts.pivot ?? true;
    if (typeof pivot !== "boolean")
      throw new InvalidArgument(`ldlt: pivot must be true or false, got ${String(pivot)}`);
    return this._ldlt(A, pivot, opts);
  }

  bunchkaufman(A: MatrixLike, opts: OperationOptions = {}): LDLTFactor {
    checkOptions(opts, LDLT_KEYS, "bunchkaufman");
    opts = opts ?? {};
    if (opts.pivot !== undefined && opts.pivot !== true)
      throw new InvalidArgument(
        "bunchkaufman is always pivoted; use ldlt(A, { pivot: false }) for unpivoted LDLT",
      );
    return this._ldlt(A, true, opts);
  }

  private _ldlt(A: MatrixLike, pivot: boolean, opts: OperationOptions): LDLTFactor {
    if (!isMatrixLike(A)) throw new InvalidArgument("ldlt: expected a matrix");
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`ldlt requires a square matrix, got ${A.rows}\u00d7${A.cols}`);
    const tag = A.dtype;
    this._requireType(tag);
    const { input, upper, herm } = symmetrySource(A, uploOption(opts, "ldlt"));
    const n = A.rows;
    const L = allocateMatrix("col", n, n, tag, this);
    const D = allocateMatrix("col", n, n, tag, this);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const check = boolOpt(opts.check, true, "ldlt: check");
    const suffix = pivot ? "ldlt_factor_0b" : "ldlt_unpivoted_factor_0b";
    const res = this._abi.raw(tag, suffix, [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: L._denseInfo().ref, dir: "out" },
      { kind: "mat", value: D._denseInfo().ref, dir: "out" },
      { kind: "sizeArray", count: n, dir: "out" },
      { kind: "u8Array", count: n, dir: "out" },
      { kind: "int", value: upper ? 1 : 0 },
      { kind: "int", value: herm ? 1 : 0 },
      { kind: "int", value: check ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" },
    ]);
    const st = Number(res.value);
    const perm = res.outs[0] as number[] | undefined;
    const page = res.outs[1] as Uint8Array | undefined;
    const info = Number(res.outs[2] ?? 0);
    if (st !== 0) throw errorFromStatus(st, suffix, info);
    const p = perm ? Array.from(perm, (x) => Number(x)) : Array.from({ length: n }, (_, i) => i);
    const block2: boolean[] = [];
    for (let i = 0; i < n; i++) block2.push(Boolean(page ? page[i] : 0));
    const Ddiag: ScalarValue[] = new Array(n);
    const Dsub: ScalarValue[] = new Array(n).fill(scalarZero(tag));
    let i = 0;
    while (i < n) {
      if (i + 1 < n && block2[i]) {
        Ddiag[i] = D.get(i, i);
        Ddiag[i + 1] = D.get(i + 1, i + 1);
        Dsub[i] = D.get(i + 1, i);
        Dsub[i + 1] = scalarZero(tag);
        i += 2;
      } else {
        Ddiag[i] = D.get(i, i);
        Dsub[i] = scalarZero(tag);
        i += 1;
      }
    }
    return new LDLTFactor(this, L, Ddiag, Dsub, p, block2, upper ? "U" : "L", herm, info, threads);
  }

  lu(A: MatrixLike, opts: OperationOptions = {}): LUFactor {
    // Always partially pivoted: a `pivot` option is rejected, not ignored.
    checkOptions(opts, ["threads", "ws", "check"], "lu");
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("lu: expected a matrix");
    const tag = A.dtype;
    this._requireType(tag);
    const input = factorDenseInput(A, this);
    const m = input.rows;
    const n = input.cols;
    const k = Math.min(m, n);
    const F = allocateMatrix("col", m, n, tag, this);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const check = boolOpt(opts.check, true, "lu: check");
    const res = this._abi.raw(tag, "lu_factor_0b", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: F._denseInfo().ref, dir: "out" },
      { kind: "sizeArray", count: k, dir: "out" },
      { kind: "int", value: check ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" },
    ]);
    const st = Number(res.value);
    const piv = res.outs[0] as number[] | undefined;
    const info = Number(res.outs[1] ?? 0);
    if (st !== 0) throw errorFromStatus(st, "lu_factor", info);
    const ipiv = Array.from({ length: k }, (_, idx) => Number(piv ? piv[idx] : idx));
    const p = Array.from({ length: m }, (_, idx) => idx);
    for (let i = 0; i < k; i++) {
      const pivrow = ipiv[i];
      if (pivrow < 0 || pivrow >= m)
        throw new InvalidArgument(`lu_factor: invalid pivot ${pivrow}`);
      const tmp = p[i];
      p[i] = p[pivrow];
      p[pivrow] = tmp;
    }
    return new LUFactor(this, F, p, ipiv, info, threads);
  }

  qr(A: MatrixLike, opts: OperationOptions = {}): QRFactor {
    checkOptions(opts, ["threads", "ws", "pivot", "full"], "qr");
    opts = opts ?? {};
    const pivot = boolOpt(opts.pivot, false, "qr: pivot");
    const full = boolOpt(opts.full, false, "qr: full");
    if (!isMatrixLike(A)) throw new InvalidArgument("qr: expected a matrix");
    const tag = A.dtype;
    this._requireType(tag);
    const input = factorDenseInput(A, this);
    const m = input.rows;
    const n = input.cols;
    const k = Math.min(m, n);
    const F = allocateMatrix("col", m, n, tag, this);
    const tau = new (typedArrayFor(tag))(k * components(tag));
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const res = this._abi.raw(tag, "qr_factor_0b", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: F._denseInfo().ref, dir: "out" },
      { kind: "typedArray", tag, count: k, value: tau, dir: "out" },
      { kind: "sizeArray", count: n, dir: "out" },
      { kind: "int", value: pivot ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" },
    ]);
    const st = Number(res.value);
    const tauOut = res.outs[0] as RealTypedArray;
    const piv = res.outs[1] as number[] | undefined;
    const info = Number(res.outs[2] ?? 0);
    if (st !== 0) throw errorFromStatus(st, "qr_factor", info);
    const p = Array.from({ length: n }, (_, i) => Number(piv ? piv[i] : i));
    return new QRFactor(this, F, tauOut, p, full, pivot, info, threads);
  }

  lq(A: MatrixLike, opts: OperationOptions = {}): LQFactor {
    checkOptions(opts, ["threads", "ws"], "lq");
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("lq: expected a matrix");
    const tag = A.dtype;
    this._requireType(tag);
    const input = factorDenseInput(A, this);
    const m = input.rows;
    const n = input.cols;
    // At = adjoint(A) column-major n x m
    const At = allocateMatrix("col", n, m, tag, this);
    const herm = isComplex(tag);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < m; j++) {
        let v = input.get(j, i);
        if (herm) v = conjValue(tag, v) as any;
        At.set(i, j, v);
      }
    }
    const qr = this.qr(At, { ...opts, full: false, pivot: false });
    // QRFactor internals: constructor threads default; keep solve threads from opts via owner default
    return new LQFactor(this, qr, m, n);
  }

  /**
   * Eigendecomposition. Symmetric/Hermitian views (`symmetric`/`hermitian`,
   * packed ones) or `hermitian: true` use the Hermitian solver (real ascending
   * values, orthonormal vectors); other matrices use the general solver.
   */
  eigen(A: MatrixLike, opts: OperationOptions = {}): EigenFactor {
    checkOptions(opts, EIGEN_KEYS, "eigen");
    return this._eigen(A, true, opts);
  }

  /** Eigenvalues only (same solver choice as `eigen`). */
  eigvals(A: MatrixLike, opts: OperationOptions = {}): Array<number | Complex> {
    checkOptions(opts, EIGEN_KEYS, "eigvals");
    return this._eigen(A, false, opts).values;
  }

  private _eigen(A: MatrixLike, wantVectors: boolean, opts: OperationOptions): EigenFactor {
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("eigen: expected a matrix");
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`eigen requires a square matrix, got ${A.rows}\u00d7${A.cols}`);
    const tag = A.dtype;
    this._requireType(tag);
    const hopt = opts.hermitian;
    if (hopt !== undefined && typeof hopt !== "boolean")
      throw new InvalidArgument(`eigen: hermitian must be true or false, got ${String(hopt)}`);
    const kind = A._kind();
    const symView =
      A instanceof SymmetricView ||
      kind === "sym" ||
      kind === "packed-sym" ||
      kind === "packed-herm";
    // Validate uplo up front: views use their own triangle and the general
    // path never reads it, so a typo would otherwise pass silently.
    const uplo = uploOption(opts, "eigen");
    if (uplo !== undefined) normalizeUplo(uplo);
    const src = symmetrySource(A, uplo);
    const symHerm = !isComplex(tag) || src.herm;
    // A complex Symmetric view mirrors its triangle without conjugation; the
    // Hermitian solver would read it as conj-mirrored, so refuse rather than
    // silently return a wrong decomposition.
    if (hopt === true && symView && !symHerm)
      throw new InvalidArgument(
        "eigen: hermitian=true on a complex Symmetric (non-Hermitian) view; use hermitian=false or a Hermitian view",
      );
    const herm = hopt ?? (symView && symHerm);
    const n = A.rows;
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    if (herm) {
      const V = wantVectors ? allocateMatrix("col", n, n, tag, this) : null;
      const res = this._abi.raw(tag, "eigen_sym", [
        { kind: "ws", value: ws },
        { kind: "mat", value: src.input._denseInfo().ref },
        { kind: "realArray", tag, count: n, dir: "out" },
        { kind: "mat", value: V ? V._denseInfo().ref : null, dir: "out" },
        { kind: "int", value: src.upper ? 1 : 0 },
        { kind: "int", value: 1 },
        { kind: "size", value: threads },
        { kind: "sizeOut" },
      ]);
      const values = res.outs[0] as RealTypedArray;
      const info = Number(res.outs[1] ?? 0);
      const st = Number(res.value);
      if (st !== 0) throw errorFromStatus(st, "eigen", info);
      return new EigenFactor(this, tag, values, V, true, n, info);
    }
    const ctag = complexDtypeOf(tag);
    const input = factorDenseInput(A, this);
    const V = wantVectors ? allocateMatrix("col", n, n, ctag, this) : null;
    const res = this._abi.raw(tag, "eigen_general", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "typedArray", tag: ctag, count: n, dir: "out" },
      { kind: "mat", value: V ? V._denseInfo().ref : null, dir: "out", _tag: ctag },
      { kind: "size", value: threads },
      { kind: "sizeOut" },
    ]);
    const values = res.outs[0] as RealTypedArray;
    const info = Number(res.outs[1] ?? 0);
    const st = Number(res.value);
    if (st !== 0) throw errorFromStatus(st, "eigen", info);
    return new EigenFactor(this, tag, values, V, false, n, info);
  }

  /** Singular value decomposition (thin by default, `full: true` for square factors). */
  svd(A: MatrixLike, opts: OperationOptions = {}): SVDFactor {
    checkOptions(opts, ["threads", "ws", "full"], "svd");
    opts = opts ?? {};
    const full: unknown = opts.full;
    if (full !== undefined && typeof full !== "boolean")
      throw new InvalidArgument(`svd: full must be true or false, got ${String(full)}`);
    return this._svd(A, full === true, true, opts);
  }

  /** Singular values only, descending. */
  svdvals(A: MatrixLike, opts: OperationOptions = {}): number[] {
    checkOptions(opts, ["threads", "ws"], "svdvals");
    opts = opts ?? {};
    return this._svd(A, false, false, opts).S;
  }

  private _svd(
    A: MatrixLike,
    full: boolean,
    wantVectors: boolean,
    opts: OperationOptions,
  ): SVDFactor {
    if (!isMatrixLike(A)) throw new InvalidArgument("svd: expected a matrix");
    const tag = A.dtype;
    this._requireType(tag);
    const input = factorDenseInput(A, this);
    const m = input.rows;
    const n = input.cols;
    const k = Math.min(m, n);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const U = wantVectors ? allocateMatrix("col", m, full ? m : k, tag, this) : null;
    const Vt = wantVectors ? allocateMatrix("col", full ? n : k, n, tag, this) : null;
    const res = this._abi.raw(tag, "svd_factor", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: U ? U._denseInfo().ref : null, dir: "out" },
      { kind: "realArray", tag, count: k, dir: "out" },
      { kind: "mat", value: Vt ? Vt._denseInfo().ref : null, dir: "out" },
      { kind: "int", value: full ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" },
    ]);
    const S = res.outs[0] as RealTypedArray;
    const info = Number(res.outs[1] ?? 0);
    const st = Number(res.value);
    if (st !== 0) throw errorFromStatus(st, "svd", info);
    return new SVDFactor(this, tag, U, S, Vt, full, m, n, info);
  }

  factorize(A: MatrixLike, opts: OperationOptions = {}): LUFactor {
    return this.lu(A, opts);
  }

  det(x: DenseFactorization | MatrixLike | any, opts: OperationOptions = {}): number | Complex {
    checkOptions(opts, ["threads", "ws", "check"], "det");
    opts = opts ?? {};
    if (x instanceof DenseFactorization) return x.det();
    const M = isMatrixLike(x) ? x : this._toMatrix(x, undefined);
    // A singular matrix has determinant zero (LinearAlgebra.det): no LU check.
    return this.lu(M, { ...opts, check: opts?.check ?? false }).det();
  }
  logabsdet(
    x: DenseFactorization | MatrixLike | any,
    opts: OperationOptions = {},
  ): [number, number | Complex] {
    checkOptions(opts, ["threads", "ws", "check"], "logabsdet");
    opts = opts ?? {};
    if (x instanceof DenseFactorization) return x.logabsdet();
    const M = isMatrixLike(x) ? x : this._toMatrix(x, undefined);
    return this.lu(M, { ...opts, check: opts?.check ?? false }).logabsdet();
  }
  logdet(
    x: CholeskyFactor | DenseFactorization | MatrixLike | any,
    opts: OperationOptions = {},
  ): number | Complex {
    checkOptions(opts, ["threads", "ws", "check"], "logdet");
    opts = opts ?? {};
    if (typeof (x as any).logdet === "function") return (x as any).logdet();
    const F =
      x instanceof DenseFactorization
        ? x
        : this.lu(isMatrixLike(x) ? x : this._toMatrix(x, undefined), {
            ...opts,
            check: opts?.check ?? false,
          });
    const [la, s] = F.logabsdet();
    return logdetFromParts(la, s);
  }
  issuccess(F: DenseFactorization): boolean {
    return F.issuccess;
  }

  // Release cached workspaces (not the whole module instance; call close on the loaded instance).
  close(): void {
    if (this._closed) return;
    this._closed = true;
    for (const factor of Array.from(this._sparseFactors)) {
      try {
        factor.free();
      } catch {
        // ignore factor release failures during shutdown
      }
    }
    this._sparseFactors.clear();
    for (const [tag, entry] of this._workspaces) {
      try {
        this._abi.workspaceDestroy(tag, entry.handle);
      } catch {
        // ignored
      }
    }
    this._workspaces.clear();
    this._abi.runtime.destroy();
  }
}

export async function loadJabr(options: LoadOptions = {}): Promise<Jabr> {
  const target = options.target ?? options.mode ?? "auto";
  if (target === "frontend") return jabrOrDestroy(await loadWasmRuntime(options), options);
  if (target === "backend") return jabrOrDestroy(await loadNativeRuntime(options), options);
  if (target !== "auto")
    throw new InvalidArgument(
      `unknown target ${String(target)} (use "frontend", "backend" or "auto")`,
    );
  // Auto: browsers and workers use the standalone WASI module; server runtimes
  // prefer the native C ABI when a library can be found, otherwise (no library,
  // or no Koffi) fall back to the bundled WASM module. A native library that
  // loads but is unusable (e.g. an ABI version mismatch) is an error, not a
  // silent fallback.
  const isBrowser =
    typeof window !== "undefined" || typeof (globalThis as any).WorkerGlobalScope !== "undefined";
  if (!isBrowser) {
    let native: Runtime | undefined;
    try {
      native = await loadNativeRuntime(options);
    } catch (err) {
      // Fall back to WASM only when no native backend exists and none was
      // asked for; a rejected setting, an explicit native setting (even
      // without Koffi) or a library that fails to load is an error.
      const env = (globalThis as any).process?.env ?? {};
      const explicitNative =
        options.library ||
        envValue(env.JABR_LIB) ||
        envValue(env.JABR_NATIVE_DIR) ||
        envValue(env.JABR_LIB_DIR);
      if (explicitNative || !(err instanceof NativeUnavailable)) throw err;
    }
    if (native) return jabrOrDestroy(native, options);
  }
  return jabrOrDestroy(await loadWasmRuntime(options), options);
}

/** Wrap a loaded runtime, releasing it if the Jabr setup (e.g. the ABI check) fails. */
function jabrOrDestroy(runtime: Runtime, options: LoadOptions): Jabr {
  try {
    return new Jabr(runtime, options);
  } catch (err) {
    runtime.destroy();
    throw err;
  }
}

export const createJabr = loadJabr;
export const initJabr = loadJabr;

async function loadWasmRuntime(options: LoadOptions): Promise<Runtime> {
  const { WasmRuntime } = await import("./abi.js");
  if (options.instance) return new WasmRuntime(options.instance);
  const source = options.wasm;
  let bytes: any;
  if (source instanceof WebAssembly.Module) {
    bytes = source;
  } else {
    bytes = await resolveWasmBytes(source);
  }
  const imports: WebAssembly.Imports = {};
  const instantiated = await WebAssembly.instantiate(bytes as any, imports);
  if (instantiated instanceof WebAssembly.Instance) return new WasmRuntime(instantiated);
  return new WasmRuntime(instantiated.instance);
}

async function resolveWasmBytes(source: LoadOptions["wasm"]): Promise<any> {
  if (source === undefined) {
    const base = moduleBaseUrl();
    if (!base)
      throw new JabrError("Could not locate jabr.wasm automatically; pass { wasm: bytesOrPath }");
    return fetchWasm(new URL("../jabr.wasm", base));
  }
  if (source instanceof Uint8Array) return source as any;
  if (source instanceof ArrayBuffer) return source as any;
  if (typeof Response !== "undefined" && source instanceof Response) {
    return new Uint8Array(await source.arrayBuffer());
  }
  if (source instanceof URL) return fetchWasm(source);
  if (typeof source === "string") {
    if (/^https?:\/\//.test(source) || source.startsWith("file://")) {
      return fetchWasm(new URL(source));
    }
    return fetchWasm(source);
  }
  throw new InvalidArgument(
    "unsupported wasm source; pass bytes, ArrayBuffer, Response, URL or a path/URL string",
  );
}

async function fetchWasm(urlOrPath: URL | string): Promise<any> {
  const isUrl = typeof urlOrPath !== "string";
  const href = isUrl ? urlOrPath.href : urlOrPath;
  if (isUrl && href.startsWith("file:")) {
    const path = await fileUrlToPath(urlOrPath as URL);
    return readFileBytes(path);
  }
  if (
    typeof fetch === "function" &&
    (isUrl || /^https?:/.test(href) || typeof window !== "undefined")
  ) {
    const response = await fetch(urlOrPath as any);
    if (!response.ok)
      throw new JabrError(`Failed to fetch ${String(urlOrPath)}: HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  }
  return readFileBytes(href);
}

async function readFileBytes(path: string): Promise<Uint8Array> {
  const g: any = globalThis as any;
  if (g.Deno?.readFile) {
    const data = await g.Deno.readFile(path);
    return data instanceof Uint8Array ? data : new Uint8Array(data);
  }
  if (g.Bun?.file) {
    return new Uint8Array(await g.Bun.file(path).arrayBuffer());
  }
  try {
    const specifier = "node:fs/promises";
    const fs = await import(/* @vite-ignore */ specifier);
    const buf = await fs.readFile(path);
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  } catch (err: any) {
    throw new JabrError(`Could not read WASM file ${path}: ${err?.message ?? err}`);
  }
}

function pathJoin(...parts: string[]): string {
  return parts.join("/").replace(/\/+/g, "/");
}

/**
 * A boolean environment variable: unset or blank gives `fallback`, and an
 * unrecognized value (a typo such as "flase") is an error rather than
 * silently ignored, as in the other bindings.
 */
function envFlag(env: any, name: string, fallback: boolean): boolean {
  const raw = env[name];
  const s = String(raw ?? "")
    .trim()
    .toLowerCase();
  if (s === "") return fallback;
  if (s === "1" || s === "true" || s === "yes" || s === "on") return true;
  if (s === "0" || s === "false" || s === "no" || s === "off") return false;
  throw new JabrError(
    `${name}=${JSON.stringify(String(raw))} is not a boolean (use 1/true/yes/on or 0/false/no/off)`,
  );
}

async function resolveNativeLibrary(options: LoadOptions): Promise<string> {
  const env = (globalThis as any).process?.env ?? {};
  // A blank JABR_NATIVE_DIR counts as unset, as in the other loaders.
  const nativeDirEnv: string | undefined = String(env.JABR_NATIVE_DIR ?? "").trim() || undefined;
  const candidate = options.library ?? envValue(env.JABR_LIB);
  if (candidate) return resolveExplicitLibrary(candidate, options.library ? "library" : "JABR_LIB");
  if (nativeDirEnv) {
    // An explicit override is never silently replaced by another tree.
    const fs = await importNodeFs();
    if (fs && !isJabrNativeDir(fs, await importNodePath(), nativeDirEnv)) {
      throw new JabrError(
        `JABR_NATIVE_DIR=${nativeDirEnv} is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)`,
      );
    }
  }
  const autoBuildEnabled =
    options.autoBuild !== undefined
      ? Boolean(options.autoBuild)
      : envFlag(env, "JABR_AUTO_BUILD", true);
  // Parsed even when automatic builds are off, so a typo is always reported.
  const forceRebuild = envFlag(env, "JABR_REBUILD", false);
  const libDirEnv = envValue(env.JABR_LIB_DIR);
  // JABR_REBUILD rebuilds the source tree once, up front. JABR_LIB_DIR names
  // a prebuilt library: no tree is built for it, and it is still searched
  // first, so a rebuilt JABR_NATIVE_DIR never wins over it. A failed forced
  // rebuild (including no Zig) is an error, as in the other loaders.
  let forcedTried = false;
  let forcedFailure: string | null = null;
  if (autoBuildEnabled && forceRebuild) {
    if (libDirEnv && !nativeDirEnv) {
      (globalThis as any).console?.warn?.(
        "jabr: JABR_REBUILD has no effect with JABR_LIB_DIR alone (a prebuilt library)",
      );
    } else {
      forcedTried = true;
      try {
        const rebuilt = await autoBuildNative(options, true);
        if (rebuilt && !libDirEnv) return rebuilt;
        if (!rebuilt) forcedFailure = "Zig is not installed or no Jabr native/ tree was found";
      } catch (err: any) {
        if (err instanceof RequestedZigError) throw err;
        forcedFailure = String(err?.message ?? err);
      }
      // A requested rebuild that fails is an error, never a reason to load
      // an existing, older library.
      if (forcedFailure) throw new JabrError(`JABR_REBUILD: ${forcedFailure}`);
    }
  }

  const names = nativeLibNames();
  const dirs: string[] = [];
  if (libDirEnv) dirs.push(libDirEnv);
  if (nativeDirEnv) {
    dirs.push(pathJoin(nativeDirEnv, "zig-out", "lib"));
    dirs.push(pathJoin(nativeDirEnv, "zig-out", "bin"));
  }
  // The trees the automatic build may build (see defaultNativeTrees), unless
  // JABR_NATIVE_DIR names the tree to use or JABR_LIB_DIR the only directory
  // to search.
  if (!nativeDirEnv && !libDirEnv) {
    const fsMod = await importNodeFs();
    const pm = await importNodePath();
    if (fsMod) {
      for (const tree of await defaultNativeTrees(fsMod, pm)) {
        for (const sub of ["lib", "bin"]) {
          const p = pathJoin(tree, "zig-out", sub);
          if (!dirs.includes(p)) dirs.push(p);
        }
      }
    }
  }
  const pathMod = await importNodePath();
  const fs = await importNodeFs();
  const rawTypes = options.types ?? env.JABR_TYPES;
  const explicitTypes = rawTypes && String(rawTypes).trim() ? String(rawTypes) : undefined;
  if (explicitTypes && !typeSet(explicitTypes)) {
    throw new InvalidArgument(
      `unknown scalar type in ${JSON.stringify(explicitTypes)}; valid tags are ` +
        `${ALL_TYPE_TAGS.join(", ")} or 'all'`,
    );
  }
  for (const dir of dirs) {
    for (const name of names) {
      // Absolute: join(".", name) is a bare name, which dlopen would look up
      // in the system library paths instead.
      const p = pathMod?.resolve ? pathMod.resolve(dir, name) : `${dir}/${name}`;
      let exists = false;
      try {
        exists = fs.existsSync(p);
      } catch {
        // ignore
      }
      if (!exists) continue;
      // Like the other bindings: rebuild a source-tree library that is older
      // than its sources or lacks the requested scalar types.
      // Types are always checked (every type when JABR_TYPES is unset: another
      // binding may have built a library without types this one uses), but
      // only an explicit request makes a library lacking them an error.
      const state = checkBuiltLib(fs, pathMod, p, explicitTypes ?? "all");
      const lacksRequested =
        (state === "types" || state === "norecord") && explicitTypes !== undefined;
      if (state === "ok") return p;
      // No rebuild when automatic builds are off or for a prebuilt
      // JABR_LIB_DIR library.
      const prebuilt = libDirEnv !== undefined && dir === libDirEnv;
      if (!autoBuildEnabled || prebuilt) {
        if (lacksRequested) {
          throw new JabrError(
            prebuilt
              ? `${p} (JABR_LIB_DIR) was not built for the requested scalar types ` +
                  `(${explicitTypes}); replace it with a build that has them, or unset JABR_LIB_DIR.`
              : `${p} was not built for the requested scalar types (${explicitTypes}); run ` +
                  "`zig build lib -Dtypes=...` in native/" +
                  (autoBuildEnabled ? "." : " or enable automatic builds."),
          );
        }
        // A prebuilt JABR_LIB_DIR library that is older than its sources, or
        // that has no types record, is an error rather than a guess. One that
        // records fewer than every type is fine (types used later that it
        // lacks are reported then). Automatic builds off is the user's
        // explicit choice to use a library as is.
        if (autoBuildEnabled && (state === "stale" || state === "norecord")) {
          throw new JabrError(
            state === "stale"
              ? `${p} (JABR_LIB_DIR) is older than its sources; replace it with a current ` +
                  "build, set JABR_AUTO_BUILD=0 to use it as is, or unset JABR_LIB_DIR."
              : `${p} (JABR_LIB_DIR) has no libjabr.types record next to it, so its scalar ` +
                  "types are unknown; replace it with a build that has the record, set " +
                  "JABR_AUTO_BUILD=0 to use it as is, or unset JABR_LIB_DIR.",
          );
        }
        return p;
      }
      // Rebuild the tree the library came from, not some other checkout.
      const tree = pathMod.dirname(pathMod.dirname(pathMod.dirname(p)));
      let rebuilt: string | null = null;
      let why = `${tree} is not Jabr's native/ tree`;
      if (isJabrNativeDir(fs, pathMod, tree)) {
        try {
          rebuilt = await runZigBuild(
            options.zig ?? envValue(env.JABR_ZIG),
            tree,
            explicitTypes ?? "all",
          );
          // Reached only when the build succeeded but installed no library.
          why = `zig build lib succeeded but installed no libjabr in ${tree}/zig-out`;
        } catch (e: any) {
          if (e instanceof RequestedZigError) throw e;
          rebuilt = null;
          why = String(e?.message ?? e);
        }
      }
      if (rebuilt) return rebuilt;
      // A needed rebuild that fails is an error, never a reason to load the
      // existing, older library; JABR_AUTO_BUILD=0 uses it as is.
      throw new JabrError(
        `rebuilding ${p} failed (set JABR_AUTO_BUILD=0 to use the existing library as is): ${why}`,
      );
    }
  }
  // JABR_LIB_DIR (alone) names a prebuilt library: no tree is built for it.
  if (autoBuildEnabled && !forcedTried && !(libDirEnv && !nativeDirEnv)) {
    const built = await autoBuildNative(options);
    if (built) return built;
  }
  // An explicit native setting that yields no library is an error (never a
  // silent WASM fallback); without one, no native backend is available.
  if (nativeDirEnv || libDirEnv) {
    throw new JabrError(
      `no libjabr was found in ${
        nativeDirEnv ? `JABR_NATIVE_DIR=${nativeDirEnv}` : `JABR_LIB_DIR=${libDirEnv}`
      }` + (autoBuildEnabled ? "" : " and automatic builds are off"),
    );
  }
  throw new NativeUnavailable(
    "Backend mode could not find libjabr. Build it with `zig build lib -Dtypes=all` " +
      "in native/ (Zig 0.17+), or pass { library: '/path/to/libjabr.so' } / set JABR_LIB.",
  );
}

function nativeLibNames(): string[] {
  const os = detectOs();
  return os === "win32"
    ? ["jabr.dll", "libjabr.dll"]
    : os === "darwin"
      ? ["libjabr.dylib", "libjabr.so"]
      : ["libjabr.so", "libjabr.dylib"];
}

/**
 * An explicit library (`{ library }` or JABR_LIB): a file, or a directory
 * holding libjabr, as in the other loaders. A missing path is an error; a
 * bare name without a directory goes to the dynamic loader's search.
 */
async function resolveExplicitLibrary(candidate: string, label: string): Promise<string> {
  const fs = await importNodeFs();
  const pathMod = await importNodePath();
  if (!fs || !pathMod?.join) return candidate;
  let stat: any = null;
  try {
    stat = fs.statSync(candidate);
  } catch {
    stat = null;
  }
  if (stat?.isDirectory()) {
    for (const name of nativeLibNames()) {
      const p = pathMod.join(candidate, name);
      if (fs.existsSync(p)) return pathMod.resolve ? pathMod.resolve(p) : p;
    }
    throw new JabrError(`${label}=${candidate} does not contain libjabr`);
  }
  if (!stat && /[\\/]/.test(candidate)) {
    throw new JabrError(`${label}=${candidate} does not exist`);
  }
  // An existing file is passed as an absolute path: dlopen would search the
  // system library paths for a bare name such as "libjabr.so" instead.
  return stat && pathMod.resolve ? pathMod.resolve(candidate) : candidate;
}

/** Parse the boolean and type-list settings, throwing on an invalid value. */
function validateNativeSettings(options: LoadOptions): void {
  const env = (globalThis as any).process?.env ?? {};
  // An explicit library (options.library or JABR_LIB) is loaded as given and
  // never built, so the build settings in the environment do not apply and
  // a bad one there must not stop it; an explicit options.types is still
  // checked.
  const explicitLibrary = Boolean(options.library ?? envValue(env.JABR_LIB));
  if (!explicitLibrary) {
    if (options.autoBuild === undefined) envFlag(env, "JABR_AUTO_BUILD", true);
    envFlag(env, "JABR_REBUILD", false);
  }
  const rawTypes = explicitLibrary ? options.types : (options.types ?? env.JABR_TYPES);
  if (rawTypes && String(rawTypes).trim() && !typeSet(String(rawTypes))) {
    throw new InvalidArgument(
      `unknown scalar type in ${JSON.stringify(String(rawTypes))}; valid tags are ` +
        `${ALL_TYPE_TAGS.join(", ")} or 'all'`,
    );
  }
}

async function loadNativeRuntime(options: LoadOptions): Promise<Runtime> {
  const { NativeRuntime, getKoffi } = await import("./abi.js");
  // Invalid settings are reported first, even where Koffi is missing (which
  // auto mode turns into a WASM fallback).
  validateNativeSettings(options);
  // Without Koffi no native library can be used: report that (NativeUnavailable)
  // before resolving, which may run a long Zig build.
  await getKoffi();
  const libraryPath = await resolveNativeLibrary(options);
  return NativeRuntime.load(libraryPath);
}

function detectOs(): string {
  const g: any = globalThis as any;
  if (g.process?.platform) return g.process.platform;
  if (g.Deno?.build?.os) {
    const os = String(g.Deno.build.os);
    return os === "windows" ? "win32" : os;
  }
  if (g.navigator?.userAgent?.includes("Windows")) return "win32";
  if (g.navigator?.userAgent?.includes("Mac")) return "darwin";
  return "linux";
}

async function importNodePath(): Promise<any> {
  try {
    const specifier = "node:path";
    return await import(/* @vite-ignore */ specifier);
  } catch {
    return null;
  }
}

async function importNodeFs(): Promise<any> {
  try {
    const specifier = "node:fs";
    return await import(/* @vite-ignore */ specifier);
  } catch {
    return null;
  }
}

// Only Jabr's own Zig sources qualify for `zig build`, which executes build.zig.
function isJabrNativeDir(fs: any, pathMod: any, dir: string): boolean {
  return ["build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig"].every((rel) =>
    fs.existsSync(pathMod?.join ? pathMod.join(dir, ...rel.split("/")) : `${dir}/${rel}`),
  );
}

const ALL_TYPE_TAGS = ["f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128"];

/** The scalar types in a `-Dtypes` list, or null for an invalid list. */
function typeSet(spec: string): Set<string> | null {
  const out = new Set<string>();
  for (const item of spec.split(/[,\s]+/)) {
    const t = item.trim().toLowerCase();
    if (!t) continue;
    if (t === "all" || t === "*") ALL_TYPE_TAGS.forEach((x) => out.add(x));
    else if (ALL_TYPE_TAGS.includes(t)) out.add(t);
    else return null;
  }
  return out.size ? out : null;
}

/**
 * Whether a library found in a Jabr `native/zig-out` tree can be used: "types"
 * when Zig's `libjabr.types` record lacks a requested type (extra types are
 * fine), "stale" when it is older than the Zig sources, otherwise "ok".
 * Libraries outside a `zig-out` tree are not checked.
 */
function checkBuiltLib(
  fs: any,
  pathMod: any,
  libPath: string,
  wantedTypes: string | undefined,
): "ok" | "stale" | "types" | "norecord" {
  if (!fs?.statSync || !pathMod?.dirname) return "ok";
  const zigOut = pathMod.dirname(pathMod.dirname(libPath));
  if (pathMod.basename(zigOut) !== "zig-out") return "ok";
  if (wantedTypes) {
    let record = "";
    try {
      record = String(fs.readFileSync(pathMod.join(zigOut, "lib", "libjabr.types"))).trim();
    } catch {
      // No (readable) record: the library's types are unknown.
      return "norecord";
    }
    // The record is the raw -Dtypes string; like capi.zig, an empty one means
    // every type.
    const built = record ? typeSet(record) : new Set(ALL_TYPE_TAGS);
    const wanted = typeSet(wantedTypes);
    // Extra types are fine: only a missing type forces a rebuild, so bindings
    // that request different sets never rebuild in turn.
    if (!built || !wanted || [...wanted].some((t) => !built.has(t))) return "types";
  }
  const native = pathMod.dirname(zigOut);
  const sources = [pathMod.join(native, "build.zig"), pathMod.join(native, "include", "jabr.h")];
  if (!sources.every((f: string) => fs.existsSync(f))) return "ok";
  const walk = (dir: string) => {
    let entries: any[] = [];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      const full = pathMod.join(dir, e.name);
      if (e.isDirectory()) walk(full);
      else if (e.name.endsWith(".zig")) sources.push(full);
    }
  };
  walk(pathMod.join(native, "src"));
  try {
    const libTime = fs.statSync(libPath).mtimeMs;
    if (sources.some((f: string) => fs.statSync(f).mtimeMs > libTime)) return "stale";
  } catch {
    return "stale";
  }
  return "ok";
}

/** An environment value with surrounding whitespace dropped; blank counts as unset. */
function envValue(value: unknown): string | undefined {
  return String(value ?? "").trim() || undefined;
}

/**
 * The Jabr native/ tree to search and build: exactly the repository (or npm
 * package) layout typescript/dist/index.js (or typescript/src/jabr.ts) ->
 * native/. Never the working directory or another ancestor (a bundle under
 * /tmp would find a planted /tmp/native): whoever controls them could plant a
 * native/ tree whose library would be loaded, or whose build.zig `zig build`
 * would run. Set JABR_NATIVE_DIR or JABR_LIB instead. The library search and
 * the automatic build use this one list, so a library just built is the one
 * found next time. Only Jabr's own Zig trees qualify.
 */
async function defaultNativeTrees(fs: any, pathMod: any): Promise<string[]> {
  const base = moduleBaseUrl();
  const layout = /\/typescript\/(dist|src)\/$/;
  if (!base || base.protocol !== "file:" || !layout.test(base.pathname)) return [];
  try {
    const root = await fileUrlToPath(new URL("../../", base));
    const native = pathMod?.join ? pathMod.join(root, "native") : `${root}/native`;
    return isJabrNativeDir(fs, pathMod, native) ? [native] : [];
  } catch {
    return [];
  }
}

async function autoBuildNative(options: LoadOptions, force = false): Promise<string | null> {
  const g: any = globalThis as any;
  const env = g.process?.env ?? {};
  // A blank JABR_NATIVE_DIR counts as unset, as in the other loaders.
  const nativeDirEnv: string | undefined = String(env.JABR_NATIVE_DIR ?? "").trim() || undefined;
  const zig = options.zig ?? envValue(env.JABR_ZIG);
  const rawTypes = options.types ?? env.JABR_TYPES;
  // A blank selection means all types, as in capi.zig and the other bindings.
  const types = rawTypes && String(rawTypes).trim() ? String(rawTypes) : "all";
  const fs = await importNodeFs();
  if (!fs) return null;
  const pathMod = await importNodePath();
  // JABR_NATIVE_DIR names the only tree that may be built.
  const candidates = nativeDirEnv ? [nativeDirEnv] : await defaultNativeTrees(fs, pathMod);
  const isNativeDir = (dir: string) => isJabrNativeDir(fs, pathMod, dir);
  // Only the first Jabr tree is built: if it fails, the error is reported
  // rather than silently building (and loading) another checkout instead,
  // and never a silent WASM fallback either.
  const dir = candidates.find(isNativeDir);
  if (dir === undefined) return null;
  try {
    return await runZigBuild(zig, dir, types, force);
  } catch (err: any) {
    if (err instanceof NativeUnavailable) return null; // no Zig: nothing can build
    if (err instanceof RequestedZigError) throw err;
    let failure = `building libjabr in ${dir} failed: ${String(err?.message ?? err)}`;
    if (nativeDirEnv) failure = `JABR_NATIVE_DIR=${nativeDirEnv}: ${failure}`;
    // A Zig that is installed but fails is reported, not hidden behind WASM;
    // say how to choose WASM or skip the build on purpose.
    throw new JabrError(
      `${failure} (fix the build, load with target: "frontend" to use the bundled ` +
        `WASM module, or set JABR_AUTO_BUILD=0 to skip building)`,
    );
  }
}

/**
 * After a failed build: a note naming the Zig version when it is older than
 * 0.17 (Jabr's minimum), so an old Zig on PATH is not reported only as an
 * opaque compile error. Empty when the version is fine or unknown.
 */
async function zigTooOld(zig: string): Promise<string> {
  try {
    const spec = "node:child_process";
    const { spawnSync } = await import(/* @vite-ignore */ spec);
    const res = spawnSync(zig, ["version"], { encoding: "utf8", timeout: 10000 });
    const version = String(res.stdout ?? "").trim();
    const m = /^(\d+)\.(\d+)/.exec(version);
    if (m && Number(m[1]) === 0 && Number(m[2]) < 17)
      return ` (Jabr requires Zig 0.17 or newer, but ${zig} is version ${version}; set JABR_ZIG to a newer Zig)`;
  } catch {
    // unknown version: report the build failure alone
  }
  return "";
}

/**
 * An explicitly chosen Zig (`options.zig` or JABR_ZIG) that cannot be found
 * or started. Unlike other build failures it is never downgraded to "using
 * the existing library": the user asked for that Zig.
 */
class RequestedZigError extends JabrError {}

/**
 * Windows PowerShell by its full path: a bare `powershell` is also looked up
 * in the current directory, which may hold a planted one.
 */
function powershellPath(env: Record<string, string | undefined>): string {
  const root = env.SystemRoot ?? env.SYSTEMROOT ?? env.windir;
  if (!root) {
    throw new JabrError(
      "SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be found; set JABR_ZIG to a Zig 0.17+ binary",
    );
  }
  return `${root}\\System32\\WindowsPowerShell\\v1.0\\powershell.exe`;
}

/**
 * The Zig release pinned in native/tools/zig-pins.txt: fetch-zig.sh (or
 * fetch-zig.ps1 on Windows) reuses the per-user cached copy or downloads it,
 * verified against the pinned SHA-256, and prints its path. Undefined when
 * JABR_ZIG_DOWNLOAD=0 turns downloading off (the caller then uses `zig` on
 * PATH); any other failure is an error. The script's messages go straight to
 * stderr.
 */
async function pinnedZig(nativeDir: string): Promise<string | undefined> {
  const fs = await importNodeFs();
  const pm = await importNodePath();
  const win = detectOs() === "win32";
  const script = pm.join(nativeDir, "tools", win ? "fetch-zig.ps1" : "fetch-zig.sh");
  if (!fs?.existsSync(script)) {
    throw new JabrError(
      `${script}, which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary`,
    );
  }
  const spec = "node:child_process";
  const { spawn } = await import(/* @vite-ignore */ spec);
  // Asynchronous: the download can take minutes, and loadJabr must not block
  // the event loop meanwhile.
  const [cmd, args] = win
    ? [
        powershellPath((globalThis as any).process?.env ?? {}),
        ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script],
      ]
    : // /bin/sh, not `sh` looked up on a PATH that may hold "." or an empty entry.
      ["/bin/sh", [script]];
  const res = await new Promise<{ status: number | null; stdout: string }>((resolve, reject) => {
    let child: any;
    try {
      child = spawn(cmd, args, { stdio: ["ignore", "pipe", "inherit"] });
    } catch (err: any) {
      reject(new JabrError(`could not run ${script}: ${String(err?.message ?? err)}`));
      return;
    }
    const chunks: string[] = [];
    // Decoded by the stream, so a character split across chunks stays whole.
    // A spawn that fails early (e.g. EMFILE) may leave no stdout stream; the
    // 'error' event then reports it.
    child.stdout?.setEncoding("utf8");
    child.stdout?.on("data", (c: string) => chunks.push(c));
    child.on("error", (err: any) =>
      reject(new JabrError(`could not run ${script}: ${String(err?.message ?? err)}`)),
    );
    child.on("close", (status: number | null) => resolve({ status, stdout: chunks.join("") }));
  });
  if (res.status === 3) return undefined;
  const lines = String(res.stdout ?? "")
    .trim()
    .split(/\r?\n/);
  const found = lines[lines.length - 1]?.trim();
  if (res.status !== 0 || !found) {
    throw new JabrError(
      "getting the pinned Zig failed (see the fetch-zig messages above); set JABR_ZIG to an " +
        "installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use `zig` on PATH",
    );
  }
  // fetch-zig always prints an absolute path to a file; anything else is not
  // run (Zig runs inside native/, where a relative path names another file).
  let isFile = false;
  try {
    isFile = pm.isAbsolute(found) && fs.statSync(found).isFile();
  } catch {
    isFile = false;
  }
  if (!isFile) {
    throw new JabrError(
      `${script} printed ${JSON.stringify(found)}, which is not an absolute path to a file`,
    );
  }
  return found;
}

/**
 * A bare command name looked up in the absolute PATH entries only, or
 * undefined when none has it. Left to the runtime, an empty or relative entry
 * (and on Windows the current directory itself, as Node's libuv does) could
 * find a planted zig in the current directory. On Windows a name without an
 * extension also finds name.exe / name.com, and entries may be quoted.
 */
async function pathLookup(name: string): Promise<string | undefined> {
  const fs = await importNodeFs();
  const pm = await importNodePath();
  if (!fs || !pm?.win32 || !pm?.posix) return undefined;
  const win = detectOs() === "win32";
  const env = (globalThis as any).process?.env ?? {};
  // On Windows a versioned name such as zig-0.17 still means zig-0.17.exe:
  // only a runnable extension is taken as given.
  const exts = win && !/\.(exe|com|bat|cmd)$/i.test(name) ? [".exe", ".com"] : [""];
  const raw = String(env.PATH ?? (win ? env.Path : undefined) ?? "");
  for (const entry of raw.split(win ? ";" : ":")) {
    const dir = win ? entry.trim().replace(/^"(.*)"$/, "$1") : entry;
    const paths = win ? pm.win32 : pm.posix;
    if (!dir || !paths.isAbsolute(dir)) continue;
    for (const ext of exts) {
      const p = paths.join(dir, name + ext);
      try {
        if (!fs.statSync(p).isFile()) continue;
        if (!win) fs.accessSync(p, fs.constants.X_OK);
        return p;
      } catch {
        // not here
      }
    }
  }
  return undefined;
}

/**
 * Builds libjabr in nativeDir under the cross-process build lock (see
 * withBuildLock), unless another process built a usable library while this
 * one waited; `force` (JABR_REBUILD) always builds.
 */
async function runZigBuild(
  requestedZig: string | undefined,
  nativeDir: string,
  types: string,
  force = false,
): Promise<string> {
  // capi.zig accepts only exact lowercase tags (or the word "all"), so pass
  // the normalized list rather than the user's spelling ("F64", "*", ...).
  const set = typeSet(types);
  if (!set) throw new InvalidArgument(`invalid scalar type list ${JSON.stringify(types)}`);
  const fs = await importNodeFs();
  const pathMod = await importNodePath();
  if (!fs || !pathMod?.resolve) throw new JabrError("building libjabr needs node:fs and node:path");
  // Zig installs into native/zig-out (no --prefix is passed).
  const prefix = pathMod.resolve(nativeDir, "zig-out");
  return withBuildLock(prefix, async () => {
    // The callers found a build needed; check again now that the lock is
    // held, since another process may have just built what is needed.
    if (!force) {
      const lib = installedLib(fs, pathMod, nativeDir);
      if (lib && checkBuiltLib(fs, pathMod, lib, types) === "ok") return lib;
    }
    return zigBuildLib(requestedZig, nativeDir, set);
  });
}

// ---------------------------------------------------------------------------
// Cross-process build lock
//
// Every Jabr binding takes the same lock around its check-and-build, so two
// processes (of any language) never build into one prefix at once, and none
// loads a library or types record from another's build: an exclusive POSIX
// record lock (fcntl/lockf, not flock, which does not see fcntl locks on
// Linux) on byte 0 of `<prefix>/.jabr-build.lock`, or on Windows LockFileEx
// on that byte. The file is created if missing and never truncated or
// deleted. Node has no file-lock API, so the lock goes through Koffi, which
// the native backend needs anyway.
// ---------------------------------------------------------------------------

/**
 * Tail of this process's lock queue: record locks belong to the process, so
 * two builds in one process would both "hold" one; they wait in turn here.
 * Kept on globalThis, so the ESM and CommonJS builds of this module (both
 * loaded in one process) share it.
 */
const BUILD_QUEUE = Symbol.for("jabr.buildQueue");

/** Runs fn holding the build lock of prefix (the Zig install prefix). */
async function withBuildLock<T>(prefix: string, fn: () => Promise<T>): Promise<T> {
  const g: any = globalThis as any;
  const previous: Promise<void> = g[BUILD_QUEUE] ?? Promise.resolve();
  let done!: () => void;
  g[BUILD_QUEUE] = new Promise<void>((resolve) => (done = resolve));
  try {
    await previous;
    const unlock = await lockBuildPrefix(prefix);
    try {
      return await fn();
    } finally {
      unlock();
    }
  } finally {
    done();
  }
}

let lockApi: { posix?: any; win?: any } | null = null;

/** The libc (POSIX) or kernel32 (Windows) functions the lock needs. */
function buildLockApi(koffi: any, os: string): { posix?: any; win?: any } {
  if (lockApi) return lockApi;
  if (os === "win32") {
    const k32 = koffi.load("kernel32.dll");
    lockApi = {
      win: {
        CreateFileW: k32.func(
          "intptr_t __stdcall CreateFileW(const char16_t *name, uint32_t access, uint32_t share, " +
            "void *security, uint32_t disposition, uint32_t flags, intptr_t templ)",
        ),
        // The OVERLAPPED argument is passed as a zeroed buffer (offset 0).
        LockFileEx: k32.func(
          "int __stdcall LockFileEx(intptr_t file, uint32_t flags, uint32_t reserved, " +
            "uint32_t lenLow, uint32_t lenHigh, void *overlapped)",
        ),
        CloseHandle: k32.func("int __stdcall CloseHandle(intptr_t h)"),
        GetLastError: k32.func("uint32_t __stdcall GetLastError()"),
      },
    };
    return lockApi;
  }
  // The C library: glibc, then musl (whose loader resolves "libc.so" to
  // itself), macOS, FreeBSD.
  const names =
    os === "darwin"
      ? ["/usr/lib/libSystem.B.dylib", "libSystem.B.dylib"]
      : ["libc.so.6", "libc.so", "libc.so.7"];
  let libc: any = null;
  const errors: string[] = [];
  for (const name of names) {
    try {
      libc = koffi.load(name);
      break;
    } catch (err: any) {
      errors.push(`${name}: ${String(err?.message ?? err)}`);
    }
  }
  if (!libc) throw new Error(`could not load the C library (${errors.join("; ")})`);
  // off_t is `long` in Linux's default ABI and 64-bit on the BSDs and macOS.
  const offT = os === "linux" || os === "android" ? "long" : "int64_t";
  lockApi = {
    posix: {
      lockf: libc.func(`int lockf(int fd, int cmd, ${offT} len)`),
      flock: libc.func("int flock(int fd, int op)"),
    },
  };
  return lockApi;
}

/** Calls f asynchronously on a Koffi worker thread; resolves to its result. */
function callAsync(f: any, ...args: any[]): Promise<any> {
  return new Promise((resolve, reject) =>
    f.async(...args, (err: any, res: any) => (err ? reject(err) : resolve(res))),
  );
}

/**
 * Takes the build lock of prefix, waiting (without a timeout) while another
 * process holds it; returns the function that releases it. Failing to create,
 * open or lock the file is an error: building unlocked could mix builds.
 */
async function lockBuildPrefix(prefix: string): Promise<() => void> {
  const g: any = globalThis as any;
  const fs = await importNodeFs();
  const pathMod = await importNodePath();
  const file = pathMod.join(prefix, ".jabr-build.lock");
  const fail = (why: string): never => {
    throw new JabrError(
      `cannot take the build lock ${file}, which keeps concurrent libjabr builds apart: ${why}`,
    );
  };
  let koffi: any;
  try {
    koffi = (await (await import("./abi.js")).getKoffi()).koffi;
  } catch (err: any) {
    fail(`it needs Koffi (npm/pnpm/yarn/bun add koffi): ${String(err?.message ?? err)}`);
  }
  const os = detectOs();
  let api: { posix?: any; win?: any };
  try {
    api = buildLockApi(koffi, os);
    fs.mkdirSync(prefix, { recursive: true });
  } catch (err: any) {
    return fail(String(err?.message ?? err));
  }
  const waiting = () => {
    const line = `jabr: waiting for another build in ${prefix}\n`;
    if (g.process?.stderr?.write) g.process.stderr.write(line);
    else g.console?.error?.(line.trimEnd());
  };
  // Koffi's asynchronous calls block a worker thread, not the event loop.
  // Under Bun, whose Node-API support may not cover them, the non-blocking
  // lock is retried on a timer instead.
  const poll = !!g.Bun;
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

  if (api.win) {
    const w = api.win;
    const GENERIC_READ_WRITE = 0xc0000000;
    const SHARE_READ_WRITE = 0x1 | 0x2;
    const OPEN_ALWAYS = 4;
    const LOCKFILE_FAIL_IMMEDIATELY = 0x1;
    const LOCKFILE_EXCLUSIVE_LOCK = 0x2;
    const ERROR_LOCK_VIOLATION = 33;
    const h = w.CreateFileW(file, GENERIC_READ_WRITE, SHARE_READ_WRITE, null, OPEN_ALWAYS, 0x80, 0);
    if (Number(h) === -1) fail(`CreateFileW failed (error ${w.GetLastError()})`);
    // Zeroed OVERLAPPED (offset 0); 32 bytes covers 32- and 64-bit layouts.
    const overlapped = new Uint8Array(32);
    const lock = (flags: number) => w.LockFileEx(h, flags, 0, 1, 0, overlapped);
    try {
      // A failed try is taken as "busy" without reading GetLastError (which
      // Koffi may not preserve); a real failure then fails the blocking call.
      if (!lock(LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY)) {
        waiting();
        if (poll) {
          for (;;) {
            await sleep(200);
            if (lock(LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY)) break;
            const again = w.GetLastError();
            if (again !== ERROR_LOCK_VIOLATION) fail(`LockFileEx failed (error ${again})`);
          }
        } else if (
          !(await callAsync(w.LockFileEx, h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, overlapped))
        ) {
          fail("LockFileEx failed");
        }
      }
    } catch (err) {
      w.CloseHandle(h);
      throw err;
    }
    // Closing the handle releases the lock.
    return () => void w.CloseHandle(h);
  }

  const { lockf, flock } = api.posix;
  // lockf locks from the file position, which is 0 in a freshly opened file.
  const F_LOCK = 1;
  const F_TLOCK = 2;
  const LOCK_EX = 2;
  const LOCK_NB = 4;
  const errno = koffi.os?.errno ?? {};
  const busy = (e: number) => e === errno.EACCES || e === errno.EAGAIN;
  let announced = false;
  // Takes a lock with tryLock (non-blocking, 0 on success), else announces
  // the wait once and blocks in blockLock (asynchronously) or polls.
  const acquire = async (name: string, tryLock: () => number, blockLock: () => Promise<number>) => {
    if (tryLock() === 0) return;
    const e = koffi.errno();
    if (!busy(e)) fail(`${name} failed (errno ${e})`);
    if (!announced) waiting();
    announced = true;
    if (poll) {
      for (;;) {
        await sleep(200);
        if (tryLock() === 0) return;
        const again = koffi.errno();
        if (!busy(again)) fail(`${name} failed (errno ${again})`);
      }
    } else if ((await blockLock()) !== 0) {
      fail(`${name} failed (errno ${koffi.errno()})`);
    }
  };
  const open = (path: string): number => {
    try {
      // Read-write and created if missing, never truncated; Node opens it
      // close-on-exec, so Zig does not inherit it. Never readable by other
      // users: a read-only descriptor is enough to hold a flock or an fcntl
      // read lock, and so to stall every build here forever.
      return fs.openSync(path, fs.constants.O_RDWR | fs.constants.O_CREAT, 0o660);
    } catch (err: any) {
      return fail(String(err?.message ?? err));
    }
  };
  // The record lock below belongs to the whole process, so worker threads
  // (each with its own globalThis and queue) would all "hold" it, and the
  // first to close its descriptor would release it for the others. A flock
  // on a separate file, held per open file, excludes them first. (A separate
  // file: on macOS and the BSDs, flock and record locks on one file conflict
  // even within a process.)
  const threadFd = open(pathMod.join(prefix, ".jabr-build-threads.lock"));
  let fd = -1;
  try {
    await acquire(
      "flock",
      () => flock(threadFd, LOCK_EX | LOCK_NB),
      () => callAsync(flock, threadFd, LOCK_EX),
    );
    fd = open(file);
    await acquire(
      "lockf",
      () => lockf(fd, F_TLOCK, 1),
      () => callAsync(lockf, fd, F_LOCK, 1),
    );
  } catch (err) {
    if (fd >= 0) fs.closeSync(fd);
    fs.closeSync(threadFd);
    throw err;
  }
  // Closing the descriptors releases the locks (the record lock first).
  return () => {
    fs.closeSync(fd);
    fs.closeSync(threadFd);
  };
}

/** The libjabr installed in nativeDir/zig-out (absolute), or null. */
function installedLib(fs: any, pathMod: any, nativeDir: string): string | null {
  const os = detectOs();
  const names =
    os === "win32"
      ? ["jabr.dll", "libjabr.dll"]
      : os === "darwin"
        ? ["libjabr.dylib", "libjabr.so"]
        : ["libjabr.so"];
  // Zig installs Windows DLLs in zig-out/bin (import libraries stay in lib).
  const sub = os === "win32" ? "bin" : "lib";
  for (const name of names) {
    // Absolute (nativeDir may be a relative JABR_NATIVE_DIR): Windows'
    // LoadLibrary looks a relative path up along the DLL search path.
    const p = pathMod.resolve(nativeDir, "zig-out", sub, name);
    if (fs.existsSync(p)) return p;
  }
  return null;
}

/** Runs `zig build lib`; called with the build lock held. */
async function zigBuildLib(
  requestedZig: string | undefined,
  nativeDir: string,
  set: Set<string>,
): Promise<string> {
  const g: any = globalThis as any;
  // undefined means the default `zig`; any chosen value (even "zig") is
  // explicit, so its absence is an error rather than "Zig not installed".
  const explicitZig = requestedZig !== undefined;
  // By default the pinned Zig release, so every build uses the Zig version
  // Jabr is tested with; JABR_ZIG_DOWNLOAD=0 uses `zig` on PATH.
  let zig = requestedZig ?? (await pinnedZig(nativeDir)) ?? "zig";
  const pathZig = !explicitZig && zig === "zig";
  // Zig runs with nativeDir as its working directory, so a relative path
  // (one with a separator; a bare name is looked up on PATH) is resolved
  // against ours first.
  if (/[\\/]/.test(zig)) {
    const pm = await importNodePath();
    if (pm?.resolve) zig = pm.resolve(zig);
  }
  // Keep every type the existing library exports (Zig's record of the last
  // build), so a rebuild never drops types another binding sharing native/
  // relies on.
  try {
    const fsMod = await importNodeFs();
    const pm = await importNodePath();
    // Only a record that still describes an installed library counts.
    const sub = detectOs() === "win32" ? "bin" : "lib";
    const installed =
      fsMod &&
      pm?.join &&
      nativeLibNames().some((n) => fsMod.existsSync(pm.join(nativeDir, "zig-out", sub, n)));
    if (installed) {
      const record = String(
        fsMod.readFileSync(pm.join(nativeDir, "zig-out", "lib", "libjabr.types")),
      ).trim();
      const have = record ? typeSet(record) : new Set(ALL_TYPE_TAGS);
      have?.forEach((t) => set.add(t));
    }
  } catch {
    // No record (no earlier build): build just the requested types.
  }
  const args = ["build", "lib", `-Dtypes=${ALL_TYPE_TAGS.filter((t) => set.has(t)).join(",")}`];
  const buildStart = new Date();
  let status = 1;
  let detail = "";
  // The default `zig` not being installed means no native build is possible
  // (auto mode then uses WASM); an explicitly chosen Zig that cannot run is
  // an error.
  const notInstalled = (err: any): never => {
    // Only a default `zig` that does not exist at all (ENOENT / Deno's
    // NotFound) means "not installed"; a zig that exists but cannot run
    // (EACCES, ...) is a broken setup and is reported.
    const absent = err?.code === "ENOENT" || err?.name === "NotFound";
    if (pathZig && absent)
      throw new NativeUnavailable(`Zig is not installed (${String(err?.message ?? err)})`);
    const message = `could not run Zig '${zig}': ${String(err?.message ?? err)}`;
    throw explicitZig ? new RequestedZigError(message) : new JabrError(message);
  };
  // A bare name (the default `zig` or e.g. JABR_ZIG=zig) is looked up here,
  // in the absolute PATH entries only.
  if (!/[\\/]/.test(zig)) {
    const onPath = await pathLookup(zig);
    if (!onPath) {
      notInstalled(Object.assign(new Error(`${zig} was not found on PATH`), { code: "ENOENT" }));
    }
    zig = onPath as string;
  }
  if (g.Bun?.spawn) {
    let proc: any;
    try {
      proc = g.Bun.spawn([zig, ...args], {
        cwd: nativeDir,
        stdout: "ignore",
        stderr: "pipe",
      });
    } catch (err) {
      notInstalled(err);
    }
    // Read stderr while waiting, so a long log cannot fill the pipe.
    const [errText, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited]);
    status = code;
    detail = String(errText ?? "")
      .trim()
      .slice(-2000);
  } else if (g.Deno?.Command) {
    const cmd = new g.Deno.Command(zig, { args, cwd: nativeDir, stdout: "null", stderr: "piped" });
    let out: any;
    try {
      out = await cmd.output();
    } catch (err) {
      notInstalled(err);
    }
    status = out.code;
    detail = new TextDecoder()
      .decode(out.stderr ?? new Uint8Array())
      .trim()
      .slice(-2000);
  } else {
    const spec = "node:child_process";
    const { spawn } = await import(/* @vite-ignore */ spec);
    // Asynchronous, so a build of several minutes does not block the event
    // loop; only the tail of Zig's stderr is kept for the error.
    const res = await new Promise<{ error?: any; status: number | null; stderr: string }>(
      (resolve) => {
        let child: any;
        try {
          child = spawn(zig, args, { cwd: nativeDir, stdio: ["ignore", "ignore", "pipe"] });
        } catch (error: any) {
          resolve({ error, status: null, stderr: "" });
          return;
        }
        let tail = "";
        child.stderr?.setEncoding("utf8");
        child.stderr?.on("data", (c: string) => {
          tail = (tail + c).slice(-8000);
        });
        // Settled by the first of the two: Node emits 'close' after a spawn
        // 'error', but not every runtime's node:child_process may.
        child.on("error", (error: any) => resolve({ error, status: null, stderr: tail }));
        child.on("close", (status: number | null) => resolve({ status, stderr: tail }));
      },
    );
    if (res.error) notInstalled(res.error);
    status = res.status ?? 1;
    detail = res.stderr.trim().slice(-2000);
  }
  // Callers report why a build failed, so a failure is an error, not null.
  if (status !== 0) {
    throw new JabrError(
      `\`${zig} ${args.join(" ")}\` failed in ${nativeDir} (exit code ${status})` +
        (await zigTooOld(zig)) +
        (detail ? `: ${detail}` : ""),
    );
  }
  const fs = await importNodeFs();
  const pathMod = await importNodePath();
  const lib = installedLib(fs, pathMod, nativeDir);
  if (lib) {
    // Zig keeps a cached library's old mtime when sources were touched but
    // not changed; date the library to the build start (not now), so a source
    // saved during the build still looks newer and triggers the next rebuild.
    try {
      fs.utimesSync(lib, buildStart, buildStart);
    } catch {
      // Best effort: at worst the next load rebuilds (a Zig cache hit).
    }
    return lib;
  }
  throw new JabrError(`\`${zig} build lib\` succeeded but produced no libjabr in ${nativeDir}`);
}
