/** Sparse CSC matrices and direct sparse factorizations backed by libjabr. */

import {
  type Complex,
  type Dtype,
  type RealTypedArray,
  type ScalarValue,
  type SparseCscRef,
  components,
  isComplex,
  isComplexValue,
  isZeroScalar,
  makeScalarArray,
  readScalarAt,
  addScalar,
  typedArrayFor,
  writeScalarAt,
} from "./types.js";
import {
  DimensionMismatch,
  InvalidArgument,
  JabrError,
  boolOpt,
  checkOptions,
  errorFromStatus,
} from "./errors.js";
import {
  type JabrVector,
  type MatrixLike,
  allocateMatrix,
  allocateVector,
  isJabrVector,
  isMatrixLike,
  matrixFromNested,
} from "./matrix.js";
import type { ABI } from "./abi.js";

export interface SparseMatrixOptions {
  dtype?: Dtype;
  /** Treat input colptr/rowval as 1-based (Julia-style) and normalize to 0-based. */
  oneBased?: boolean;
  /** Explicit 0 or 1 index base (a contradictory `oneBased` throws). */
  indexBase?: 0 | 1;
}

export interface SparseCSCInput {
  rows: number;
  cols: number;
  colptr: ArrayLike<number>;
  rowval: ArrayLike<number>;
  values?: RealTypedArray | ArrayLike<number | Complex>;
  data?: RealTypedArray | ArrayLike<number | Complex>;
  nzval?: RealTypedArray | ArrayLike<number | Complex>;
  dtype?: Dtype;
  oneBased?: boolean;
  indexBase?: 0 | 1;
}

export interface SparseFactorOptions {
  /** Cholesky only: throw PosDefError on a non-positive pivot (default true). */
  check?: boolean;
}

export type SparseFactorInput = SparseMatrixCSC | SparseCSCInput | MatrixLike | ArrayLike<any>;

function checkDtype(dtype: Dtype): void {
  if (dtype !== "f32" && dtype !== "f64" && dtype !== "c32" && dtype !== "c64") {
    throw new InvalidArgument(
      `unsupported sparse dtype ${String(dtype)} (supported: f32, f64, c32, c64)`,
    );
  }
}

function inferSparseDtype(values: any): Dtype {
  if (values instanceof Float32Array) return "f32";
  if (values instanceof Float64Array) return "f64";
  if (Array.isArray(values) && values.some((v) => isComplexValue(v))) return "c64";
  return "f64";
}

function zeroScalarOf(dtype: Dtype): ScalarValue {
  return isComplex(dtype) ? { re: 0, im: 0 } : 0;
}

function isCscObject(value: any): boolean {
  return (
    value !== null &&
    typeof value === "object" &&
    "colptr" in value &&
    "rowval" in value &&
    "rows" in value &&
    "cols" in value
  );
}

const SPARSE_MATRIX_KEYS = ["dtype", "oneBased", "indexBase"];
const CSC_DESCRIPTOR_KEYS = [
  "rows",
  "cols",
  "colptr",
  "rowval",
  "values",
  "data",
  "nzval",
  ...SPARSE_MATRIX_KEYS,
];

/** The index base (0 or 1) selected by `indexBase` (preferred) or `oneBased`. */
function indexBaseOf(options: SparseMatrixOptions, what: string): 0 | 1 {
  if (options.indexBase !== undefined) {
    if (options.indexBase !== 0 && options.indexBase !== 1) {
      throw new InvalidArgument(`${what}: invalid indexBase ${String(options.indexBase)}`);
    }
    if (options.oneBased !== undefined && options.oneBased !== (options.indexBase === 1))
      throw new InvalidArgument(
        `${what}: contradictory indexBase=${options.indexBase} and oneBased=${String(options.oneBased)}`,
      );
    return options.indexBase;
  }
  if (options.oneBased !== undefined) {
    if (typeof options.oneBased !== "boolean") {
      throw new InvalidArgument(`${what}: oneBased must be true or false`);
    }
    return options.oneBased ? 1 : 0;
  }
  return 0;
}

/**
 * Compressed sparse column matrix with validated 0-based indices, matching the
 * C ABI `jabr_sparse_csc` layout. Input must be canonical (row indices strictly
 * ascending within every column); unsorted or duplicate rows throw, naming
 * `canonicalizeCSC`. 0-based `Uint32Array` indices with values in the dtype's
 * typed array are kept without copying (do not modify them while the matrix is
 * used); plain arrays, other index types and 1-based input are converted once. `values` (`data` is an alias) stores `nnz` scalar
 * entries; complex values are interleaved `{re, im}` pairs, like dense matrices.
 */
export class SparseMatrixCSC implements SparseCscRef {
  readonly rows: number;
  readonly cols: number;
  readonly dtype: Dtype;
  readonly colptr: Uint32Array;
  readonly rowval: Uint32Array;
  readonly values: RealTypedArray;
  readonly data: RealTypedArray;
  readonly nnz: number;
  _jabr?: any;

  constructor(init: SparseCSCInput);
  constructor(
    rows: number,
    cols: number,
    colptr: ArrayLike<number>,
    rowval: ArrayLike<number>,
    values: RealTypedArray | ArrayLike<number | Complex>,
    options?: SparseMatrixOptions,
  );
  constructor(
    colptr: ArrayLike<number>,
    rowval: ArrayLike<number>,
    values: RealTypedArray | ArrayLike<number | Complex>,
    rows: number,
    cols: number,
    options?: SparseMatrixOptions,
  );
  constructor(...args: any[]) {
    let rows: any;
    let cols: any;
    let colptr: any;
    let rowval: any;
    let values: any;
    let options: SparseMatrixOptions = {};
    let descriptor: any = null;
    if (args.length === 1 && isCscObject(args[0])) {
      const o = args[0] as SparseCSCInput;
      rows = o.rows;
      cols = o.cols;
      colptr = o.colptr;
      rowval = o.rowval;
      values = o.values ?? o.data ?? o.nzval;
      options = o;
      descriptor = o;
    } else if (typeof args[0] === "number") {
      rows = args[0];
      cols = args[1];
      colptr = args[2];
      rowval = args[3];
      values = args[4];
      options = args[5] ?? {};
    } else if (
      args[0] !== null &&
      typeof args[0] === "object" &&
      typeof args[3] === "number" &&
      typeof args[4] === "number"
    ) {
      // Julia-style order: (colptr, rowval, values, rows, cols[, options]).
      colptr = args[0];
      rowval = args[1];
      values = args[2];
      rows = args[3];
      cols = args[4];
      options = args[5] ?? {};
    } else if (isCscObject(args[0])) {
      const o = args[0] as SparseCSCInput;
      rows = o.rows;
      cols = o.cols;
      colptr = o.colptr;
      rowval = o.rowval;
      values = o.values ?? o.data ?? o.nzval;
      options = args[1] ?? o;
      descriptor = o;
    } else {
      throw new InvalidArgument("unsupported SparseMatrixCSC constructor arguments");
    }
    if (!options || typeof options !== "object") {
      throw new InvalidArgument("SparseMatrixCSC options must be an object");
    }
    if (descriptor !== null) {
      checkOptions(descriptor, CSC_DESCRIPTOR_KEYS, "SparseMatrixCSC");
      const given = ["values", "data", "nzval"].filter((k) => descriptor[k] !== undefined);
      if (given.length > 1)
        throw new InvalidArgument(
          `SparseMatrixCSC: give the nonzeros once, not as ${given.join(" and ")}`,
        );
    }
    if (options !== descriptor) checkOptions(options, SPARSE_MATRIX_KEYS, "SparseMatrixCSC");
    if (!Number.isInteger(rows) || rows < 0 || !Number.isInteger(cols) || cols < 0) {
      throw new InvalidArgument("SparseMatrixCSC: rows and cols must be non-negative integers");
    }
    if (rows > 0xffffffff || cols > 0xffffffff) {
      throw new InvalidArgument("SparseMatrixCSC: dimensions exceed 32-bit index range");
    }
    const base = indexBaseOf(options, "SparseMatrixCSC");
    if (colptr === null || colptr === undefined || typeof colptr.length !== "number") {
      throw new InvalidArgument("SparseMatrixCSC: colptr must be an array-like of indices");
    }
    if (rowval === null || rowval === undefined || typeof rowval.length !== "number") {
      throw new InvalidArgument("SparseMatrixCSC: rowval must be an array-like of indices");
    }
    if (colptr.length !== cols + 1) {
      throw new DimensionMismatch(
        `SparseMatrixCSC: colptr length ${colptr.length} != cols + 1 (${cols + 1})`,
      );
    }
    if (values === null || values === undefined) {
      throw new InvalidArgument("SparseMatrixCSC: values are required");
    }
    const nnz = rowval.length;
    if (!Number.isInteger(nnz) || nnz < 0 || nnz > 0xffffffff) {
      throw new InvalidArgument("SparseMatrixCSC: invalid rowval length");
    }
    const dtype = options.dtype ?? inferSparseDtype(values);
    checkDtype(dtype);
    const comps = components(dtype);
    const typedValues = values instanceof Float32Array || values instanceof Float64Array;
    let sourceValueAt: (p: number) => ScalarValue;
    if (typedValues) {
      if (values.length !== nnz * comps) {
        throw new DimensionMismatch(
          `SparseMatrixCSC: values length ${values.length} != nnz * components (${nnz * comps})`,
        );
      }
      const source = values as RealTypedArray;
      sourceValueAt = (p: number) => readScalarAt(source, p * comps, dtype);
    } else {
      if (typeof values.length !== "number") {
        throw new InvalidArgument("SparseMatrixCSC: values must be array-like");
      }
      if (values.length !== nnz) {
        throw new DimensionMismatch(
          `SparseMatrixCSC: values length ${values.length} != nnz (${nnz})`,
        );
      }
      sourceValueAt = (p: number) => {
        const v = values[p];
        if (v === undefined || v === null) {
          throw new InvalidArgument(`SparseMatrixCSC: missing value at index ${p}`);
        }
        return v as ScalarValue;
      };
    }

    const cp = new Uint32Array(cols + 1);
    let prev = -1;
    for (let i = 0; i <= cols; i++) {
      const raw = Number(colptr[i]);
      if (!Number.isInteger(raw)) {
        throw new InvalidArgument(`SparseMatrixCSC: colptr[${i}] is not an integer`);
      }
      const v = raw - base;
      if (v < 0 || v > nnz) {
        throw new InvalidArgument(
          `SparseMatrixCSC: colptr[${i}] = ${raw} is out of range for nnz ${nnz}`,
        );
      }
      if (i === 0 && v !== 0) {
        throw new InvalidArgument(`SparseMatrixCSC: colptr[0] must be ${base} (got ${raw})`);
      }
      if (i > 0 && v < prev) {
        throw new InvalidArgument("SparseMatrixCSC: colptr must be nondecreasing");
      }
      if (v > 0xffffffff) {
        throw new InvalidArgument("SparseMatrixCSC: colptr exceeds 32-bit index range");
      }
      cp[i] = v;
      prev = v;
    }
    if (cp[cols] !== nnz) {
      throw new InvalidArgument(
        `SparseMatrixCSC: colptr[cols] (${cp[cols] + base}) must equal nnz (${nnz})`,
      );
    }

    const rawRows = new Uint32Array(nnz);
    for (let p = 0; p < nnz; p++) {
      const raw = Number(rowval[p]);
      if (!Number.isInteger(raw)) {
        throw new InvalidArgument(`SparseMatrixCSC: rowval[${p}] is not an integer`);
      }
      const r = raw - base;
      if (r < 0 || r >= rows) {
        throw new InvalidArgument(
          `SparseMatrixCSC: rowval[${p}] = ${raw} is out of range for ${rows} rows`,
        );
      }
      rawRows[p] = r;
    }

    for (let j = 0; j < cols; j++) {
      for (let p = cp[j] + 1; p < cp[j + 1]; p++) {
        if (rawRows[p] <= rawRows[p - 1]) {
          throw new InvalidArgument(
            `SparseMatrixCSC: row indices in column ${j + base} are not strictly ascending ` +
              "(unsorted or duplicate); convert the input with jabr.canonicalizeCSC(...) " +
              "(sorts rows and sums duplicates into new arrays)",
          );
        }
      }
    }
    // Typed arrays of the exact storage types are kept as is (zero copy);
    // plain arrays, other index types and 1-based input are converted once.
    const Ctor = typedArrayFor(dtype);
    const exact =
      base === 0 &&
      colptr instanceof Uint32Array &&
      rowval instanceof Uint32Array &&
      values instanceof Ctor;
    let valuesOut: RealTypedArray;
    if (exact) {
      valuesOut = values as RealTypedArray;
    } else {
      valuesOut = new Ctor(nnz * comps);
      for (let p = 0; p < nnz; p++) writeScalarAt(valuesOut, p * comps, dtype, sourceValueAt(p));
    }
    const cpOut = exact ? (colptr as Uint32Array) : cp;
    const rowvalOut = exact ? (rowval as Uint32Array) : rawRows;

    this.rows = rows;
    this.cols = cols;
    this.dtype = dtype;
    this.colptr = cpOut;
    this.rowval = rowvalOut;
    this.values = valuesOut;
    this.data = valuesOut;
    this.nnz = nnz;
  }

  get shape(): [number, number] {
    return [this.rows, this.cols];
  }

  get length(): number {
    return this.rows * this.cols;
  }

  get nzval(): RealTypedArray {
    return this.values;
  }

  /**
   * Build a canonical matrix from possibly non-canonical 0-based CSC arrays:
   * each column's row indices are sorted (values permuted along) and
   * duplicate row indices are summed. The inputs are not modified; the result
   * owns new arrays.
   */
  static canonicalize(
    rows: number,
    cols: number,
    colptr: ArrayLike<number>,
    rowval: ArrayLike<number>,
    values: RealTypedArray | ArrayLike<number | Complex>,
    options: SparseMatrixOptions = {},
  ): SparseMatrixCSC {
    checkOptions(options, SPARSE_MATRIX_KEYS, "canonicalizeCSC");
    options = options ?? {};
    const dtype = options.dtype ?? inferSparseDtype(values);
    checkDtype(dtype);
    // The input may be 1-based (`oneBased: true` / `indexBase: 1`); the
    // result is always 0-based.
    const base = indexBaseOf(options, "canonicalizeCSC");
    const comps = components(dtype);
    const typed = values instanceof Float32Array || values instanceof Float64Array;
    const nnz = rowval.length;
    if (!Number.isInteger(cols) || cols < 0 || colptr.length !== cols + 1) {
      throw new DimensionMismatch("canonicalizeCSC: colptr must have cols + 1 entries");
    }
    if ((typed ? values.length / comps : values.length) !== nnz) {
      throw new DimensionMismatch("canonicalizeCSC: values length must match rowval");
    }
    if (Number(colptr[0]) - base !== 0 || Number(colptr[cols]) - base !== nnz) {
      throw new InvalidArgument(
        `canonicalizeCSC: colptr must start at ${base} and end at nnz + ${base}`,
      );
    }
    const at = (p: number): ScalarValue =>
      typed ? readScalarAt(values as RealTypedArray, p * comps, dtype) : (values[p] as ScalarValue);
    const row = (p: number): number => Number(rowval[p]) - base;
    const cp: number[] = [0];
    const rv: number[] = [];
    const vx: ScalarValue[] = [];
    for (let j = 0; j < cols; j++) {
      const start = Number(colptr[j]) - base;
      const end = Number(colptr[j + 1]) - base;
      if (!Number.isInteger(start) || !Number.isInteger(end) || end < start || end > nnz) {
        throw new InvalidArgument("canonicalizeCSC: colptr must be non-decreasing and <= nnz");
      }
      const order: number[] = [];
      for (let p = start; p < end; p++) order.push(p);
      order.sort((a, b) => row(a) - row(b) || a - b);
      for (let k = 0; k < order.length; k++) {
        const r = row(order[k]);
        if (k > 0 && r === rv[rv.length - 1]) {
          vx[vx.length - 1] = addScalar(dtype, vx[vx.length - 1], at(order[k]));
        } else {
          rv.push(r);
          vx.push(at(order[k]));
        }
      }
      cp.push(rv.length);
    }
    return new SparseMatrixCSC(rows, cols, cp, rv, vx as ArrayLike<number | Complex>, { dtype });
  }

  /** Build a canonical CSC matrix from a dense matrix (or nested array). */
  static fromDense(
    source: MatrixLike | ArrayLike<any>,
    options: SparseMatrixOptions = {},
  ): SparseMatrixCSC {
    checkOptions(options, ["dtype"], "SparseMatrixCSC.fromDense");
    options = options ?? {};
    let m: MatrixLike;
    if (isMatrixLike(source)) {
      m = source;
    } else if (Array.isArray(source) || ArrayBuffer.isView(source)) {
      m = matrixFromNested(source as any, "col", { dtype: options.dtype });
    } else {
      throw new InvalidArgument("SparseMatrixCSC.fromDense: expected a matrix or nested array");
    }
    const dtype = options.dtype ?? m.dtype;
    checkDtype(dtype);
    const rows = m.rows;
    const cols = m.cols;
    const colptr = new Uint32Array(cols + 1);
    const rowList: number[] = [];
    const valList: any[] = [];
    for (let j = 0; j < cols; j++) {
      colptr[j] = rowList.length;
      for (let i = 0; i < rows; i++) {
        const v = m.get(i, j);
        if (!isZeroScalar(m.dtype, v)) {
          rowList.push(i);
          valList.push(v);
        }
      }
    }
    colptr[cols] = rowList.length;
    return new SparseMatrixCSC(rows, cols, colptr, rowList, valList, { dtype });
  }

  /** Sparse element lookup; missing entries are zero. */
  get(i: number, j: number): number | Complex {
    if (
      !Number.isInteger(i) ||
      !Number.isInteger(j) ||
      i < 0 ||
      j < 0 ||
      i >= this.rows ||
      j >= this.cols
    ) {
      throw new RangeError(
        `sparse matrix index (${i}, ${j}) out of bounds for ${this.rows}\u00d7${this.cols}`,
      );
    }
    let lo = this.colptr[j];
    let hi = this.colptr[j + 1] - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const r = this.rowval[mid];
      if (r === i) return readScalarAt(this.values, mid * components(this.dtype), this.dtype);
      if (r < i) lo = mid + 1;
      else hi = mid - 1;
    }
    return zeroScalarOf(this.dtype) as any;
  }

  /** Nested row-major array copy of the matrix. */
  toArray(): any[] {
    const out: any[] = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row: any[] = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }

  /** Dense matrix copy (attached to `owner` or this matrix's owner, if any). */
  toDense(owner?: any): any {
    const out = allocateMatrix("col", this.rows, this.cols, this.dtype, owner ?? this._jabr);
    const comps = components(this.dtype);
    for (let j = 0; j < this.cols; j++) {
      for (let p = this.colptr[j]; p < this.colptr[j + 1]; p++) {
        out.set(this.rowval[p], j, readScalarAt(this.values, p * comps, this.dtype));
      }
    }
    return out;
  }

  copy(): SparseMatrixCSC {
    const out = new SparseMatrixCSC(this.rows, this.cols, this.colptr, this.rowval, this.values, {
      dtype: this.dtype,
    });
    out._jabr = this._jabr;
    return out;
  }

  toString(): string {
    return `SparseMatrixCSC(${this.rows}\u00d7${this.cols}, ${this.dtype}, nnz=${this.nnz})`;
  }
}

export { SparseMatrixCSC as SparseCSC };

interface SparseOwner {
  readonly _abi: ABI;
  _looksLikeVector(x: unknown): boolean;
  _toVector(x: any, dtype?: Dtype): JabrVector;
  _toMatrix(x: any, dtype?: Dtype): any;
  _requireType(tag: Dtype): void;
  _registerSparseFactor?(factor: SparseFactorization): void;
  _unregisterSparseFactor?(factor: SparseFactorization): void;
}

function isSparseOwner(value: any): value is SparseOwner {
  return (
    value !== null &&
    typeof value === "object" &&
    value._abi !== undefined &&
    typeof value._looksLikeVector === "function" &&
    typeof value._toVector === "function" &&
    typeof value._toMatrix === "function" &&
    typeof value._requireType === "function"
  );
}

function resolveFactorArgs(
  first: any,
  second: any,
  third: any,
  allowed: readonly string[],
  what: string,
): { owner: SparseOwner; input: any; options: SparseFactorOptions } {
  let owner: any;
  let input: any;
  let options: any;
  if (isSparseOwner(first)) {
    owner = first;
    input = second;
    options = third ?? {};
  } else {
    input = first;
    if (isSparseOwner(second)) {
      owner = second;
      options = third ?? {};
    } else {
      options = second ?? {};
      owner = input && typeof input === "object" ? input._jabr : undefined;
    }
  }
  if (!isSparseOwner(owner)) {
    throw new InvalidArgument(
      "sparse factorization requires a Jabr instance (use jabr.sparseCholesky(A), jabr.sparseLU(A), ...)",
    );
  }
  if (options === null || typeof options !== "object") {
    throw new InvalidArgument("sparse factorization options must be an object");
  }
  // Only sparse Cholesky takes an option (`check`); anything else is an error.
  checkOptions(options, allowed, what);
  return { owner, input, options };
}

function asSparseMatrix(input: any): SparseMatrixCSC {
  if (input instanceof SparseMatrixCSC) return input;
  if (input && typeof input === "object" && "colptr" in input && "rowval" in input) {
    return new SparseMatrixCSC(input as SparseCSCInput);
  }
  if (isMatrixLike(input) || Array.isArray(input) || ArrayBuffer.isView(input)) {
    return SparseMatrixCSC.fromDense(input as any);
  }
  throw new InvalidArgument(
    "expected a SparseMatrixCSC, sparse CSC object, dense matrix or nested array",
  );
}

/** Base class for opaque direct sparse factors. */
export abstract class SparseFactorization {
  readonly dtype: Dtype;
  readonly rows: number;
  readonly cols: number;
  readonly info: number;
  readonly kind: "cholesky" | "ldlt" | "lu" | "qr";
  protected owner: SparseOwner;
  private handle: any;
  private _freed = false;

  protected constructor(
    owner: SparseOwner,
    dtype: Dtype,
    rows: number,
    cols: number,
    info: number,
    kind: "cholesky" | "ldlt" | "lu" | "qr",
    handle: any,
  ) {
    this.owner = owner;
    this.dtype = dtype;
    this.rows = rows;
    this.cols = cols;
    this.info = info;
    this.kind = kind;
    this.handle = handle;
    owner._registerSparseFactor?.(this);
  }

  get issuccess(): boolean {
    return this.info === 0;
  }

  get freed(): boolean {
    return this._freed;
  }

  get closed(): boolean {
    return this._freed;
  }

  get uplo(): undefined {
    return undefined;
  }

  private _ensureOpen(): void {
    if (this._freed) {
      throw new InvalidArgument(`sparse ${this.kind} factor has been freed`);
    }
  }

  private _solveRaw(b: RealTypedArray, x: RealTypedArray): void {
    this._ensureOpen();
    if (this.rows === 0 || this.cols === 0) return;
    const res = this.owner._abi.raw(this.dtype, "sparse_factor_solve", [
      { kind: "ptr", value: this.handle },
      { kind: "typedArray", tag: this.dtype, count: this.rows, value: b, dir: "in" },
      { kind: "typedArray", tag: this.dtype, count: this.cols, value: x, dir: "out" },
    ]);
    const st = Number(res.value);
    if (st !== 0) throw errorFromStatus(st, `sparse_${this.kind}_solve`, 0);
  }

  solve(rhs: MatrixLike | JabrVector | ArrayLike<any>): any {
    this._ensureOpen();
    const owner = this.owner;
    const tag = this.dtype;
    const inLen = this.rows;
    const outLen = this.cols;
    const comps = components(tag);
    if (owner._looksLikeVector(rhs)) {
      const v = owner._toVector(rhs as any, tag);
      if (v.length !== inLen) {
        throw new DimensionMismatch(
          `sparse ${this.kind} solve: rhs length ${v.length} != ${inLen}`,
        );
      }
      const b = makeScalarArray(tag, inLen);
      for (let i = 0; i < inLen; i++) writeScalarAt(b, i * comps, tag, v.get(i));
      const x = makeScalarArray(tag, outLen);
      this._solveRaw(b, x);
      const out = allocateVector(outLen, tag, owner as any);
      for (let i = 0; i < outLen; i++) {
        out.set(i, readScalarAt(x, i * comps, tag));
      }
      return out;
    }
    const M = owner._toMatrix(rhs as any, tag);
    if (M.rows !== inLen) {
      throw new DimensionMismatch(`sparse ${this.kind} solve: rhs rows ${M.rows} != ${inLen}`);
    }
    const out = allocateMatrix("col", outLen, M.cols, tag, owner as any);
    if (outLen === 0 || M.cols === 0) return out;
    const b = makeScalarArray(tag, inLen);
    const x = makeScalarArray(tag, outLen);
    for (let j = 0; j < M.cols; j++) {
      for (let i = 0; i < inLen; i++) writeScalarAt(b, i * comps, tag, M.get(i, j));
      this._solveRaw(b, x);
      for (let i = 0; i < outLen; i++) {
        out.set(i, j, readScalarAt(x, i * comps, tag));
      }
    }
    return out;
  }

  ldiv(rhs: MatrixLike | JabrVector | ArrayLike<any>): any {
    return this.solve(rhs);
  }

  solveInto(rhs: MatrixLike | JabrVector): any {
    return this.ldivInto(rhs);
  }

  ldivInto(rhs: MatrixLike | JabrVector): any {
    if (!isMatrixLike(rhs) && !isJabrVector(rhs))
      throw new InvalidArgument(
        "ldivInto solves in place and needs a JabrVector/JabrMatrix right-hand side; " +
          "use solve() for a new result",
      );
    // The solve runs in the factor's dtype: writing it back into a rhs of
    // another dtype would narrow or convert it silently.
    if (rhs.dtype !== this.dtype)
      throw new InvalidArgument(
        `ldivInto: the right-hand side has dtype ${rhs.dtype} but the solution has dtype ` +
          `${this.dtype}; it is updated in place and Jabr never narrows or converts results. ` +
          `Pass rhs.astype("${this.dtype}") (or matching dtypes) and use it`,
      );
    if (isMatrixLike(rhs) && rhs._kind() !== "dense")
      throw new InvalidArgument(
        `ldivInto: the right-hand side is a ${rhs._kind()} view, which cannot hold the full ` +
          "solution; pass a dense matrix",
      );
    const sol = this.solve(rhs);
    if (isMatrixLike(rhs)) {
      if (!isMatrixLike(sol)) throw new InvalidArgument("expected a matrix solution");
      // A tall QR writes its least-squares solution into the first `cols`
      // rows of the right-hand side, like the vector form.
      if (rhs.rows < sol.rows || rhs.cols !== sol.cols) {
        throw new DimensionMismatch(
          `ldivInto: solution is ${sol.rows}\u00d7${sol.cols}, rhs is ${rhs.rows}\u00d7${rhs.cols}`,
        );
      }
      for (let i = 0; i < sol.rows; i++) {
        for (let j = 0; j < sol.cols; j++) rhs.set(i, j, sol.get(i, j));
      }
      return rhs;
    }
    const n = Math.min(rhs.length, sol.length);
    for (let i = 0; i < n; i++) rhs.set(i, sol.get(i));
    return rhs;
  }

  free(): void {
    if (this._freed) return;
    this._freed = true;
    const handle = this.handle;
    this.handle = null;
    this.owner._unregisterSparseFactor?.(this);
    if (handle !== null && handle !== undefined && handle !== 0) {
      this.owner._abi.call(
        this.dtype,
        "sparse_factor_free",
        [{ kind: "ptr", value: handle }],
        "void",
      );
    }
  }

  delete(): void {
    this.free();
  }

  dispose(): void {
    this.free();
  }

  [Symbol.dispose](): void {
    this.free();
  }
}

function createSparseFactor(
  owner: SparseOwner,
  input: any,
  name: "sparse_cholesky_factor" | "sparse_ldlt_factor" | "sparse_lu_factor" | "sparse_qr_factor",
  kind: "cholesky" | "ldlt" | "lu" | "qr",
  extraArgs: any[] = [],
): { matrix: SparseMatrixCSC; handle: any; info: number } {
  const matrix = asSparseMatrix(input);
  if (kind === "qr" && matrix.rows < matrix.cols) {
    throw new DimensionMismatch(
      `sparse QR requires rows >= cols, got ${matrix.rows}\u00d7${matrix.cols}`,
    );
  }
  owner._requireType(matrix.dtype);
  const res = owner._abi.raw(matrix.dtype, name, [
    { kind: "sparse", value: matrix },
    ...extraArgs,
    { kind: "ptrOut" },
    { kind: "sizeOut" },
  ]);
  const info = Number(res.outs[1] ?? 0);
  const handle = res.outs[0];
  const st = Number(res.value);
  if (st !== 0) {
    if (handle !== null && handle !== undefined && handle !== 0) {
      try {
        owner._abi.call(
          matrix.dtype,
          "sparse_factor_free",
          [{ kind: "ptr", value: handle }],
          "void",
        );
      } catch {
        // best effort cleanup on failed factorization
      }
    }
    if (st === 4) {
      // The CSC structure was validated above, so libjabr rejected the
      // values or (Cholesky/LDLT) upper-triangle-only storage.
      throw new InvalidArgument(
        `${name}: invalid argument (the values contain NaN or Infinity, or a ` +
          "Cholesky/LDLT input stores only its strict upper triangle)",
      );
    }
    throw errorFromStatus(st, name, info);
  }
  if (handle === null || handle === undefined || handle === 0) {
    throw new JabrError(`${name} returned a null factor handle`);
  }
  return { matrix, handle, info };
}

export class SparseCholeskyFactor extends SparseFactorization {
  constructor(owner: SparseOwner, matrix: SparseFactorInput, options?: SparseFactorOptions);
  constructor(matrix: SparseFactorInput, owner: SparseOwner, options?: SparseFactorOptions);
  constructor(matrix: SparseFactorInput, options?: SparseFactorOptions);
  constructor(first: any, second?: any, third?: any) {
    const { owner, input, options } = resolveFactorArgs(
      first,
      second,
      third,
      ["check"],
      "sparseCholesky",
    );
    const check = boolOpt(options.check, true, "sparseCholesky: check");
    const { matrix, handle, info } = createSparseFactor(
      owner,
      input,
      "sparse_cholesky_factor",
      "cholesky",
      [{ kind: "int", value: check ? 1 : 0 }],
    );
    super(owner, matrix.dtype, matrix.rows, matrix.cols, info, "cholesky", handle);
  }
}

export class SparseLDLTFactor extends SparseFactorization {
  constructor(owner: SparseOwner, matrix: SparseFactorInput, options?: SparseFactorOptions);
  constructor(matrix: SparseFactorInput, owner: SparseOwner, options?: SparseFactorOptions);
  constructor(matrix: SparseFactorInput, options?: SparseFactorOptions);
  constructor(first: any, second?: any, third?: any) {
    const { owner, input } = resolveFactorArgs(first, second, third, [], "sparseLdlt");
    const { matrix, handle, info } = createSparseFactor(owner, input, "sparse_ldlt_factor", "ldlt");
    super(owner, matrix.dtype, matrix.rows, matrix.cols, info, "ldlt", handle);
  }
}

export class SparseLUFactor extends SparseFactorization {
  constructor(owner: SparseOwner, matrix: SparseFactorInput, options?: SparseFactorOptions);
  constructor(matrix: SparseFactorInput, owner: SparseOwner, options?: SparseFactorOptions);
  constructor(matrix: SparseFactorInput, options?: SparseFactorOptions);
  constructor(first: any, second?: any, third?: any) {
    const { owner, input } = resolveFactorArgs(first, second, third, [], "sparseLU");
    const { matrix, handle, info } = createSparseFactor(owner, input, "sparse_lu_factor", "lu");
    super(owner, matrix.dtype, matrix.rows, matrix.cols, info, "lu", handle);
  }
}

export class SparseQRFactor extends SparseFactorization {
  constructor(owner: SparseOwner, matrix: SparseFactorInput, options?: SparseFactorOptions);
  constructor(matrix: SparseFactorInput, owner: SparseOwner, options?: SparseFactorOptions);
  constructor(matrix: SparseFactorInput, options?: SparseFactorOptions);
  constructor(first: any, second?: any, third?: any) {
    const { owner, input } = resolveFactorArgs(first, second, third, [], "sparseQR");
    const { matrix, handle, info } = createSparseFactor(owner, input, "sparse_qr_factor", "qr");
    super(owner, matrix.dtype, matrix.rows, matrix.cols, info, "qr", handle);
  }
}
