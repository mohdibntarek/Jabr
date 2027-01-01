/** Dense matrices, vectors, lazy views and packed storage. */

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
  components,
  conjValue,
  elementBytes,
  isComplex,
  isComplexValue,
  readScalarAt,
  spanElements,
  toComplex,
  typedArrayFor,
  validateShape,
  writeScalarAt,
  realScalarValue,
} from "./types.js";
import { DimensionMismatch, InvalidArgument, checkOptions } from "./errors.js";

export interface JabrOwner {
  readonly target: "frontend" | "backend";
  rowMajor(...args: any[]): any;
  colMajor(...args: any[]): any;
  zeros(...args: any[]): any;
  ones(...args: any[]): any;
  eye(...args: any[]): any;
  vector(...args: any[]): any;
  mul(a: any, b: any, opts?: any): any;
  ldiv(a: any, b: any, opts?: any): any;
  rdiv(a: any, b: any, opts?: any): any;
  [key: string]: any;
}

export interface MatrixOptions {
  dtype?: Dtype;
  ld?: number;
  data?: RealTypedArray | ArrayLike<number>;
  offset?: number;
  layout?: LayoutName;
  copy?: boolean;
}

export type NestedArray = ArrayLike<unknown>;

export type MatrixInput =
  MatrixLike | JabrVector | NestedArray | RealTypedArray | ArrayLike<number>;

/**
 * Layout code of a layout option (`"row"`/`"col"`, their long spellings, or
 * 0/1). An unrecognized value throws instead of silently meaning row-major.
 */
export function layoutCode(layout: LayoutName | string | number | undefined): LayoutCode {
  if (layout === undefined) return 0;
  const v = String(layout).trim().toLowerCase();
  if (v === "col" || v === "column" || v === "c" || v === "colmajor" || v === "1") return 1;
  if (v === "row" || v === "r" || v === "rowmajor" || v === "0") return 0;
  throw new InvalidArgument(`invalid layout ${String(layout)}: use "row" or "col"`);
}

function oppositeLayout(layout: LayoutCode): LayoutCode {
  return layout === 0 ? 1 : 0;
}

function checkDtype(dtype: Dtype): void {
  if (dtype !== "f32" && dtype !== "f64" && dtype !== "c32" && dtype !== "c64") {
    throw new InvalidArgument(`unsupported dtype ${String(dtype)} (supported: f32, f64, c32, c64)`);
  }
}

function zeroScalar(dtype: Dtype): ScalarValue {
  return isComplex(dtype) ? { re: 0, im: 0 } : 0;
}

function oneScalar(dtype: Dtype): ScalarValue {
  return isComplex(dtype) ? { re: 1, im: 0 } : 1;
}

function typedArrayMatches(dtype: Dtype, data: unknown): data is RealTypedArray {
  const Ctor = typedArrayFor(dtype);
  return data instanceof Ctor;
}

function ensureTypedArray(
  dtype: Dtype,
  source: RealTypedArray | ArrayLike<number>,
  requiredComponents: number,
  what: string,
): RealTypedArray {
  if (typedArrayMatches(dtype, source)) {
    if (source.length < requiredComponents) {
      throw new DimensionMismatch(
        `${what}: buffer has ${source.length / components(dtype)} scalar elements, need at least ${requiredComponents / components(dtype)}`,
      );
    }
    return source;
  }
  if (ArrayBuffer.isView(source)) {
    // A different but same-width typed array (or a number[]-like wrapper).
    const Ctor = typedArrayFor(dtype);
    const out = new Ctor(source.length);
    for (let i = 0; i < source.length; i++) out[i] = Number((source as any)[i]);
    if (out.length < requiredComponents) {
      throw new DimensionMismatch(`${what}: buffer is too small`);
    }
    return out;
  }
  const Ctor = typedArrayFor(dtype);
  const out = new Ctor(Math.max(requiredComponents, source.length));
  for (let i = 0; i < source.length; i++) out[i] = Number(source[i]);
  return out;
}

export function isMatrixLike(value: unknown): value is MatrixLike {
  return value instanceof MatrixLike;
}

export function isJabrVector(value: unknown): value is JabrVector {
  return value instanceof JabrVector;
}

export interface DenseInfo {
  ref: MatRef;
  transpose: boolean;
  conj: boolean;
}

export abstract class MatrixLike {
  abstract readonly rows: number;
  abstract readonly cols: number;
  abstract readonly dtype: Dtype;
  abstract readonly layout: LayoutCode;
  _jabr?: JabrOwner;

  get shape(): [number, number] {
    return [this.rows, this.cols];
  }

  get length(): number {
    return this.rows * this.cols;
  }

  abstract _kind(): "dense" | "tri" | "sym" | "packed-sym" | "packed-herm" | "packed-tri";
  abstract _denseInfo(): DenseInfo;
  abstract get(i: number, j: number): number | Complex;
  abstract set(i: number, j: number, value: ScalarValue): this;
  abstract copy(): MatrixLike;
  abstract toArray(): any[];

  /** Tightly packed row-major copy of the logical matrix. */
  toTypedArray(): RealTypedArray {
    const out = new (typedArrayFor(this.dtype))(this.rows * this.cols * components(this.dtype));
    const comps = components(this.dtype);
    let p = 0;
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        const v = this.get(i, j);
        writeScalarAt(out, p, this.dtype, v);
        p += comps;
      }
    }
    return out;
  }

  /** Underlying storage view when meaningful; copies for lazy views. */
  storage(): RealTypedArray {
    return this.toTypedArray();
  }

  // NumPy/ndarray-style conveniences shared by all matrix-like objects.
  get ndim(): number {
    return 2;
  }

  get size(): number {
    return this.rows * this.cols;
  }

  get T(): MatrixLike {
    return this.transpose();
  }

  get H(): MatrixLike {
    return this.adjoint();
  }

  tolist(): any[] {
    return this.toArray();
  }

  conjugate(): MatrixLike {
    return this.conj();
  }

  astype(dtype: Dtype): MatrixLike {
    if (dtype === this.dtype) return this.copy();
    return copyAsDtypeMatrix(this, dtype, this._jabr);
  }

  /** Flatten in row-major (C) order to a 1-D vector (copy). */
  ravel(): JabrVector {
    const comps = components(this.dtype);
    const out = allocateVector(this.rows * this.cols, this.dtype, this._jabr);
    let idx = 0;
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) {
        const v = this.get(i, j);
        writeScalarAt(out.data, out.offset + idx * comps, this.dtype, v);
        idx++;
      }
    }
    return out;
  }

  flatten(): JabrVector {
    return this.ravel();
  }

  dot(other: MatrixLike | JabrVector | ArrayLike<any>): any {
    if (!this._jabr) throw new InvalidArgument("matrix is not attached to a Jabr instance");
    return this._jabr.numpy.matmul(this, other);
  }

  matmul(other: MatrixLike | JabrVector | ArrayLike<any>, opts?: any): any {
    if (!this._jabr) throw new InvalidArgument("matrix is not attached to a Jabr instance");
    return this._jabr.numpy.matmul(this, other, opts);
  }

  transpose(): MatrixLike {
    return makeOpView(this, true, false);
  }

  adjoint(): MatrixLike {
    return makeOpView(this, true, true);
  }

  conj(): MatrixLike {
    return makeOpView(this, false, true);
  }

  lower(): MatrixLike {
    return new TriangularView(this, false, false);
  }

  upper(): MatrixLike {
    return new TriangularView(this, true, false);
  }

  unitlower(): MatrixLike {
    return new TriangularView(this, false, true);
  }

  unitupper(): MatrixLike {
    return new TriangularView(this, true, true);
  }

  symmetric(uplo: "U" | "L" | boolean = "U"): MatrixLike {
    const upper = typeof uplo === "boolean" ? uplo : String(uplo).toUpperCase() !== "L";
    return new SymmetricView(this, upper, false);
  }

  hermitian(uplo: "U" | "L" | boolean = "U"): MatrixLike {
    const upper = typeof uplo === "boolean" ? uplo : String(uplo).toUpperCase() !== "L";
    return new SymmetricView(this, upper, true);
  }

  mul(other: MatrixLike | JabrVector | ArrayLike<number>, opts?: any): any {
    if (!this._jabr)
      throw new InvalidArgument(
        "matrix is not attached to a Jabr instance; create it with jabr.rowMajor/colMajor or pass it to jabr.mul",
      );
    return this._jabr.mul(this, other, opts);
  }

  ldiv(other: MatrixLike | JabrVector | ArrayLike<number>, opts?: any): any {
    if (!this._jabr) throw new InvalidArgument("matrix is not attached to a Jabr instance");
    return this._jabr.ldiv(this, other, opts);
  }

  rdiv(other: MatrixLike | JabrVector | ArrayLike<number>, opts?: any): any {
    if (!this._jabr) throw new InvalidArgument("matrix is not attached to a Jabr instance");
    return this._jabr.rdiv(this, other, opts);
  }

  solve(rhs: MatrixLike | JabrVector | ArrayLike<number>, opts?: any): any {
    return this.ldiv(rhs, opts);
  }

  [Symbol.iterator](): Iterator<any> {
    const rows = this.rows;
    const cols = this.cols;
    let i = 0;
    return {
      next: () => {
        if (i >= rows) return { done: true, value: undefined };
        const row: any[] = [];
        for (let j = 0; j < cols; j++) row.push(this.get(i, j));
        i++;
        return { done: false, value: row };
      },
    };
  }

  toString(): string {
    return `${this.constructor.name}(${this.rows}\u00d7${this.cols}, ${this.dtype}, ${this.layout === 0 ? "row" : "col"})`;
  }
}

export class JabrMatrix extends MatrixLike {
  rows!: number;
  cols!: number;
  dtype!: Dtype;
  layout!: LayoutCode;
  ld!: number;
  data!: RealTypedArray;
  offset!: number;

  constructor(...args: any[]) {
    super();
    initMatrix(this, 0, args);
  }

  _kind(): "dense" {
    return "dense";
  }

  _denseInfo(): DenseInfo {
    return {
      ref: {
        data: this.data,
        offset: this.offset,
        rows: this.rows,
        cols: this.cols,
        ld: this.ld,
        layout: this.layout,
      },
      transpose: false,
      conj: false,
    };
  }

  _elementComponentOffset(i: number, j: number): number {
    if (
      !Number.isInteger(i) ||
      !Number.isInteger(j) ||
      i < 0 ||
      j < 0 ||
      i >= this.rows ||
      j >= this.cols
    ) {
      throw new RangeError(
        `matrix index (${i}, ${j}) out of bounds for ${this.rows}\u00d7${this.cols}`,
      );
    }
    const elem = this.layout === 0 ? this.offset + i * this.ld + j : this.offset + j * this.ld + i;
    return elem * components(this.dtype);
  }

  get(i: number, j: number): number | Complex {
    return readScalarAt(this.data, this._elementComponentOffset(i, j), this.dtype);
  }

  set(i: number, j: number, value: ScalarValue): this {
    writeScalarAt(this.data, this._elementComponentOffset(i, j), this.dtype, value);
    return this;
  }

  copy(): JabrMatrix {
    const out = allocateMatrix(this.layout, this.rows, this.cols, this.dtype, this._jabr);
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) out.set(i, j, this.get(i, j));
    }
    return out;
  }

  toArray(): any[] {
    const out: any[] = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row: any[] = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }

  storage(): RealTypedArray {
    const comps = components(this.dtype);
    const span = spanElements(this.rows, this.cols, this.ld, this.layout);
    return this.data.subarray(this.offset * comps, (this.offset + span) * comps);
  }

  /** Alias for the underlying typed array view (for plain dense matrices). */
  get typedArray(): RealTypedArray {
    return this.data;
  }
}

export class RowMajorMatrix extends JabrMatrix {
  constructor(...args: any[]) {
    super(...args);
    // Re-run with the right layout; super already initialized as row-major.
  }
}

export class ColMajorMatrix extends JabrMatrix {
  constructor(...args: any[]) {
    super(...args);
    initMatrix(this, 1, args);
  }
}

function inferDtypeFromNested(source: any): Dtype {
  if (!source || source.length === 0) return "f64";
  const row = source[0];
  if (row == null) return "f64";
  if (Array.isArray(row) || ArrayBuffer.isView(row)) {
    for (let j = 0; j < (row as any).length; j++) {
      const v = (row as any)[j];
      if (v === undefined || v === null) continue;
      if (isComplexValue(v)) return "c64";
      return "f64";
    }
  }
  if (isComplexValue(row)) return "c64";
  return "f64";
}

function nestedShape(source: any): [number, number] {
  if (!Array.isArray(source) && !ArrayBuffer.isView(source)) {
    throw new InvalidArgument("expected a nested array or typed array");
  }
  const rows = (source as any).length;
  if (rows === 0) return [0, 0];
  const first = source[0];
  if (!Array.isArray(first) && !ArrayBuffer.isView(first)) return [rows, 1];
  const cols = (first as any).length;
  return [rows, cols];
}

function getNestedValue(source: any, i: number, j: number): any {
  const row = source[i];
  if (row == null) throw new DimensionMismatch(`row ${i} is missing`);
  const v = row[j];
  if (v === undefined) throw new DimensionMismatch(`row ${i} has no column ${j}`);
  return v;
}

function isFlatTypedArray(value: unknown): value is RealTypedArray {
  return value instanceof Float32Array || value instanceof Float64Array;
}

function isFlatNumericArray(value: unknown): value is ArrayLike<number> {
  return Array.isArray(value) && (value.length === 0 || typeof value[0] === "number");
}

const DENSE_OPTION_KEYS = ["dtype", "ld", "data", "offset", "layout", "copy"];

/** Validated dense-constructor options (unknown keys throw instead of being ignored). */
function denseOptions(opts: unknown, target: JabrMatrix): MatrixOptions {
  checkOptions(opts, DENSE_OPTION_KEYS, target.constructor.name);
  return (opts ?? {}) as MatrixOptions;
}

function initMatrix(target: JabrMatrix, forcedLayout: LayoutCode, args: any[]): void {
  const opts: MatrixOptions = {};
  let rows: number;
  let cols: number;
  let layout: LayoutCode = forcedLayout;
  let dtype: Dtype;
  let ld: number;
  let offset = 0;
  let data: RealTypedArray;

  const first = args[0];
  if (typeof first === "number") {
    rows = first;
    cols = Number(args[1]);
    Object.assign(opts, denseOptions(args[2], target));
    if (opts.layout !== undefined) layout = layoutCode(opts.layout);
    dtype = opts.dtype ?? "f64";
    checkDtype(dtype);
    if (!Number.isInteger(rows) || rows < 0 || !Number.isInteger(cols) || cols < 0) {
      throw new RangeError("matrix dimensions must be non-negative integers");
    }
    ld = opts.ld ?? (layout === 0 ? cols : rows);
    validateShape(rows, cols, ld, layout, target.constructor.name);
    offset = opts.offset ?? 0;
    if (!Number.isInteger(offset) || offset < 0)
      throw new RangeError("offset must be a non-negative integer");
    const span = spanElements(rows, cols, ld, layout);
    const required = (offset + span) * components(dtype);
    if (opts.data !== undefined) {
      data = ensureTypedArray(dtype, opts.data as any, required, target.constructor.name);
    } else {
      data = new (typedArrayFor(dtype))(required);
    }
  } else if (
    isFlatTypedArray(first) &&
    typeof args[1] === "number" &&
    typeof args[2] === "number"
  ) {
    const raw = first;
    rows = args[1];
    cols = args[2];
    Object.assign(opts, denseOptions(args[3], target));
    if (opts.layout !== undefined) layout = layoutCode(opts.layout);
    dtype = opts.dtype ?? (raw instanceof Float32Array ? "f32" : "f64");
    checkDtype(dtype);
    ld = opts.ld ?? (layout === 0 ? cols : rows);
    validateShape(rows, cols, ld, layout, target.constructor.name);
    offset = opts.offset ?? 0;
    if (!Number.isInteger(offset) || offset < 0)
      throw new RangeError("offset must be a non-negative integer");
    const span = spanElements(rows, cols, ld, layout);
    const required = (offset + span) * components(dtype);
    if (opts.copy === true) {
      // Copy (and convert) the source values component by component. The
      // source is read through its own element type, so a dtype of another
      // width converts the numbers instead of reinterpreting the raw bytes.
      if (raw.length < required) {
        throw new DimensionMismatch(
          `${target.constructor.name}: buffer has ${raw.length / components(dtype)} scalar elements, need at least ${required / components(dtype)}`,
        );
      }
      data = new (typedArrayFor(dtype))(required);
      for (let i = 0; i < required; i++) data[i] = raw[i];
    } else {
      data = ensureTypedArray(dtype, raw, required, target.constructor.name);
    }
  } else if (
    isFlatNumericArray(first) &&
    typeof args[1] === "number" &&
    typeof args[2] === "number"
  ) {
    rows = args[1];
    cols = args[2];
    Object.assign(opts, denseOptions(args[3], target));
    if (opts.layout !== undefined) layout = layoutCode(opts.layout);
    dtype = opts.dtype ?? "f64";
    checkDtype(dtype);
    ld = opts.ld ?? (layout === 0 ? cols : rows);
    validateShape(rows, cols, ld, layout, target.constructor.name);
    offset = opts.offset ?? 0;
    if (!Number.isInteger(offset) || offset < 0)
      throw new RangeError("offset must be a non-negative integer");
    const span = spanElements(rows, cols, ld, layout);
    const required = (offset + span) * components(dtype);
    // A short flat array is an error, as for a typed array: never zero-pad.
    if (first.length < required) {
      throw new DimensionMismatch(
        `${target.constructor.name}: array has ${first.length / components(dtype)} scalar elements, need at least ${required / components(dtype)}`,
      );
    }
    data = new (typedArrayFor(dtype))(required);
    for (let i = 0; i < required; i++) data[i] = Number(first[i]);
  } else if (Array.isArray(first) || ArrayBuffer.isView(first)) {
    // Nested rows: [[...], [...]] (or an array of typed-array rows).
    const source = first as any;
    Object.assign(opts, denseOptions(args[1], target));
    if (opts.layout !== undefined) layout = layoutCode(opts.layout);
    [rows, cols] = nestedShape(source);
    dtype = opts.dtype ?? inferDtypeFromNested(source);
    checkDtype(dtype);
    const flat = isFlatTypedArray(source);
    if (flat && args[1] && typeof args[1] === "object" && typeof (args[1] as any).ld === "number") {
      // handled above
    }
    ld = opts.ld ?? (layout === 0 ? cols : rows);
    validateShape(rows, cols, ld, layout, target.constructor.name);
    offset = 0;
    const span = spanElements(rows, cols, ld, layout);
    data = new (typedArrayFor(dtype))(span * components(dtype));
    const comps = components(dtype);
    if (rows === 1 && cols > 0 && isFlatTypedArray(source[0])) {
      // array of typed-array rows
    }
    for (let i = 0; i < rows; i++) {
      const row = source[i];
      if (!Array.isArray(row) && !ArrayBuffer.isView(row)) {
        throw new DimensionMismatch(`row ${i} is not an array`);
      }
      if ((row as any).length !== cols) {
        throw new DimensionMismatch(`row ${i} has length ${(row as any).length}, expected ${cols}`);
      }
      for (let j = 0; j < cols; j++) {
        const v = getNestedValue(source, i, j);
        const elem = layout === 0 ? i * ld + j : j * ld + i;
        writeScalarAt(data, elem * comps, dtype, v);
      }
    }
  } else if (typeof first === "object" && first !== null && "rows" in first && "cols" in first) {
    // Copy another matrix-like object.
    const src = first as MatrixLike;
    rows = src.rows;
    cols = src.cols;
    Object.assign(opts, denseOptions(args[1], target));
    if (opts.layout !== undefined) layout = layoutCode(opts.layout);
    dtype = opts.dtype ?? src.dtype;
    checkDtype(dtype);
    ld = opts.ld ?? (layout === 0 ? cols : rows);
    validateShape(rows, cols, ld, layout, target.constructor.name);
    const span = spanElements(rows, cols, ld, layout);
    data = new (typedArrayFor(dtype))(span * components(dtype));
    const comps = components(dtype);
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const elem = layout === 0 ? i * ld + j : j * ld + i;
        let v = src.get(i, j);
        if (src.dtype !== dtype) {
          if (isComplex(dtype) && !isComplex(src.dtype)) v = { re: v as number, im: 0 };
          else if (!isComplex(dtype) && isComplex(src.dtype)) v = (v as Complex).re;
        }
        writeScalarAt(data, elem * comps, dtype, v);
      }
    }
  } else {
    throw new InvalidArgument("unsupported matrix constructor arguments");
  }

  target.rows = rows;
  target.cols = cols;
  target.dtype = dtype;
  target.layout = layout;
  target.ld = ld;
  target.offset = offset;
  target.data = data;
}

export function allocateMatrix(
  layout: LayoutCode | LayoutName,
  rows: number,
  cols: number,
  dtype: Dtype = "f64",
  owner?: JabrOwner,
  ld?: number,
): JabrMatrix {
  checkDtype(dtype);
  const code = typeof layout === "string" ? layoutCode(layout) : layout;
  const useLd = ld ?? (code === 0 ? cols : rows);
  validateShape(rows, cols, useLd, code, "allocateMatrix");
  const span = spanElements(rows, cols, useLd, code);
  const data = new (typedArrayFor(dtype))(span * components(dtype));
  const m = Object.create(
    code === 0 ? RowMajorMatrix.prototype : ColMajorMatrix.prototype,
  ) as JabrMatrix;
  m.rows = rows;
  m.cols = cols;
  m.dtype = dtype;
  m.layout = code;
  m.ld = useLd;
  m.offset = 0;
  m.data = data;
  m._jabr = owner;
  return m;
}

/** Wrap an existing dense descriptor as a Row-/ColMajorMatrix view (zero copy). */
export function matrixFromRef(owner: JabrOwner | undefined, ref: MatRef, dtype: Dtype): JabrMatrix {
  const m = Object.create(
    ref.layout === 0 ? RowMajorMatrix.prototype : ColMajorMatrix.prototype,
  ) as JabrMatrix;
  m.rows = ref.rows;
  m.cols = ref.cols;
  m.dtype = dtype;
  m.layout = ref.layout;
  m.ld = ref.ld;
  m.offset = ref.offset;
  m.data = ref.data;
  m._jabr = owner;
  return m;
}

export function matrixFromNested(
  source: any,
  layout: LayoutCode | LayoutName,
  options: MatrixOptions = {},
  owner?: JabrOwner,
): JabrMatrix {
  const code = typeof layout === "string" ? layoutCode(layout) : layout;
  const opts = { ...options, layout: code === 0 ? "row" : "col" } as MatrixOptions;
  const m = code === 0 ? new RowMajorMatrix(source, opts) : new ColMajorMatrix(source, opts);
  m._jabr = owner;
  return m;
}

export function matrixFromFlat(
  data: RealTypedArray | ArrayLike<number>,
  rows: number,
  cols: number,
  layout: LayoutCode | LayoutName,
  options: MatrixOptions = {},
  owner?: JabrOwner,
): JabrMatrix {
  const code = typeof layout === "string" ? layoutCode(layout) : layout;
  const opts = { ...options, layout: code === 0 ? "row" : "col" } as MatrixOptions;
  const m =
    code === 0
      ? new RowMajorMatrix(data as any, rows, cols, opts)
      : new ColMajorMatrix(data as any, rows, cols, opts);
  m._jabr = owner;
  return m;
}

// ---------------------------------------------------------------------------
// Lazy views
// ---------------------------------------------------------------------------

export function makeOpView(base: MatrixLike, transpose: boolean, conj: boolean): MatrixLike {
  if (base instanceof OpView) {
    const t = base._transpose !== transpose;
    const c = base._conj !== conj;
    if (!t && !c) return base._base;
    return new OpView(base._base, t, c);
  }
  if (!transpose && !conj) return base;
  return new OpView(base, transpose, conj);
}

export class OpView extends MatrixLike {
  readonly _base: MatrixLike;
  readonly _transpose: boolean;
  readonly _conj: boolean;
  readonly rows: number;
  readonly cols: number;
  readonly dtype: Dtype;
  readonly layout: LayoutCode;

  constructor(base: MatrixLike, transpose: boolean, conj: boolean) {
    super();
    this._base = base;
    this._transpose = transpose;
    this._conj = conj;
    this.rows = transpose ? base.cols : base.rows;
    this.cols = transpose ? base.rows : base.cols;
    this.dtype = base.dtype;
    this.layout = transpose ? oppositeLayout(base.layout) : base.layout;
    this._jabr = base._jabr;
  }

  _kind(): "dense" {
    return "dense";
  }

  _denseInfo(): DenseInfo {
    const info = this._base._denseInfo();
    return {
      ref: info.ref,
      transpose: info.transpose !== this._transpose,
      conj: info.conj !== this._conj,
    };
  }

  private map(i: number, j: number): [number, number] {
    if (
      !Number.isInteger(i) ||
      !Number.isInteger(j) ||
      i < 0 ||
      j < 0 ||
      i >= this.rows ||
      j >= this.cols
    ) {
      throw new RangeError(
        `matrix index (${i}, ${j}) out of bounds for ${this.rows}\u00d7${this.cols}`,
      );
    }
    return this._transpose ? [j, i] : [i, j];
  }

  get(i: number, j: number): number | Complex {
    const [bi, bj] = this.map(i, j);
    let v = this._base.get(bi, bj);
    if (this._conj && isComplex(this.dtype)) v = conjValue(this.dtype, v) as Complex;
    return v;
  }

  set(i: number, j: number, value: ScalarValue): this {
    const [bi, bj] = this.map(i, j);
    const stored = this._conj ? conjValue(this.dtype, value) : value;
    this._base.set(bi, bj, stored);
    return this;
  }

  copy(): MatrixLike {
    return materializeMatrixLike(this);
  }

  toArray(): any[] {
    const out: any[] = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row: any[] = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }

  transpose(): MatrixLike {
    return makeOpView(this._base, !this._transpose, this._conj);
  }

  adjoint(): MatrixLike {
    return makeOpView(this._base, !this._transpose, !this._conj);
  }

  conj(): MatrixLike {
    return makeOpView(this._base, this._transpose, !this._conj);
  }

  lower(): MatrixLike {
    return new TriangularView(this, false, false);
  }

  upper(): MatrixLike {
    return new TriangularView(this, true, false);
  }

  unitlower(): MatrixLike {
    return new TriangularView(this, false, true);
  }

  unitupper(): MatrixLike {
    return new TriangularView(this, true, true);
  }

  symmetric(uplo: "U" | "L" | boolean = "U"): MatrixLike {
    const upper = typeof uplo === "boolean" ? uplo : String(uplo).toUpperCase() !== "L";
    return new SymmetricView(this, upper, false);
  }

  hermitian(uplo: "U" | "L" | boolean = "U"): MatrixLike {
    const upper = typeof uplo === "boolean" ? uplo : String(uplo).toUpperCase() !== "L";
    return new SymmetricView(this, upper, true);
  }
}

export function materializeMatrixLike(src: MatrixLike): JabrMatrix {
  const layout = src.layout;
  const out = allocateMatrix(layout, src.rows, src.cols, src.dtype, src._jabr);
  for (let i = 0; i < src.rows; i++) {
    for (let j = 0; j < src.cols; j++) out.set(i, j, src.get(i, j));
  }
  return out;
}

/**
 * Plain descriptor of a dense operand's logical values, for native calls that
 * take no op flag. A transposed view is its base descriptor with rows/cols
 * and layout swapped (no copy); conjugation is the identity for real dtypes,
 * and a conjugated complex input is copied. A conjugated complex output
 * cannot be written in place and is rejected.
 */
export function plainDenseRef(src: MatrixLike, what: string, output = false): MatRef {
  const info = src._denseInfo();
  if (!info.conj || !isComplex(src.dtype)) {
    if (!info.transpose) return info.ref;
    const r = info.ref;
    return {
      data: r.data,
      offset: r.offset,
      rows: r.cols,
      cols: r.rows,
      ld: r.ld,
      layout: r.layout === 0 ? 1 : 0,
    };
  }
  if (output) throw new InvalidArgument(`${what}: cannot write through a conjugated complex view`);
  return materializeMatrixLike(src)._denseInfo().ref;
}

export interface TriInfo {
  ref: MatRef;
  upper: boolean;
  unit: boolean;
  transpose: boolean;
  conj: boolean;
}

export class TriangularView extends MatrixLike {
  readonly _base: MatrixLike;
  readonly isUpper: boolean;
  readonly unit: boolean;
  readonly rows: number;
  readonly cols: number;
  readonly dtype: Dtype;
  readonly layout: LayoutCode;

  constructor(base: MatrixLike, upper: boolean, unit: boolean) {
    super();
    if (base.rows !== base.cols) {
      throw new DimensionMismatch(
        `triangular view requires a square matrix, got ${base.rows}\u00d7${base.cols}`,
      );
    }
    this._base = base;
    this.isUpper = upper;
    this.unit = unit;
    this.rows = base.rows;
    this.cols = base.cols;
    this.dtype = base.dtype;
    this.layout = base.layout;
    this._jabr = base._jabr;
  }

  _kind(): "tri" {
    return "tri";
  }

  _denseInfo(): DenseInfo {
    throw new InvalidArgument("a triangular view has no dense descriptor; use _resolveTri()");
  }

  _resolveTri(): TriInfo {
    const info = this._base._denseInfo();
    return {
      ref: info.ref,
      upper: this.isUpper !== info.transpose,
      unit: this.unit,
      transpose: info.transpose,
      conj: info.conj,
    };
  }

  _inTriangle(i: number, j: number): boolean {
    return this.isUpper ? i <= j : i >= j;
  }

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
        `matrix index (${i}, ${j}) out of bounds for ${this.rows}\u00d7${this.cols}`,
      );
    }
    if (!this._inTriangle(i, j)) return zeroScalar(this.dtype) as any;
    if (this.unit && i === j) return oneScalar(this.dtype) as any;
    return this._base.get(i, j);
  }

  set(i: number, j: number, value: ScalarValue): this {
    if (!this._inTriangle(i, j)) {
      throw new InvalidArgument("cannot write outside the stored triangle of a triangular view");
    }
    if (this.unit && i === j) {
      throw new InvalidArgument("cannot write the diagonal of a unit triangular view");
    }
    this._base.set(i, j, value);
    return this;
  }

  copy(): MatrixLike {
    return materializeMatrixLike(this);
  }

  toArray(): any[] {
    const out: any[] = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row: any[] = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }

  transpose(): MatrixLike {
    return new TriangularView(this._base.transpose(), !this.isUpper, this.unit);
  }

  adjoint(): MatrixLike {
    return new TriangularView(this._base.adjoint(), !this.isUpper, this.unit);
  }

  conj(): MatrixLike {
    return new TriangularView(this._base.conj(), this.isUpper, this.unit);
  }
}

export interface SymInfo {
  ref: MatRef;
  upper: boolean;
  herm: boolean;
  conjA: boolean;
}

export class SymmetricView extends MatrixLike {
  readonly _base: MatrixLike;
  readonly isUpper: boolean;
  readonly isHermitian: boolean;
  readonly rows: number;
  readonly cols: number;
  readonly dtype: Dtype;
  readonly layout: LayoutCode;

  constructor(base: MatrixLike, upper: boolean, herm: boolean) {
    super();
    if (base.rows !== base.cols) {
      throw new DimensionMismatch(
        `symmetric view requires a square matrix, got ${base.rows}\u00d7${base.cols}`,
      );
    }
    this._base = base;
    this.isUpper = upper;
    this.isHermitian = herm;
    this.rows = base.rows;
    this.cols = base.cols;
    this.dtype = base.dtype;
    this.layout = base.layout;
    this._jabr = base._jabr;
  }

  _kind(): "sym" {
    return "sym";
  }

  _denseInfo(): DenseInfo {
    throw new InvalidArgument("a symmetric view has no dense descriptor; use _resolveSym()");
  }

  _resolveSym(): SymInfo {
    const info = this._base._denseInfo();
    return {
      ref: info.ref,
      upper: this.isUpper !== info.transpose,
      herm: this.isHermitian,
      // The opposite triangle of the base storage holds the conjugates of a
      // Hermitian matrix's entries, so a transposed base flips conjugation.
      conjA: info.conj !== (this.isHermitian && info.transpose),
    };
  }

  _inTriangle(i: number, j: number): boolean {
    return this.isUpper ? i <= j : i >= j;
  }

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
        `matrix index (${i}, ${j}) out of bounds for ${this.rows}\u00d7${this.cols}`,
      );
    }
    let v: number | Complex;
    if (this._inTriangle(i, j)) {
      v = this._base.get(i, j);
    } else {
      v = this._base.get(j, i);
      if (this.isHermitian && isComplex(this.dtype)) v = conjValue(this.dtype, v) as Complex;
    }
    if (this.isHermitian && i === j) {
      v = isComplex(this.dtype) ? (v as Complex).re : (v as number);
    }
    return v;
  }

  set(i: number, j: number, value: ScalarValue): this {
    if (this._inTriangle(i, j)) {
      if (this.isHermitian && i === j && isComplex(this.dtype)) {
        const c = toComplex(value);
        this._base.set(i, j, { re: c.re, im: 0 });
      } else {
        this._base.set(i, j, value);
      }
    } else {
      const stored = this.isHermitian ? conjValue(this.dtype, value) : value;
      this._base.set(j, i, stored);
    }
    return this;
  }

  copy(): MatrixLike {
    return materializeMatrixLike(this);
  }

  toArray(): any[] {
    const out: any[] = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row: any[] = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }

  transpose(): MatrixLike {
    if (this.isHermitian) return new SymmetricView(this._base.conj(), this.isUpper, true);
    return this;
  }

  adjoint(): MatrixLike {
    if (this.isHermitian) return this;
    return new SymmetricView(this._base.conj(), this.isUpper, false);
  }

  conj(): MatrixLike {
    return new SymmetricView(this._base.conj(), this.isUpper, this.isHermitian);
  }
}

// ---------------------------------------------------------------------------
// Vectors
// ---------------------------------------------------------------------------

export class JabrVector {
  readonly length: number;
  readonly dtype: Dtype;
  readonly data: RealTypedArray;
  readonly offset: number;
  readonly inc: number;
  _jabr?: JabrOwner;

  constructor(...args: any[]) {
    const first = args[0];
    const opts: { dtype?: Dtype; data?: RealTypedArray; offset?: number; inc?: number } =
      typeof args[1] === "object" && args[1] !== null ? args[1] : {};
    let len: number;
    let dtype: Dtype;
    let data: RealTypedArray;
    let offset = opts.offset ?? 0;
    let inc = opts.inc ?? 1;

    if (typeof first === "number") {
      len = first;
      dtype = opts.dtype ?? (typeof args[1] === "string" ? args[1] : (args[2]?.dtype ?? "f64"));
      if (!Number.isInteger(len) || len < 0)
        throw new RangeError("vector length must be a non-negative integer");
      // A fresh buffer covers the whole strided view.
      const span = len === 0 ? 0 : (len - 1) * Math.abs(inc) + 1;
      data = new (typedArrayFor(dtype))((offset + span) * components(dtype));
    } else if (isFlatTypedArray(first)) {
      dtype = opts.dtype ?? (first instanceof Float32Array ? "f32" : "f64");
      checkDtype(dtype);
      // A buffer of the dtype's element width is wrapped zero-copy (complex
      // data interleaved); an explicit dtype of another width converts the
      // component values instead of relabelling the buffer.
      data = typedArrayMatches(dtype, first) ? first : typedArrayFor(dtype).from(first);
      len = args[1] && typeof args[1] === "number" ? args[1] : data.length / components(dtype);
      if (typeof args[1] === "number" && typeof args[2] === "object") Object.assign(opts, args[2]);
      offset = opts.offset ?? 0;
      inc = opts.inc ?? 1;
    } else if (Array.isArray(first)) {
      len = first.length;
      dtype = opts.dtype ?? (first.some((v) => isComplexValue(v)) ? "c64" : "f64");
      const comps = components(dtype);
      const span = len === 0 ? 0 : (len - 1) * Math.abs(inc) + 1;
      data = new (typedArrayFor(dtype))((offset + span) * comps);
      for (let i = 0; i < len; i++) {
        const elem = offset + (inc >= 0 ? i * inc : (len - 1 - i) * Math.abs(inc));
        writeScalarAt(data, elem * comps, dtype, first[i]);
      }
    } else if (typeof first === "object" && first !== null && "length" in first) {
      const src = first as ArrayLike<any>;
      len = src.length;
      dtype = opts.dtype ?? "f64";
      data = new (typedArrayFor(dtype))(len * components(dtype));
      const comps = components(dtype);
      for (let i = 0; i < len; i++) writeScalarAt(data, i * comps, dtype, src[i]);
    } else {
      throw new InvalidArgument("unsupported vector constructor arguments");
    }
    if (dtype !== "f32" && dtype !== "f64" && dtype !== "c32" && dtype !== "c64") {
      throw new InvalidArgument(`unsupported dtype ${String(dtype)}`);
    }
    const comps = components(dtype);
    const span = len === 0 ? 0 : (len - 1) * Math.abs(inc) + 1;
    if (!Number.isInteger(offset) || offset < 0)
      throw new RangeError("offset must be non-negative");
    // A buffer too short for the view is an error: growing it would silently
    // copy (breaking zero-copy aliasing) and zero-pad the missing elements.
    if (span > 0 && data.length < (offset + span) * comps) {
      throw new DimensionMismatch(
        `vector buffer has ${data.length} components, need ${(offset + span) * comps} for length ${len}, offset ${offset} and inc ${inc}`,
      );
    }
    this.length = len;
    this.dtype = dtype;
    this.data = data;
    this.offset = offset;
    this.inc = inc;
  }

  get size(): number {
    return this.length;
  }

  get shape(): [number] {
    return [this.length];
  }

  get ndim(): number {
    return 1;
  }

  get T(): JabrVector {
    return this;
  }

  tolist(): any[] {
    return this.toArray();
  }

  astype(dtype: Dtype): JabrVector {
    return copyAsDtypeVector(this, dtype, this._jabr);
  }

  conjugate(): JabrVector {
    return this.conj();
  }

  conj(): JabrVector {
    const out = allocateVector(this.length, this.dtype, this._jabr);
    for (let i = 0; i < this.length; i++) {
      out.set(i, conjValue(this.dtype, this.get(i)) as any);
    }
    return out;
  }

  ravel(): JabrVector {
    return this.copy();
  }

  flatten(): JabrVector {
    return this.copy();
  }

  dot(other: MatrixLike | JabrVector | ArrayLike<any>): any {
    if (!this._jabr) throw new InvalidArgument("vector is not attached to a Jabr instance");
    return this._jabr.numpy.matmul(this, other);
  }

  matmul(other: MatrixLike | JabrVector | ArrayLike<any>, opts?: any): any {
    if (!this._jabr) throw new InvalidArgument("vector is not attached to a Jabr instance");
    return this._jabr.numpy.matmul(this, other, opts);
  }

  _vecRef(): VecRef {
    return {
      data: this.data,
      offset: this.offset,
      len: this.length,
      inc: this.inc,
    };
  }

  _componentOffset(i: number): number {
    if (!Number.isInteger(i) || i < 0 || i >= this.length) {
      throw new RangeError(`vector index ${i} out of bounds for length ${this.length}`);
    }
    const elem =
      this.inc >= 0
        ? this.offset + i * this.inc
        : this.offset + (this.length - 1 - i) * Math.abs(this.inc);
    return elem * components(this.dtype);
  }

  get(i: number): number | Complex {
    return readScalarAt(this.data, this._componentOffset(i), this.dtype);
  }

  set(i: number, value: ScalarValue): this {
    writeScalarAt(this.data, this._componentOffset(i), this.dtype, value);
    return this;
  }

  copy(): JabrVector {
    const out = new JabrVector(this.length, { dtype: this.dtype });
    for (let i = 0; i < this.length; i++) out.set(i, this.get(i));
    out._jabr = this._jabr;
    return out;
  }

  toArray(): any[] {
    const out: any[] = new Array(this.length);
    for (let i = 0; i < this.length; i++) out[i] = this.get(i);
    return out;
  }

  toTypedArray(): RealTypedArray {
    const comps = components(this.dtype);
    const out = new (typedArrayFor(this.dtype))(this.length * comps);
    for (let i = 0; i < this.length; i++) {
      const v = this.get(i);
      writeScalarAt(out, i * comps, this.dtype, v);
    }
    return out;
  }

  storage(): RealTypedArray {
    const comps = components(this.dtype);
    const span = this.length === 0 ? 0 : (this.length - 1) * Math.abs(this.inc) + 1;
    return this.data.subarray(this.offset * comps, (this.offset + span) * comps);
  }

  get typedArray(): RealTypedArray {
    return this.data;
  }
}

export function allocateVector(
  length: number,
  dtype: Dtype = "f64",
  owner?: JabrOwner,
): JabrVector {
  const v = new JabrVector(length, { dtype });
  v._jabr = owner;
  return v;
}

export function copyAsDtypeMatrix(src: MatrixLike, dtype: Dtype, owner?: JabrOwner): JabrMatrix {
  if (src.dtype === dtype && src._kind() === "dense" && src instanceof JabrMatrix) return src;
  const out = allocateMatrix(src.layout, src.rows, src.cols, dtype, owner ?? src._jabr);
  for (let i = 0; i < src.rows; i++) {
    for (let j = 0; j < src.cols; j++) {
      let v = src.get(i, j);
      if (isComplex(dtype) && !isComplex(src.dtype)) v = { re: v as number, im: 0 };
      // A complex value converts to a real dtype only when its imaginary
      // part is zero; anything else is an error, never a silent truncation.
      else if (!isComplex(dtype) && isComplex(src.dtype)) v = realScalarValue(dtype, v);
      out.set(i, j, v);
    }
  }
  return out;
}

export function copyAsDtypeVector(
  src: JabrVector | ArrayLike<number | Complex>,
  dtype: Dtype,
  owner?: JabrOwner,
): JabrVector {
  const length = src.length;
  const out = allocateVector(length, dtype, owner);
  for (let i = 0; i < length; i++) {
    let v: any =
      (src as any)[i] !== undefined && !(src instanceof JabrVector)
        ? (src as any)[i]
        : (src as JabrVector).get(i);
    if (isComplex(dtype) && !isComplexValue(v)) v = { re: Number(v), im: 0 };
    else if (!isComplex(dtype) && isComplexValue(v)) v = realScalarValue(dtype, v);
    out.set(i, v);
  }
  return out;
}
