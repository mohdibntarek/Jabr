/** Packed symmetric, Hermitian and triangular matrices (BLAS column packing). */

import {
  type Complex,
  type Dtype,
  type ScalarValue,
  components,
  conjValue,
  isComplex,
  isComplexValue,
  normalizeUplo,
  promoteDtype,
  readScalarAt,
  toComplex,
  typedArrayFor,
  writeScalarAt,
} from "./types.js";
import { DimensionMismatch, InvalidArgument, boolOpt, checkOptions } from "./errors.js";
import {
  type JabrOwner,
  MatrixLike,
  allocateMatrix,
  isJabrVector,
  materializeMatrixLike,
} from "./matrix.js";

export function packedLength(n: number): number {
  return (n * (n + 1)) / 2;
}

function packedIndex(n: number, i: number, j: number, upper: boolean): number {
  if (upper) {
    // i <= j
    return i + (j * (j + 1)) / 2;
  }
  // i >= j
  return i + ((2 * n - j - 1) * j) / 2;
}

function inferPackedDtype(source: any, opts: any): Dtype {
  if (opts.dtype) return opts.dtype;
  if (source && source.dtype) return source.dtype;
  // A typed buffer's element width decides the precision, so the native
  // call never reads it as a wider type.
  const fromData =
    source && typeof source === "object" && !ArrayBuffer.isView(source) && "data" in source;
  const buf = fromData ? source.data : source;
  if (buf instanceof Float32Array) return "f32";
  if (buf instanceof Float64Array) return "f64";
  // In `{data, n}` every entry is a scalar, so [re, im] pairs are complex too.
  if (fromData && Array.isArray(buf) && buf.some(isComplexValue)) return "c64";
  // Flat entries such as {re, im} (an array entry would mean nested rows).
  if (
    Array.isArray(buf) &&
    buf.some((v) => !ArrayBuffer.isView(v) && !Array.isArray(v) && isComplexValue(v))
  )
    return "c64";
  if (source && source.length) {
    for (let i = 0; i < source.length; i++) {
      const row = source[i];
      if (Array.isArray(row) || ArrayBuffer.isView(row)) {
        for (let j = 0; j < (row as any).length; j++) {
          const v = (row as any)[j];
          if (isComplexValue(v)) return "c64";
        }
      }
    }
  }
  return "f64";
}

/**
 * Copy a flat JS array into a typed buffer of `dtype`. Either every entry is
 * a number (a component: re, im interleaved for complex dtypes) or every
 * entry is a complex value (`{re, im}` or `[re, im]`). Anything else is an
 * error, never a silent NaN.
 */
/** A complex value (`{re, im}` or `[re, im]`) whose parts are numbers. */
function isNumericComplex(v: unknown): boolean {
  if (Array.isArray(v)) return v.length === 2 && v.every((x) => typeof x === "number");
  return (
    isComplexValue(v) && typeof (v as any).re === "number" && typeof (v as any).im === "number"
  );
}

export function packedDataFromArray(
  raw: readonly unknown[],
  dtype: Dtype,
): Float32Array | Float64Array {
  const comps = components(dtype);
  const bad = raw.findIndex((v) => typeof v !== "number" && !isNumericComplex(v));
  if (bad >= 0) {
    throw new InvalidArgument(
      `packed matrix data entry ${bad} (${String(raw[bad])}) is not a number or complex value`,
    );
  }
  if (raw.some((v) => typeof v !== "number")) {
    if (comps !== 2) {
      throw new InvalidArgument(`packed ${dtype} data must contain only numbers`);
    }
    // Numbers are components and complex values are whole entries, so a mix
    // has no single meaning.
    if (raw.some((v) => typeof v === "number")) {
      throw new InvalidArgument(
        "packed matrix data mixes numbers and complex values; use only interleaved " +
          "re, im numbers or only complex entries",
      );
    }
    const data = new (typedArrayFor(dtype))(raw.length * 2);
    raw.forEach((v, i) => writeScalarAt(data, i * 2, dtype, v as ScalarValue));
    return data;
  }
  return (typedArrayFor(dtype) as Float64ArrayConstructor).from(raw as number[]);
}

export class PackedMatrix extends MatrixLike {
  readonly n!: number;
  readonly dtype!: Dtype;
  readonly isUpper!: boolean;
  readonly unit!: boolean;
  readonly _herm!: boolean;
  readonly _tri!: boolean;
  readonly data!: Float32Array | Float64Array;
  readonly offset!: number;
  readonly layout = 0 as const;

  constructor(
    kind: "sym" | "herm" | "tri",
    source: any,
    options: {
      dtype?: Dtype;
      uplo?: "U" | "L" | boolean;
      upper?: boolean;
      unit?: boolean;
      data?: Float32Array | Float64Array | ArrayLike<number>;
      n?: number;
      offset?: number;
    } = {},
  ) {
    super();
    const what =
      kind === "sym" ? "packedSymmetric" : kind === "herm" ? "packedHermitian" : "packedTriangular";
    // `unit` is a triangular-only option; anything unknown is an error.
    checkOptions(
      options,
      ["dtype", "uplo", "upper", "data", "n", "offset", ...(kind === "tri" ? ["unit"] : [])],
      what,
    );
    options = options ?? {};
    this._herm = kind === "herm";
    this._tri = kind === "tri";
    // A packed source keeps its own triangle and unit diagonal by default.
    const packedSource = source instanceof PackedMatrix ? source : null;
    // `uplo` accepts "U"/"L"/"upper"/"lower" or a boolean ("lower" used to
    // select the upper triangle); a contradictory `upper` throws.
    const upperOpt = boolOpt(options.upper, undefined, `${what}: upper`);
    const uploOpt = options.uplo === undefined ? undefined : normalizeUplo(options.uplo) === "U";
    if (upperOpt !== undefined && uploOpt !== undefined && upperOpt !== uploOpt)
      throw new InvalidArgument(
        `${what}: contradictory uplo=${String(options.uplo)} and upper=${String(upperOpt)}`,
      );
    const upper = upperOpt ?? uploOpt ?? packedSource?.isUpper ?? true;
    this.isUpper = upper;
    // Only a triangular copy of a triangular source inherits its unit diagonal.
    this.unit = boolOpt(
      options.unit,
      this._tri && packedSource?._tri ? packedSource.unit : false,
      `${what}: unit`,
    );
    const dtype = options.dtype ?? inferPackedDtype(source, options);
    if (dtype !== "f32" && dtype !== "f64" && dtype !== "c32" && dtype !== "c64") {
      throw new InvalidArgument(`unsupported dtype ${String(dtype)}`);
    }
    this.dtype = dtype;
    const comps = components(dtype);

    let n: number;
    let data: Float32Array | Float64Array;
    let offset = options.offset ?? 0;

    if (
      packedSource &&
      packedSource.isUpper === upper &&
      packedSource.dtype === dtype &&
      packedSource._kind() === this._kind() &&
      packedSource.unit === this.unit
    ) {
      // Same kind and layout: share the source's buffer (like the typed-array
      // and `{data}` forms), so in-place updates reach both. Otherwise (e.g.
      // a unit triangular source, whose diagonal is implicit) copy through
      // get().
      n = packedSource.n;
      data = packedSource.data;
      offset = options.offset ?? packedSource.offset;
    } else if (typeof source === "number") {
      n = source;
      if (!Number.isInteger(n) || n < 0) {
        throw new InvalidArgument(`packed matrix order must be a non-negative integer, got ${n}`);
      }
      data = new (typedArrayFor(dtype))(packedLength(n) * comps);
    } else if (source instanceof Float32Array || source instanceof Float64Array) {
      if (typeof options.n === "number") {
        n = options.n;
        data = source as any;
      } else {
        // Infer n from packed length.
        const count = source.length / comps;
        n = Math.round((Math.sqrt(8 * count + 1) - 1) / 2);
        if (packedLength(n) !== count)
          throw new DimensionMismatch("packed matrix buffer length does not match n(n+1)/2");
        data = source as any;
      }
    } else if (
      source &&
      typeof source === "object" &&
      !(source instanceof PackedMatrix) &&
      "data" in source &&
      "n" in source
    ) {
      n = Number(source.n);
      const raw = source.data;
      if (raw instanceof Float32Array || raw instanceof Float64Array) {
        data = raw;
      } else if (Array.isArray(raw)) {
        // A plain array is copied into a typed buffer of the matrix's dtype.
        data = packedDataFromArray(raw, dtype);
      } else {
        throw new InvalidArgument(
          "packed matrix data must be a Float32Array, Float64Array or array",
        );
      }
    } else if (
      source &&
      typeof source === "object" &&
      typeof source.get === "function" &&
      typeof source.rows === "number" &&
      typeof source.cols === "number"
    ) {
      if (source.rows !== source.cols) {
        throw new DimensionMismatch(
          `packed matrix source must be square, got ${source.rows}\u00d7${source.cols}`,
        );
      }
      n = source.rows;
      data = new (typedArrayFor(dtype))(packedLength(n) * comps);
      for (let j = 0; j < n; j++) {
        const i0 = upper ? 0 : j;
        const i1 = upper ? j + 1 : n;
        for (let i = i0; i < i1; i++) {
          const idx = packedIndex(n, i, j, upper);
          writeScalarAt(data, idx * comps, dtype, source.get(i, j));
        }
      }
    } else if (
      Array.isArray(source) ||
      source instanceof Float32Array ||
      source instanceof Float64Array
    ) {
      // Nested rows or flat array.
      if (
        Array.isArray(source) &&
        source.length > 0 &&
        (Array.isArray(source[0]) || ArrayBuffer.isView(source[0]))
      ) {
        n = source.length;
        for (let i = 0; i < n; i++) {
          if ((source[i] as any).length !== n)
            throw new DimensionMismatch("packed matrix source must be square");
        }
        const len = packedLength(n) * comps;
        data = new (typedArrayFor(dtype))(len);
        for (let j = 0; j < n; j++) {
          for (let i = upper ? 0 : j; i < (upper ? j + 1 : n); i++) {
            const idx = packedIndex(n, i, j, upper);
            writeScalarAt(data, idx * comps, dtype, source[i][j]);
          }
        }
      } else if (Array.isArray(source)) {
        data = packedDataFromArray(source, dtype);
        const count = data.length / comps;
        n = Math.round((Math.sqrt(8 * count + 1) - 1) / 2);
        if (packedLength(n) !== count)
          throw new DimensionMismatch("packed matrix array length does not match n(n+1)/2");
      } else {
        throw new InvalidArgument("unsupported packed matrix source");
      }
    } else {
      throw new InvalidArgument("unsupported packed matrix source");
    }

    if (!Number.isInteger(n) || n < 0) {
      throw new InvalidArgument(`packed matrix order must be a non-negative integer, got ${n}`);
    }
    if (!Number.isInteger(offset) || offset < 0) {
      throw new InvalidArgument(
        `packed matrix offset must be a non-negative integer, got ${offset}`,
      );
    }
    if (data.BYTES_PER_ELEMENT !== typedArrayFor(dtype).BYTES_PER_ELEMENT) {
      throw new InvalidArgument(
        `packed matrix dtype ${dtype} does not match a ${data.constructor.name} buffer`,
      );
    }
    // A short buffer is an error, never padded: padding would copy a
    // caller's buffer, so later in-place updates would not reach it.
    const needed = (offset + packedLength(n)) * comps;
    if (data.length < needed) {
      throw new DimensionMismatch(
        `packed matrix buffer has ${data.length} values; order ${n} needs ${needed}`,
      );
    }
    (this as any).n = n;
    (this as any).data = data;
    (this as any).offset = offset;
  }

  get rows(): number {
    return this.n;
  }
  get cols(): number {
    return this.n;
  }

  _kind(): "packed-sym" | "packed-herm" | "packed-tri" {
    if (this._tri) return "packed-tri";
    return this._herm ? "packed-herm" : "packed-sym";
  }

  _denseInfo(): never {
    throw new InvalidArgument(
      "packed matrices have no dense descriptor; materialize with toMatrix()",
    );
  }

  _inStoredTriangle(i: number, j: number): boolean {
    return this.isUpper ? i <= j : i >= j;
  }

  _checkIndex(i: number, j: number): void {
    if (
      !Number.isInteger(i) ||
      !Number.isInteger(j) ||
      i < 0 ||
      j < 0 ||
      i >= this.n ||
      j >= this.n
    ) {
      throw new RangeError(
        `packed matrix index (${i}, ${j}) out of bounds for ${this.n}\u00d7${this.n}`,
      );
    }
  }

  get(i: number, j: number): number | Complex {
    this._checkIndex(i, j);
    if (this.unit && i === j && this._tri) return isComplex(this.dtype) ? { re: 1, im: 0 } : 1;
    let ii = i;
    let jj = j;
    let mirrored = false;
    if (!this._inStoredTriangle(i, j)) {
      if (this._tri) return isComplex(this.dtype) ? { re: 0, im: 0 } : 0;
      ii = j;
      jj = i;
      mirrored = true;
    }
    const idx = packedIndex(this.n, ii, jj, this.isUpper);
    let v = readScalarAt(this.data, (this.offset + idx) * components(this.dtype), this.dtype);
    if (mirrored && this._herm && isComplex(this.dtype)) v = conjValue(this.dtype, v) as Complex;
    if (this._herm && i === j) v = isComplex(this.dtype) ? (v as Complex).re : (v as number);
    return v;
  }

  set(i: number, j: number, value: ScalarValue): this {
    // Validated before the packed index is formed: an out-of-range index
    // would otherwise write past the packed region of the caller's buffer.
    this._checkIndex(i, j);
    if (!this._inStoredTriangle(i, j)) {
      throw new InvalidArgument("cannot write outside the stored triangle of a packed matrix");
    }
    if (this.unit && i === j && this._tri)
      throw new InvalidArgument("cannot write the diagonal of a unit packed triangular matrix");
    let v = value;
    if (this._herm && i === j && isComplex(this.dtype)) v = { re: toComplex(value).re, im: 0 };
    const idx = packedIndex(this.n, i, j, this.isUpper);
    writeScalarAt(this.data, (this.offset + idx) * components(this.dtype), this.dtype, v);
    return this;
  }

  storage(): Float32Array | Float64Array {
    const comps = components(this.dtype);
    return this.data.subarray(this.offset * comps, (this.offset + packedLength(this.n)) * comps);
  }

  toMatrix(): MatrixLike {
    const out = allocateMatrix(1, this.n, this.n, this.dtype, this._jabr);
    for (let i = 0; i < this.n; i++) {
      for (let j = 0; j < this.n; j++) out.set(i, j, this.get(i, j));
    }
    return out;
  }

  copy(): MatrixLike {
    return this.toMatrix();
  }

  toArray(): any[] {
    const out: any[] = new Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const row: any[] = new Array(this.n);
      for (let j = 0; j < this.n; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }

  transpose(): MatrixLike {
    // Transposing swaps the stored triangle; since only column packing is
    // implemented, materialize.
    const M = this.toMatrix().transpose();
    return M;
  }

  adjoint(): MatrixLike {
    const M = this.toMatrix().adjoint();
    return M;
  }

  conj(): MatrixLike {
    return this.toMatrix().conj();
  }
}

export class PackedSymmetric extends PackedMatrix {
  constructor(source: any, options: any = {}) {
    super("sym", source, options);
  }
}

export class PackedHermitian extends PackedMatrix {
  constructor(source: any, options: any = {}) {
    super("herm", source, options);
  }
}

export class PackedTriangular extends PackedMatrix {
  constructor(source: any, options: any = {}) {
    super("tri", source, options);
  }
}

export function isPacked(value: unknown): value is PackedMatrix {
  return value instanceof PackedMatrix;
}

export function rankUpdate(owner: any, P: any, x: any, yOrOptions?: any, maybeOptions?: any): any {
  if (!isPacked(P)) throw new InvalidArgument("rankUpdate expects a packed matrix");
  let y: any = null;
  let opts: any = {};
  const isScalarArg = (v: any): boolean =>
    typeof v === "number" ||
    (v &&
      typeof v === "object" &&
      !Array.isArray(v) &&
      !ArrayBuffer.isView(v) &&
      !("get" in v) &&
      "re" in v &&
      "im" in v);
  if (yOrOptions === undefined || yOrOptions === null) {
    opts = maybeOptions ?? {};
  } else if (isScalarArg(yOrOptions)) {
    opts = { ...(maybeOptions ?? {}), alpha: yOrOptions };
  } else if (
    yOrOptions &&
    typeof yOrOptions === "object" &&
    !Array.isArray(yOrOptions) &&
    !ArrayBuffer.isView(yOrOptions) &&
    !("get" in yOrOptions)
  ) {
    opts = yOrOptions;
  } else {
    y = yOrOptions;
    // rankUpdate(P, x, y, alpha): a positional alpha after the second vector.
    opts = isScalarArg(maybeOptions) ? { alpha: maybeOptions } : (maybeOptions ?? {});
  }
  checkOptions(opts, ["alpha"], "rankUpdate");
  opts = opts ?? {};
  // SPR/SPR2 update a symmetric/Hermitian matrix: on triangular storage the
  // result would silently stop being the matrix P + alpha x xᵀ.
  if (P._kind() === "packed-tri")
    throw new InvalidArgument(
      "rankUpdate needs a packed symmetric or Hermitian matrix; a triangular matrix plus a " +
        "symmetric update is not triangular",
    );
  const dtype = P.dtype;
  const tag = dtype;
  // P is updated in place, so a vector of a wider dtype (f64 into f32, complex
  // into real) would be narrowed silently; plain arrays adopt P's dtype.
  for (const v of y === null || y === undefined ? [x] : [x, y]) {
    const vdt: Dtype | undefined = isJabrVector(v)
      ? v.dtype
      : v instanceof Float64Array
        ? "f64"
        : v instanceof Float32Array
          ? "f32"
          : undefined;
    if (vdt !== undefined && promoteDtype(dtype, vdt) !== dtype)
      throw new InvalidArgument(
        `rankUpdate: P has dtype ${dtype} but the vector has dtype ${vdt}; P is updated in ` +
          `place and Jabr never narrows. Use P of dtype ${promoteDtype(dtype, vdt)} (or convert ` +
          "the vector explicitly)",
      );
  }
  const xv = owner._toVector(x, dtype);
  if (xv.length !== P.n)
    throw new DimensionMismatch(
      `rankUpdate: vector length ${xv.length} != packed matrix size ${P.n}`,
    );
  let yv: any = null;
  if (y !== null && y !== undefined) {
    yv = owner._toVector(y, dtype);
    if (yv.length !== P.n)
      throw new DimensionMismatch(`rankUpdate: second vector length ${yv.length} != ${P.n}`);
  }
  const alpha = opts.alpha ?? (isComplex(dtype) ? { re: 1, im: 0 } : 1);
  if (!yv && P._herm && isComplexValue(alpha) && toComplex(alpha).im !== 0)
    throw new InvalidArgument("rankUpdate: a Hermitian rank-1 update (HPR) needs a real alpha");
  const tagArg = tag;
  if (yv) {
    owner._abi.callStatus(
      tagArg,
      "spr2",
      [
        { kind: "typedArray", tag, count: packedLength(P.n), dir: "inout", value: P.storage() },
        { kind: "size", value: P.n },
        { kind: "int", value: P.isUpper ? 1 : 0 },
        { kind: "int", value: P._herm ? 1 : 0 },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef() },
        { kind: "scalar", value: alpha, tag },
      ],
      "i32",
      "spr2",
    );
  } else {
    owner._abi.callStatus(
      tagArg,
      "spr",
      [
        { kind: "typedArray", tag, count: packedLength(P.n), dir: "inout", value: P.storage() },
        { kind: "size", value: P.n },
        { kind: "int", value: P.isUpper ? 1 : 0 },
        { kind: "int", value: P._herm ? 1 : 0 },
        { kind: "vec", value: xv._vecRef() },
        { kind: "scalar", value: alpha, tag },
      ],
      "i32",
      "spr",
    );
  }
  return P;
}
