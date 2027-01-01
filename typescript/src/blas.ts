/** `jabr.BLAS`: BLAS levels 1-3 on Jabr's kernels (mutating names match BLAS). */

import {
  type Complex,
  type Dtype,
  type ScalarValue,
  components,
  conjValue,
  isComplex,
  isComplexValue,
  promoteDtype,
  realDtype,
  toComplex,
  typedArrayFor,
} from "./types.js";
import { DimensionMismatch, InvalidArgument, JabrError, boolOpt, checkOptions } from "./errors.js";
import {
  type MatrixLike,
  type MatrixOptions,
  isMatrixLike,
  isJabrVector,
  type JabrVector,
  allocateVector,
  plainDenseRef,
} from "./matrix.js";
import { packedDataFromArray, packedLength } from "./packed.js";

type JabrInternal = any;

function parseOp(value: unknown, fallback: "N" | "T" | "C" = "N"): "N" | "T" | "C" {
  if (value === undefined) return fallback;
  if (typeof value === "boolean") return value ? "T" : "N";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "N" || v === "NONE" || v === "NO") return "N";
    if (v === "T" || v === "TRANSPOSE") return "T";
    if (v === "C" || v === "ADJOINT" || v === "CONJTRANSPOSE") return "C";
  }
  throw new InvalidArgument(`invalid BLAS option ${String(value)}`);
}

function parseUplo(value: unknown, fallback: "U" | "L" = "U"): "U" | "L" {
  if (value === undefined) return fallback;
  if (typeof value === "boolean") return value ? "U" : "L";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "U" || v === "UPPER") return "U";
    if (v === "L" || v === "LOWER") return "L";
  }
  throw new InvalidArgument(`invalid uplo ${String(value)}`);
}

/** `uplo` of an options object, also accepting `upper: boolean` (contradictions throw). */
function uploOf(opts: any, what: string, fallback: "U" | "L" = "U"): "U" | "L" {
  const upper = boolOpt(opts.upper, undefined, `${what}: upper`);
  if (upper === undefined) return parseUplo(opts.uplo, fallback);
  const fromUpper = upper ? "U" : "L";
  if (opts.uplo !== undefined && parseUplo(opts.uplo) !== fromUpper)
    throw new InvalidArgument(
      `${what}: contradictory uplo=${String(opts.uplo)} and upper=${String(upper)}`,
    );
  return fromUpper;
}

function parseSide(value: unknown): "L" | "R" {
  if (value === undefined) return "L";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "L" || v === "LEFT") return "L";
    if (v === "R" || v === "RIGHT") return "R";
  }
  throw new InvalidArgument(`invalid side ${String(value)}: use "L" or "R"`);
}

const UPLO_KEYS = ["uplo", "upper"];
const TRI_V_KEYS = [...UPLO_KEYS, "transa", "trans", "diag"];
/** Options describing a flat packed buffer (ignored-by-design keys of a packed object are checked). */
const PACKED_KEYS = ["dtype", "n", "size", ...UPLO_KEYS, "herm", "unit"];
const SPMM_KEYS = [...PACKED_KEYS, "side", "beta", "conj_a"];

function parseDiag(value: unknown, fallback: "N" | "U" = "N"): "N" | "U" {
  if (value === undefined) return fallback;
  if (typeof value === "boolean") return value ? "U" : "N";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "N" || v === "NONUNIT") return "N";
    if (v === "U" || v === "UNIT") return "U";
  }
  throw new InvalidArgument(`invalid diag ${String(value)}`);
}

function opCodeFrom(v: "N" | "T" | "C"): number {
  if (v === "N") return 0;
  if (v === "T") return 1;
  return 3;
}

function applyOp(M: MatrixLike, op: "N" | "T" | "C"): MatrixLike {
  return op === "N" ? M : op === "T" ? M.transpose() : M.adjoint();
}

/** Rows of op(A) for a BLAS trans flag (the order of the rank-k result). */
function opRows(M: MatrixLike, trans: unknown): number {
  return parseOp(trans, "N") === "N" ? M.rows : M.cols;
}

function scalarZero(dtype: Dtype): ScalarValue {
  return isComplex(dtype) ? { re: 0, im: 0 } : 0;
}
function scalarOne(dtype: Dtype): ScalarValue {
  return isComplex(dtype) ? { re: 1, im: 0 } : 1;
}

function inplaceDtypeError(name: string, what: string, have: Dtype, tag: Dtype): InvalidArgument {
  return new InvalidArgument(
    `${name}: ${what} has dtype ${have} but the mixed-dtype operation needs ${tag}; ` +
      `${what} is updated in place, so it cannot be promoted without losing the update. ` +
      `Convert it first (e.g. ${what}.astype("${tag}")) and use that array`,
  );
}

/** Packed storage converted to a promoted dtype (real -> complex or f32 -> f64). */
function promotePackedStorage(
  storage: ArrayLike<number>,
  from: Dtype,
  to: Dtype,
  count: number,
): Float32Array | Float64Array {
  const cf = components(from);
  const ct = components(to);
  const out = new (typedArrayFor(to))(count * ct);
  for (let i = 0; i < count; i++) {
    out[i * ct] = storage[i * cf];
    if (ct === 2) out[i * ct + 1] = cf === 2 ? storage[i * cf + 1] : 0;
  }
  return out;
}

function matrixRows(A: MatrixLike): number {
  return A.rows;
}
function matrixCols(A: MatrixLike): number {
  return A.cols;
}

export class BLAS {
  private owner: JabrInternal;

  constructor(owner: JabrInternal) {
    this.owner = owner;
  }

  get_num_threads(): number {
    return this.owner.get_num_threads();
  }

  set_num_threads(n: number): void {
    this.owner.set_num_threads(n);
  }

  private ws(tag: Dtype, threads: number, ws?: any): any {
    return this.owner._workspaceHandle(tag, threads, ws);
  }

  private vec(x: any, dtype?: Dtype): JabrVector {
    return this.owner._toVector(x, dtype);
  }

  private mat(A: any, dtype?: Dtype): MatrixLike {
    return this.owner._toMatrix(A, dtype);
  }

  /** The dtype an operand has on its own (before any promotion). */
  private vdt(x: any): Dtype {
    return isJabrVector(x) ? x.dtype : this.vec(x).dtype;
  }
  private mdt(A: any): Dtype {
    return isMatrixLike(A) ? A.dtype : this.mat(A).dtype;
  }

  /**
   * A vector operand BLAS updates in place. Its storage must already hold
   * `tag` data: a converted copy would leave the caller's vector unchanged, so
   * a mismatch is an error instead of a silent promotion. (A plain JS array
   * always gets fresh storage, returned as the result, so it may convert.)
   */
  private inplaceVec(x: any, tag: Dtype, name: string, what: string): JabrVector {
    if (isJabrVector(x)) {
      if (x.dtype !== tag) throw inplaceDtypeError(name, what, x.dtype, tag);
      return x;
    }
    if (x instanceof Float32Array || x instanceof Float64Array) {
      // A typed array of the dtype's element width is wrapped zero-copy.
      if (x.BYTES_PER_ELEMENT !== typedArrayFor(tag).BYTES_PER_ELEMENT)
        throw inplaceDtypeError(name, what, x instanceof Float32Array ? "f32" : "f64", tag);
    }
    return this.vec(x, tag);
  }

  /**
   * A matrix operand BLAS updates in place (see inplaceVec). A dense matrix or
   * transposed dense view is written directly; a structured view (triangular,
   * symmetric) would be materialized into a copy the caller never sees, so it
   * throws. (A nested array gets fresh storage, returned as the result.)
   */
  private inplaceMat(A: any, tag: Dtype, name: string, what: string): MatrixLike {
    if (!isMatrixLike(A)) return this.mat(A, tag);
    if (A.dtype !== tag) throw inplaceDtypeError(name, what, A.dtype, tag);
    if (A._kind() !== "dense")
      throw new InvalidArgument(
        `${name}: ${what} is updated in place, but a ${A._kind()} view has no dense storage ` +
          "to write and Jabr never updates a hidden copy; pass the underlying dense matrix",
      );
    return A;
  }

  private checkVec(v: JabrVector, what: string): void {
    if (v.inc === 0 && v.length > 0)
      throw new InvalidArgument(`${what}: vector stride must be nonzero`);
  }

  // Level 1 ---------------------------------------------------------------

  dotu(x: any, y: any): number | Complex {
    const xv = this.vec(x);
    const tag = promoteDtype(xv.dtype, this.vec(y).dtype);
    const yv = this.vec(y, tag);
    const x2 = xv.dtype === tag ? xv : this.vec(x, tag);
    if (x2.length !== yv.length)
      throw new DimensionMismatch(`dotu: lengths ${x2.length} and ${yv.length} differ`);
    const res = this.owner._abi.callStatus(
      tag,
      "dotu",
      [
        { kind: "vec", value: x2._vecRef() },
        { kind: "vec", value: yv._vecRef() },
        { kind: "scalarOut", tag },
      ],
      "i32",
      "dotu",
    );
    return res.outs[0];
  }

  dotc(x: any, y: any): number | Complex {
    const xv = this.vec(x);
    const tag = promoteDtype(xv.dtype, this.vec(y).dtype);
    const yv = this.vec(y, tag);
    const x2 = xv.dtype === tag ? xv : this.vec(x, tag);
    if (x2.length !== yv.length)
      throw new DimensionMismatch(`dotc: lengths ${x2.length} and ${yv.length} differ`);
    const res = this.owner._abi.callStatus(
      tag,
      "dotc",
      [
        { kind: "vec", value: x2._vecRef() },
        { kind: "vec", value: yv._vecRef() },
        { kind: "scalarOut", tag },
      ],
      "i32",
      "dotc",
    );
    return res.outs[0];
  }

  dot(x: any, y: any): number | Complex {
    const xv = this.vec(x);
    if (isComplex(xv.dtype)) return this.dotc(x, y);
    return this.dotu(x, y);
  }

  nrm2(x: any): number {
    const xv = this.vec(x);
    this.checkVec(xv, "nrm2");
    const res = this.owner._abi.callStatus(
      xv.dtype,
      "nrm2",
      [
        { kind: "vec", value: xv._vecRef() },
        { kind: "realOut", tag: xv.dtype },
      ],
      "i32",
      "nrm2",
    );
    return Number(res.outs[0]);
  }

  asum(x: any): number {
    const xv = this.vec(x);
    this.checkVec(xv, "asum");
    const res = this.owner._abi.callStatus(
      xv.dtype,
      "asum",
      [
        { kind: "vec", value: xv._vecRef() },
        { kind: "realOut", tag: xv.dtype },
      ],
      "i32",
      "asum",
    );
    return Number(res.outs[0]);
  }

  iamax(x: any): number {
    const xv = this.vec(x);
    this.checkVec(xv, "iamax");
    const res = this.owner._abi.callStatus(
      xv.dtype,
      "iamax",
      [{ kind: "vec", value: xv._vecRef() }, { kind: "sizeOut" }],
      "i32",
      "iamax",
    );
    return Number(res.outs[0]);
  }

  axpy(alpha: ScalarValue, x: any, y: any): JabrVector {
    const tag = promoteDtype(this.vdt(x), this.vdt(y));
    const xv = this.vec(x, tag);
    const yv = this.inplaceVec(y, tag, "axpy", "y");
    if (xv.length !== yv.length)
      throw new DimensionMismatch(`axpy: lengths ${xv.length} and ${yv.length} differ`);
    this.owner._abi.callStatus(
      tag,
      "axpy",
      [
        { kind: "scalar", value: alpha, tag },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef(), dir: "inout" },
      ],
      "i32",
      "axpy",
    );
    return yv;
  }

  axpby(alpha: ScalarValue, x: any, beta: ScalarValue, y: any): JabrVector {
    const tag = promoteDtype(this.vdt(x), this.vdt(y));
    const xv = this.vec(x, tag);
    const yv = this.inplaceVec(y, tag, "axpby", "y");
    if (xv.length !== yv.length)
      throw new DimensionMismatch(`axpby: lengths ${xv.length} and ${yv.length} differ`);
    this.owner._abi.callStatus(
      tag,
      "axpby",
      [
        { kind: "scalar", value: alpha, tag },
        { kind: "vec", value: xv._vecRef() },
        { kind: "scalar", value: beta, tag },
        { kind: "vec", value: yv._vecRef(), dir: "inout" },
      ],
      "i32",
      "axpby",
    );
    return yv;
  }

  scal(alpha: ScalarValue, x: any): JabrVector {
    const xv = this.vec(x);
    this.owner._abi.callStatus(
      xv.dtype,
      "scal",
      [
        { kind: "scalar", value: alpha, tag: xv.dtype },
        { kind: "vec", value: xv._vecRef(), dir: "inout" },
      ],
      "i32",
      "scal",
    );
    return xv;
  }

  copy(x: any, y: any): JabrVector {
    const tag = promoteDtype(this.vdt(x), this.vdt(y));
    const xv = this.vec(x, tag);
    const yv = this.inplaceVec(y, tag, "copy", "y");
    if (xv.length !== yv.length)
      throw new DimensionMismatch(`copy: lengths ${xv.length} and ${yv.length} differ`);
    this.owner._abi.callStatus(
      tag,
      "copy",
      [
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef(), dir: "inout" },
      ],
      "i32",
      "copy",
    );
    return yv;
  }

  swap(x: any, y: any): [JabrVector, JabrVector] {
    // Both operands are updated in place, so they must share one dtype.
    const tag = promoteDtype(this.vdt(x), this.vdt(y));
    const xv0 = this.inplaceVec(x, tag, "swap", "x");
    const yv0 = this.inplaceVec(y, tag, "swap", "y");
    if (xv0.length !== yv0.length)
      throw new DimensionMismatch(`swap: lengths ${xv0.length} and ${yv0.length} differ`);
    this.owner._abi.callStatus(
      tag,
      "swap",
      [
        { kind: "vec", value: xv0._vecRef(), dir: "inout" },
        { kind: "vec", value: yv0._vecRef(), dir: "inout" },
      ],
      "i32",
      "swap",
    );
    return [xv0, yv0];
  }

  rot(x: any, y: any, c: number, s: ScalarValue): [JabrVector, JabrVector] {
    const tag = promoteDtype(this.vdt(x), this.vdt(y));
    const xv = this.inplaceVec(x, tag, "rot", "x");
    const yv = this.inplaceVec(y, tag, "rot", "y");
    if (xv.length !== yv.length)
      throw new DimensionMismatch(`rot: lengths ${xv.length} and ${yv.length} differ`);
    this.owner._abi.callStatus(
      xv.dtype,
      "rot",
      [
        { kind: "vec", value: xv._vecRef(), dir: "inout" },
        { kind: "vec", value: yv._vecRef(), dir: "inout" },
        { kind: "realInout", value: c, tag: xv.dtype },
        { kind: "scalar", value: s, tag: xv.dtype },
      ],
      "i32",
      "rot",
    );
    return [xv, yv];
  }

  rotg(a: ScalarValue, b: ScalarValue): { r: number | Complex; c: number; s: number | Complex } {
    const tag: Dtype = isComplexValue(a) || isComplexValue(b) ? "c64" : "f64";
    const res = this.owner._abi.callStatus(
      tag,
      "rotg",
      [
        { kind: "scalarInout", value: a, tag },
        { kind: "scalar", value: b, tag },
        { kind: "realOut", tag },
        { kind: "scalarOut", tag },
      ],
      "i32",
      "rotg",
    );
    return { r: res.outs[0], c: Number(res.outs[1]), s: res.outs[2] };
  }

  rotm(x: any, y: any, param: ArrayLike<number>): [JabrVector, JabrVector] {
    const tag = promoteDtype(this.vdt(x), this.vdt(y));
    const xv = this.inplaceVec(x, tag, "rotm", "x");
    const yv = this.inplaceVec(y, tag, "rotm", "y");
    if (xv.length !== yv.length)
      throw new DimensionMismatch(`rotm: lengths ${xv.length} and ${yv.length} differ`);
    const res = this.owner._abi.callStatus(
      tag,
      "rotm",
      [
        { kind: "vec", value: xv._vecRef(), dir: "inout" },
        { kind: "vec", value: yv._vecRef(), dir: "inout" },
        { kind: "realArray", tag, count: 5, value: param as any },
      ],
      "i32",
      "rotm",
    );
    return [xv, yv];
  }

  rotmg(
    d1: number,
    d2: number,
    x1: number,
    y1: number,
  ): { d1: number; d2: number; x1: number; param: Float32Array | Float64Array } {
    const tag: Dtype = "f64";
    const res = this.owner._abi.callStatus(
      tag,
      "rotmg",
      [
        { kind: "realInout", value: d1, tag },
        { kind: "realInout", value: d2, tag },
        { kind: "realInout", value: x1, tag },
        { kind: "realInout", value: y1, tag },
        { kind: "realArray", tag, count: 5, dir: "out" },
      ],
      "i32",
      "rotmg",
    );
    return { d1: res.outs[0], d2: res.outs[1], x1: res.outs[2], param: res.outs[4] };
  }

  // Level 2 ---------------------------------------------------------------

  gemv(
    op: unknown,
    alpha: ScalarValue,
    A: any,
    x: any,
    beta: ScalarValue = 0,
    y?: any,
  ): JabrVector {
    const opChar = parseOp(op, "N");
    const Am = this.mat(A);
    const xv0 = this.vec(x);
    const tag = promoteDtype(Am.dtype, xv0.dtype);
    const Am2 = Am.dtype === tag ? Am : this.mat(A, tag);
    const xv = xv0.dtype === tag ? xv0 : this.vec(x, tag);
    const transposed = opChar !== "N";
    const m = transposed ? Am2.cols : Am2.rows;
    const n = transposed ? Am2.rows : Am2.cols;
    if (xv.length !== n) throw new DimensionMismatch(`gemv: x length ${xv.length} != ${n}`);
    let yv: JabrVector;
    if (y === undefined) {
      yv = allocateVector(m, tag, this.owner);
    } else {
      yv = this.inplaceVec(y, tag, "gemv", "y");
      if (yv.length !== m) throw new DimensionMismatch(`gemv: y length ${yv.length} != ${m}`);
    }
    const ref = plainDenseRef(Am2, "gemv");
    const opc = opChar === "N" ? 0 : opChar === "T" ? 1 : 3;
    this.owner._abi.callStatus(
      tag,
      "gemv",
      [
        { kind: "mat", value: ref },
        { kind: "int", value: opc },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef(), dir: y !== undefined ? "inout" : "out" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag },
      ],
      "i32",
      "gemv",
    );
    return yv;
  }

  ger(alpha: ScalarValue, x: any, y: any, A?: any): any {
    return this._ger(alpha, x, y, A, false);
  }
  geru(alpha: ScalarValue, x: any, y: any, A?: any): any {
    return this._ger(alpha, x, y, A, false);
  }
  gerc(alpha: ScalarValue, x: any, y: any, A?: any): any {
    return this._ger(alpha, x, y, A, true);
  }
  private _ger(alpha: ScalarValue, x: any, y: any, A: any, conjY: boolean): any {
    let tag = promoteDtype(this.vdt(x), this.vdt(y));
    if (A !== undefined) tag = promoteDtype(tag, this.mdt(A));
    const xv = this.vec(x, tag);
    const yv = this.vec(y, tag);
    const m = xv.length;
    const n = yv.length;
    const M =
      A === undefined
        ? this.owner.zeros(m, n, { dtype: tag })
        : this.inplaceMat(A, tag, "ger", "A");
    if (M.rows !== m || M.cols !== n)
      throw new DimensionMismatch(`ger: A is ${M.rows}\u00d7${M.cols}, expected ${m}\u00d7${n}`);
    this.owner._abi.callStatus(
      tag,
      "ger",
      [
        { kind: "mat", value: plainDenseRef(M, "blas", true), dir: "inout" },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef() },
        { kind: "scalar", value: alpha, tag },
        { kind: "int", value: conjY ? 1 : 0 },
      ],
      "i32",
      "ger",
    );
    return M;
  }

  symv(A: any, x: any, opts: any = {}): JabrVector {
    checkOptions(opts, [...UPLO_KEYS, "herm", "alpha", "beta", "y"], "symv");
    opts = opts ?? {};
    const upper = uploOf(opts, "symv") === "U";
    const herm = boolOpt(opts.herm, undefined, "symv: herm");
    const alpha = opts.alpha ?? 1;
    const beta = opts.beta ?? 0;
    return this._symv(A, x, upper, herm, false, alpha, beta, opts.y);
  }

  hemv(A: any, x: any, opts: any = {}): JabrVector {
    checkOptions(opts, [...UPLO_KEYS, "alpha", "beta", "y"], "hemv");
    opts = opts ?? {};
    const upper = uploOf(opts, "hemv") === "U";
    const alpha = opts.alpha ?? 1;
    const beta = opts.beta ?? 0;
    return this._symv(A, x, upper, true, false, alpha, beta, opts.y);
  }

  private _symv(
    A: any,
    x: any,
    upper: boolean,
    hermOpt: boolean | undefined,
    conjA: boolean,
    alpha: ScalarValue,
    beta: ScalarValue,
    y?: any,
  ): JabrVector {
    let tag = promoteDtype(this.mdt(A), this.vdt(x));
    if (y !== undefined) tag = promoteDtype(tag, this.vdt(y));
    let herm = hermOpt ?? false;
    if (isMatrixLike(A) && A._kind() === "sym") {
      // A symmetric/Hermitian view is materialized as its full logical matrix,
      // so the kernel must mirror it the same way (complex symmetric and
      // Hermitian differ); a contradicting request throws instead of
      // computing with the wrong matrix.
      const viewHerm = Boolean((A as any).isHermitian);
      if (isComplex(tag) && hermOpt !== undefined && hermOpt !== viewHerm)
        throw new InvalidArgument(
          `${hermOpt ? "hemv" : "symv"}: herm=${hermOpt} contradicts the ` +
            `${viewHerm ? "Hermitian" : "complex symmetric"} view`,
        );
      herm = viewHerm;
    }
    const M = this.mat(A, tag);
    const xv = this.vec(x, tag);
    if (M.rows !== M.cols)
      throw new DimensionMismatch(`symv: A must be square, got ${M.rows}\u00d7${M.cols}`);
    if (xv.length !== M.rows)
      throw new DimensionMismatch(`symv: x length ${xv.length} != ${M.rows}`);
    const yv =
      y === undefined
        ? allocateVector(M.rows, tag, this.owner)
        : this.inplaceVec(y, tag, "symv", "y");
    if (yv.length !== M.rows)
      throw new DimensionMismatch(`symv: y length ${yv.length} != ${M.rows}`);
    this.owner._abi.callStatus(
      M.dtype,
      "symv",
      [
        { kind: "mat", value: plainDenseRef(M, "blas") },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: herm ? 1 : 0 },
        { kind: "int", value: conjA ? 1 : 0 },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef(), dir: y !== undefined ? "inout" : "out" },
        { kind: "scalar", value: alpha, tag: M.dtype },
        { kind: "scalar", value: beta, tag: M.dtype },
      ],
      "i32",
      "symv",
    );
    return yv;
  }

  trmv(A: any, x: any, opts: any = {}): JabrVector {
    return this._trv("trmv", A, x, opts);
  }
  trsv(A: any, x: any, opts: any = {}): JabrVector {
    return this._trv("trsv", A, x, opts);
  }
  private _trv(name: "trmv" | "trsv", A: any, x: any, opts: any): JabrVector {
    checkOptions(opts, TRI_V_KEYS, name);
    opts = opts ?? {};
    let upper = uploOf(opts, name) === "U";
    const op = parseOp(opts.transa ?? opts.trans, "N");
    let unit = parseDiag(opts.diag, "N") === "U";
    if (isMatrixLike(A) && A._kind() === "tri") {
      // A triangular view is materialized as its logical matrix (zeros
      // outside the triangle): the kernel must read the view's triangle, and
      // an explicit option contradicting the view throws.
      const view = A as any;
      const viewUpper = Boolean(view.isUpper);
      if ((opts.uplo !== undefined || opts.upper !== undefined) && upper !== viewUpper)
        throw new InvalidArgument(
          `${name}: uplo contradicts the ${viewUpper ? "upper" : "lower"} triangular view`,
        );
      if (opts.diag !== undefined && !unit && view.unit)
        throw new InvalidArgument(`${name}: diag="N" contradicts the unit-diagonal view`);
      upper = viewUpper;
      unit = unit || Boolean(view.unit);
    }
    const tag = promoteDtype(this.mdt(A), this.vdt(x));
    const M = this.mat(A, tag);
    const xv = this.inplaceVec(x, tag, name, "x");
    if (M.rows !== M.cols || xv.length !== M.rows)
      throw new DimensionMismatch(`${name}: dimension mismatch`);
    const opCode = opCodeFrom(op);
    this.owner._abi.callStatus(
      M.dtype,
      name,
      [
        { kind: "mat", value: plainDenseRef(M, "blas") },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: opCode },
        { kind: "int", value: unit ? 1 : 0 },
        { kind: "vec", value: xv._vecRef(), dir: "inout" },
      ],
      "i32",
      name,
    );
    return xv;
  }

  syr(A: any, alpha: ScalarValue, x: any, opts: any = {}): MatrixLike {
    return this._syr(A, alpha, x, opts, false);
  }
  her(A: any, alpha: ScalarValue, x: any, opts: any = {}): MatrixLike {
    return this._syr(A, alpha, x, opts, true);
  }
  private _syr(A: any, alpha: ScalarValue, x: any, opts: any, herm: boolean): MatrixLike {
    checkOptions(opts, UPLO_KEYS, herm ? "her" : "syr");
    opts = opts ?? {};
    const upper = uploOf(opts, herm ? "her" : "syr") === "U";
    const tag = promoteDtype(this.mdt(A), this.vdt(x));
    const M = this.inplaceMat(A, tag, herm ? "her" : "syr", "A");
    const xv = this.vec(x, tag);
    if (M.rows !== M.cols || xv.length !== M.rows)
      throw new DimensionMismatch(`syr/her: dimension mismatch`);
    this.owner._abi.callStatus(
      M.dtype,
      "syr",
      [
        { kind: "mat", value: plainDenseRef(M, "blas", true), dir: "inout" },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: herm ? 1 : 0 },
        { kind: "vec", value: xv._vecRef() },
        { kind: "scalar", value: alpha, tag: M.dtype },
      ],
      "i32",
      "syr",
    );
    return M;
  }

  syr2(A: any, alpha: ScalarValue, x: any, y: any, opts: any = {}): MatrixLike {
    return this._syr2(A, alpha, x, y, opts, false);
  }
  her2(A: any, alpha: ScalarValue, x: any, y: any, opts: any = {}): MatrixLike {
    return this._syr2(A, alpha, x, y, opts, true);
  }
  private _syr2(A: any, alpha: ScalarValue, x: any, y: any, opts: any, herm: boolean): MatrixLike {
    checkOptions(opts, UPLO_KEYS, herm ? "her2" : "syr2");
    opts = opts ?? {};
    const upper = uploOf(opts, herm ? "her2" : "syr2") === "U";
    const tag = promoteDtype(promoteDtype(this.mdt(A), this.vdt(x)), this.vdt(y));
    const M = this.inplaceMat(A, tag, herm ? "her2" : "syr2", "A");
    const xv = this.vec(x, tag);
    const yv = this.vec(y, tag);
    if (M.rows !== M.cols || xv.length !== M.rows || yv.length !== M.rows)
      throw new DimensionMismatch("syr2/her2: dimension mismatch");
    this.owner._abi.callStatus(
      M.dtype,
      "syr2",
      [
        { kind: "mat", value: plainDenseRef(M, "blas", true), dir: "inout" },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: herm ? 1 : 0 },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef() },
        { kind: "scalar", value: alpha, tag: M.dtype },
      ],
      "i32",
      "syr2",
    );
    return M;
  }

  gbmv(
    op: unknown,
    alpha: ScalarValue,
    ab: any,
    m: number,
    kl: number,
    ku: number,
    x: any,
    beta: ScalarValue = 0,
    y?: any,
  ): JabrVector {
    const opChar = parseOp(op, "N");
    const AB = this.mat(ab);
    const xv0 = this.vec(x);
    const tag = promoteDtype(AB.dtype, xv0.dtype);
    const ABm = AB.dtype === tag ? AB : this.mat(ab, tag);
    const xv = xv0.dtype === tag ? xv0 : this.vec(x, tag);
    const n = ABm.cols;
    const ylen = opChar === "N" ? m : n;
    const yv =
      y === undefined
        ? allocateVector(ylen, tag, this.owner)
        : this.inplaceVec(y, tag, "gbmv", "y");
    if (yv.length !== ylen) throw new DimensionMismatch(`gbmv: y length ${yv.length} != ${ylen}`);
    this.owner._abi.callStatus(
      tag,
      "gbmv",
      [
        { kind: "mat", value: plainDenseRef(ABm, "blas") },
        { kind: "size", value: m },
        { kind: "size", value: kl },
        { kind: "size", value: ku },
        { kind: "int", value: opChar === "N" ? 0 : opChar === "T" ? 1 : 3 },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef(), dir: y === undefined ? "out" : "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag },
      ],
      "i32",
      "gbmv",
    );
    return yv;
  }

  sbmv(alpha: ScalarValue, ab: any, k: number, x: any, opts: any = {}): JabrVector {
    checkOptions(opts, [...UPLO_KEYS, "herm", "beta", "y", "conj_a"], "sbmv");
    opts = opts ?? {};
    const upper = uploOf(opts, "sbmv") === "U";
    const herm = boolOpt(opts.herm, false, "sbmv: herm");
    const conjA = boolOpt(opts.conj_a, false, "sbmv: conj_a");
    const beta = opts.beta ?? 0;
    let tag = promoteDtype(this.mdt(ab), this.vdt(x));
    if (opts.y !== undefined) tag = promoteDtype(tag, this.vdt(opts.y));
    const AB = this.mat(ab, tag);
    const xv = this.vec(x, tag);
    const n = AB.cols;
    if (xv.length !== n) throw new DimensionMismatch(`sbmv: x length ${xv.length} != ${n}`);
    const yv =
      opts.y === undefined
        ? allocateVector(n, tag, this.owner)
        : this.inplaceVec(opts.y, tag, "sbmv", "y");
    this.owner._abi.callStatus(
      AB.dtype,
      "sbmv",
      [
        { kind: "mat", value: plainDenseRef(AB, "blas") },
        { kind: "size", value: k },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: herm ? 1 : 0 },
        { kind: "int", value: conjA ? 1 : 0 },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef(), dir: opts.y === undefined ? "out" : "inout" },
        { kind: "scalar", value: alpha, tag: AB.dtype },
        { kind: "scalar", value: beta, tag: AB.dtype },
      ],
      "i32",
      "sbmv",
    );
    return yv;
  }

  spmv(alpha: ScalarValue, P: any, x: any, opts: any = {}): JabrVector {
    checkOptions(opts, [...PACKED_KEYS, "beta", "y", "conj_a"], "spmv");
    opts = opts ?? {};
    const info = packedStorageInfo(P, opts, "spmv");
    const conjA = boolOpt(opts.conj_a, false, "spmv: conj_a");
    let tag = promoteDtype(info.tag, this.vdt(x));
    if (opts.y !== undefined) tag = promoteDtype(tag, this.vdt(opts.y));
    // The packed matrix is read only, so it may be promoted into a copy.
    const storage =
      tag === info.tag
        ? info.storage
        : promotePackedStorage(info.storage, info.tag, tag, info.count);
    const xv = this.vec(x, tag);
    if (xv.length !== info.n)
      throw new DimensionMismatch(`spmv: x length ${xv.length} != ${info.n}`);
    const beta = opts.beta ?? 0;
    const yv =
      opts.y === undefined
        ? allocateVector(info.n, tag, this.owner)
        : this.inplaceVec(opts.y, tag, "spmv", "y");
    this.owner._abi.callStatus(
      tag,
      "spmv",
      [
        { kind: "typedArray", tag, count: info.count, value: storage },
        { kind: "size", value: info.n },
        { kind: "int", value: info.upper ? 1 : 0 },
        { kind: "int", value: info.herm ? 1 : 0 },
        { kind: "int", value: conjA ? 1 : 0 },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef(), dir: opts.y === undefined ? "out" : "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag },
      ],
      "i32",
      "spmv",
    );
    return yv;
  }

  tbmv(alpha: ScalarValue, ab: any, k: number, x: any, opts: any = {}): JabrVector {
    return this._scaleResult(alpha, this._tbm("tbmv", ab, k, x, opts));
  }
  tbsv(alpha: ScalarValue, ab: any, k: number, x: any, opts: any = {}): JabrVector {
    return this._scaleResult(alpha, this._tbm("tbsv", ab, k, x, opts));
  }

  /** x = alpha*x after a triangular product/solve (op(A)^{-1}(alpha x) = alpha op(A)^{-1} x). */
  private _scaleResult(alpha: ScalarValue, xv: JabrVector): JabrVector {
    const z = toComplex(alpha);
    const one = z.re === 1 && z.im === 0;
    if (!one) this.scal(alpha, xv);
    return xv;
  }
  private _tbm(name: "tbmv" | "tbsv", ab: any, k: number, x: any, opts: any): JabrVector {
    checkOptions(opts, TRI_V_KEYS, name);
    opts = opts ?? {};
    const upper = uploOf(opts, name) === "U";
    const op = parseOp(opts.transa ?? opts.trans, "N");
    const unit = parseDiag(opts.diag, "N") === "U";
    const tag = promoteDtype(this.mdt(ab), this.vdt(x));
    const AB = this.mat(ab, tag);
    const xv = this.inplaceVec(x, tag, name, "x");
    this.owner._abi.callStatus(
      tag,
      name,
      [
        { kind: "mat", value: plainDenseRef(AB, "blas") },
        { kind: "size", value: k },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: opCodeFrom(op) },
        { kind: "int", value: unit ? 1 : 0 },
        { kind: "vec", value: xv._vecRef(), dir: "inout" },
      ],
      "i32",
      name,
    );
    return xv;
  }

  tpmv(alpha: ScalarValue, P: any, x: any, opts: any = {}): JabrVector {
    return this._scaleResult(alpha, this._tpm("tpmv", P, x, opts));
  }
  tpsv(alpha: ScalarValue, P: any, x: any, opts: any = {}): JabrVector {
    return this._scaleResult(alpha, this._tpm("tpsv", P, x, opts));
  }
  private _tpm(name: "tpmv" | "tpsv", P: any, x: any, opts: any): JabrVector {
    checkOptions(opts, [...PACKED_KEYS, "transa", "trans", "diag"], name);
    opts = opts ?? {};
    const info = packedStorageInfo(P, opts, name);
    const tag = promoteDtype(info.tag, this.vdt(x));
    const storage =
      tag === info.tag
        ? info.storage
        : promotePackedStorage(info.storage, info.tag, tag, info.count);
    const op = parseOp(opts.transa ?? opts.trans, "N");
    const unit = parseDiag(opts.diag, "N") === "U" || info.unit;
    const xv = this.inplaceVec(x, tag, name, "x");
    if (xv.length !== info.n)
      throw new DimensionMismatch(`${name}: x length ${xv.length} != ${info.n}`);
    this.owner._abi.callStatus(
      tag,
      name,
      [
        // Read only: tpmv/tpsv write x alone.
        { kind: "typedArray", tag, count: info.count, dir: "in", value: storage },
        { kind: "size", value: info.n },
        { kind: "int", value: info.upper ? 1 : 0 },
        { kind: "int", value: opCodeFrom(op) },
        { kind: "int", value: unit ? 1 : 0 },
        { kind: "vec", value: xv._vecRef(), dir: "inout" },
      ],
      "i32",
      name,
    );
    return xv;
  }

  spmm(alpha: ScalarValue, P: any, B: any, opts: any = {}): MatrixLike {
    checkOptions(opts, SPMM_KEYS, "spmm");
    opts = opts ?? {};
    const info = packedStorageInfo(P, opts, "spmm");
    const tag = info.tag;
    const Bm = this.mat(B, tag);
    const left = parseSide(opts.side) === "L";
    const rows = left ? info.n : Bm.rows;
    const cols = left ? Bm.cols : info.n;
    const C = this.owner.zeros(rows, cols, { dtype: tag });
    this.spmmInto(C, alpha, P, B, opts);
    return C;
  }

  spmmInto(C: MatrixLike, alpha: ScalarValue, P: any, B: any, opts: any = {}): MatrixLike {
    checkOptions(opts, SPMM_KEYS, "spmmInto");
    opts = opts ?? {};
    const info = packedStorageInfo(P, opts, "spmmInto");
    const tag = info.tag;
    if (!isMatrixLike(C)) throw new InvalidArgument("spmmInto: C must be a dense matrix");
    this.inplaceMat(C, tag, "spmmInto", "C");
    const Bm = this.mat(B, tag);
    const beta = opts.beta ?? 0;
    const left = parseSide(opts.side) === "L";
    const conjA = boolOpt(opts.conj_a, false, "spmmInto: conj_a");
    this.owner._abi.callStatus(
      tag,
      "spmm",
      [
        { kind: "typedArray", tag, count: info.count, value: info.storage },
        { kind: "size", value: info.n },
        { kind: "int", value: info.upper ? 1 : 0 },
        { kind: "int", value: info.herm ? 1 : 0 },
        { kind: "int", value: conjA ? 1 : 0 },
        { kind: "mat", value: plainDenseRef(Bm, "blas") },
        { kind: "mat", value: plainDenseRef(C, "blas", true), dir: "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag },
        { kind: "int", value: left ? 1 : 0 },
      ],
      "i32",
      "spmm",
    );
    return C;
  }

  tpmm(alpha: ScalarValue, P: any, X: any, opts: any = {}): MatrixLike {
    return this._tpmm("tpmm", alpha, P, X, opts);
  }
  tpsm(alpha: ScalarValue, P: any, X: any, opts: any = {}): MatrixLike {
    return this._tpmm("tpsm", alpha, P, X, opts);
  }
  private _tpmm(name: "tpmm" | "tpsm", alpha: ScalarValue, P: any, X: any, opts: any): MatrixLike {
    checkOptions(opts, [...PACKED_KEYS, "side", "diag", "transa", "trans"], name);
    opts = opts ?? {};
    const info = packedStorageInfo(P, opts, name);
    const tag = info.tag;
    const Xm = this.inplaceMat(X, tag, name, "X");
    const left = parseSide(opts.side) === "L";
    const unit = parseDiag(opts.diag, "N") === "U" || info.unit;
    this.owner._abi.callStatus(
      tag,
      name,
      [
        { kind: "typedArray", tag, count: info.count, value: info.storage },
        { kind: "size", value: info.n },
        { kind: "int", value: info.upper ? 1 : 0 },
        { kind: "int", value: opCodeFrom(parseOp(opts.transa ?? opts.trans, "N")) },
        { kind: "int", value: unit ? 1 : 0 },
        { kind: "mat", value: plainDenseRef(Xm, "blas", true), dir: "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "int", value: left ? 1 : 0 },
      ],
      "i32",
      name,
    );
    return Xm;
  }

  gemmt(
    opA: unknown,
    opB: unknown,
    alpha: ScalarValue,
    A: any,
    B: any,
    beta: ScalarValue = 0,
    opts: any = {},
  ): any {
    checkOptions(opts, UPLO_KEYS, "gemmt");
    opts = opts ?? {};
    const Am = applyOp(this.mat(A), parseOp(opA, "N"));
    const Bm = applyOp(this.mat(B), parseOp(opB, "N"));
    const C = this.owner.zeros(Am.rows, Am.rows, { dtype: promoteDtype(Am.dtype, Bm.dtype) });
    this.owner.gemmtInto(C, Am, Bm, {
      alpha,
      beta,
      uplo: uploOf(opts, "gemmt"),
    });
    return C;
  }

  // Level 3 convenience wrappers (delegate to the high-level kernel sugar) --

  gemm(
    opA: unknown,
    opB: unknown,
    A: any,
    B: any,
    alpha: ScalarValue = 1,
    beta: ScalarValue = 0,
  ): any {
    // BLAS gemm has no result C: compute A * B with optional alpha and return it.
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const opa = parseOp(opA, "N");
    const opb = parseOp(opB, "N");
    const Aview = applyOp(Am, opa);
    const Bview = applyOp(Bm, opb);
    const C = this.owner.mul(Aview, Bview, { alpha });
    return C;
  }

  gemvRaw(
    op: unknown,
    alpha: ScalarValue,
    A: any,
    x: any,
    beta: ScalarValue = 0,
    y?: any,
  ): JabrVector {
    return this.gemv(op, alpha, A, x, beta, y);
  }

  symm(
    side: unknown,
    uplo: unknown,
    alpha: ScalarValue,
    A: any,
    B: any,
    beta: ScalarValue = 0,
  ): any {
    const S = parseUplo(uplo, "U") === "U" ? "U" : "L";
    const left = String(side).toUpperCase() !== "R";
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const C = left
      ? this.owner.zeros(Am.rows, Bm.cols, {
          dtype: promoteDtype(Am.dtype, Bm.dtype),
          layout: Bm.layout === 0 ? "row" : "col",
        })
      : this.owner.zeros(Bm.rows, Am.cols, {
          dtype: promoteDtype(Am.dtype, Bm.dtype),
          layout: Bm.layout === 0 ? "row" : "col",
        });
    // A symmetric/Hermitian view is used as is (hemm of a complex symmetric
    // view throws there); a dense operand is read through triangle `uplo`.
    this.owner.symmInto(C, isSymView(A) ? A : Am.symmetric(S), Bm, {
      side: left ? "L" : "R",
      uplo: S,
      alpha,
      beta,
    });
    return C;
  }

  hemm(
    side: unknown,
    uplo: unknown,
    alpha: ScalarValue,
    A: any,
    B: any,
    beta: ScalarValue = 0,
  ): any {
    const S = parseUplo(uplo, "U") === "U" ? "U" : "L";
    const left = String(side).toUpperCase() !== "R";
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const C = left
      ? this.owner.zeros(Am.rows, Bm.cols, {
          dtype: promoteDtype(Am.dtype, Bm.dtype),
          layout: Bm.layout === 0 ? "row" : "col",
        })
      : this.owner.zeros(Bm.rows, Am.cols, {
          dtype: promoteDtype(Am.dtype, Bm.dtype),
          layout: Bm.layout === 0 ? "row" : "col",
        });
    this.owner.hemmInto(C, isSymView(A) ? A : Am.hermitian(S), Bm, {
      side: left ? "L" : "R",
      uplo: S,
      alpha,
      beta,
    });
    return C;
  }

  syrk(uplo: unknown, trans: unknown, alpha: ScalarValue, A: any, beta: ScalarValue = 0): any {
    const Am = this.mat(A);
    const n = opRows(Am, trans);
    const C = this.owner.zeros(n, n, { dtype: Am.dtype, layout: "row" });
    this.owner.syrkInto(C, Am, {
      uplo: parseUplo(uplo, "U") === "U" ? "U" : "L",
      trans: parseOp(trans, "N"),
      alpha,
      beta,
    });
    return C;
  }

  herk(uplo: unknown, trans: unknown, alpha: ScalarValue, A: any, beta: ScalarValue = 0): any {
    const Am = this.mat(A);
    const n = opRows(Am, trans);
    const C = this.owner.zeros(n, n, { dtype: Am.dtype, layout: "row" });
    this.owner.herkInto(C, Am, {
      uplo: parseUplo(uplo, "U") === "U" ? "U" : "L",
      trans: parseOp(trans, "N"),
      alpha,
      beta,
    });
    return C;
  }

  syr2k(
    uplo: unknown,
    trans: unknown,
    alpha: ScalarValue,
    A: any,
    B: any,
    beta: ScalarValue = 0,
  ): any {
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const n = opRows(Am, trans);
    const C = this.owner.zeros(n, n, {
      dtype: promoteDtype(Am.dtype, Bm.dtype),
      layout: "row",
    });
    this.owner.syr2kInto(C, Am, Bm, {
      uplo: parseUplo(uplo, "U") === "U" ? "U" : "L",
      trans: parseOp(trans, "N"),
      alpha,
      beta,
    });
    return C;
  }

  her2k(
    uplo: unknown,
    trans: unknown,
    alpha: ScalarValue,
    A: any,
    B: any,
    beta: ScalarValue = 0,
  ): any {
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const n = opRows(Am, trans);
    const C = this.owner.zeros(n, n, {
      dtype: promoteDtype(Am.dtype, Bm.dtype),
      layout: "row",
    });
    this.owner.her2kInto(C, Am, Bm, {
      uplo: parseUplo(uplo, "U") === "U" ? "U" : "L",
      trans: parseOp(trans, "N"),
      alpha,
      beta,
    });
    return C;
  }

  trmm(
    side: unknown,
    uplo: unknown,
    transa: unknown,
    diag: unknown,
    alpha: ScalarValue,
    A: any,
    B: any,
  ): any {
    const left = String(side).toUpperCase() !== "R";
    // A triangular view keeps its own triangle (a contradicting uplo/diag
    // throws in trmm); a dense operand is viewed through the requested one.
    const Aview =
      isMatrixLike(A) && A._kind() === "tri"
        ? A
        : parseUplo(uplo, "U") === "U"
          ? this.mat(A).upper()
          : this.mat(A).lower();
    return left
      ? this.owner.trmm(Aview, this.mat(B), {
          side: "L",
          uplo: parseUplo(uplo, "U"),
          transa: parseOp(transa, "N"),
          diag: parseDiag(diag, "N"),
          alpha,
        })
      : this.owner.trmm(Aview, this.mat(B), {
          side: "R",
          uplo: parseUplo(uplo, "U"),
          transa: parseOp(transa, "N"),
          diag: parseDiag(diag, "N"),
          alpha,
        });
  }

  trsm(
    side: unknown,
    uplo: unknown,
    transa: unknown,
    diag: unknown,
    alpha: ScalarValue,
    A: any,
    B: any,
  ): any {
    const left = String(side).toUpperCase() !== "R";
    // A triangular view keeps its own triangle (a contradicting uplo/diag
    // throws in trsm); a dense operand is viewed through the requested one.
    const Aview =
      isMatrixLike(A) && A._kind() === "tri"
        ? A
        : parseUplo(uplo, "U") === "U"
          ? this.mat(A).upper()
          : this.mat(A).lower();
    return left
      ? this.owner.trsm(Aview, this.mat(B), {
          side: "L",
          uplo: parseUplo(uplo, "U"),
          transa: parseOp(transa, "N"),
          diag: parseDiag(diag, "N"),
          alpha,
        })
      : this.owner.trsm(Aview, this.mat(B), {
          side: "R",
          uplo: parseUplo(uplo, "U"),
          transa: parseOp(transa, "N"),
          diag: parseDiag(diag, "N"),
          alpha,
        });
  }
}

function isSymView(A: any): boolean {
  return isMatrixLike(A) && A._kind() === "sym";
}

function packedStorageInfo(P: any, opts: any, what: string) {
  if (P && P._kind && String(P._kind()).startsWith("packed") && typeof P.storage === "function") {
    // A packed matrix carries its own order, dtype, triangle and symmetry:
    // buffer-describing options must agree with it rather than be ignored.
    const n = P.n ?? P.rows;
    const own: Record<string, unknown> = {
      n,
      size: n,
      dtype: P.dtype,
      herm: P._herm ?? String(P._kind()) === "packed-herm",
      unit: P.unit ?? false,
    };
    for (const key of Object.keys(own)) {
      if (opts[key] !== undefined && opts[key] !== own[key])
        throw new InvalidArgument(
          `${what}: option ${key}=${String(opts[key])} contradicts the packed matrix (${key}=${String(own[key])})`,
        );
    }
    if (opts.uplo !== undefined || opts.upper !== undefined) {
      const isUpper = P.isUpper ?? true;
      if ((uploOf(opts, what) === "U") !== isUpper)
        throw new InvalidArgument(
          `${what}: option uplo contradicts the packed matrix's ${isUpper ? "upper" : "lower"} triangle`,
        );
    }
    // The span is the fixed packed length, never the current storage length:
    // a shrunk (resized or transferred) buffer must fail before any read.
    const count = packedLength(n);
    const storage = P.storage();
    const needed = count * components(P.dtype);
    if (storage.length < needed)
      throw new JabrError(
        `packed matrix buffer has ${storage.length} components, need ${needed} (was it resized or transferred?)`,
      );
    return {
      tag: P.dtype as Dtype,
      storage,
      n,
      count,
      upper: P.isUpper ?? true,
      herm: P._herm ?? String(P._kind()) === "packed-herm",
      unit: P.unit ?? false,
    };
  }
  // Flat packed buffer with explicit options.
  if (P instanceof Float32Array || P instanceof Float64Array || Array.isArray(P)) {
    const tag: Dtype =
      opts.dtype ??
      (P instanceof Float32Array
        ? "f32"
        : Array.isArray(P) && P.some((v) => typeof v !== "number")
          ? "c64"
          : "f64");
    // A plain array is validated and copied like a PackedMatrix's data, so
    // a non-numeric entry is an error rather than a NaN.
    if (Array.isArray(P)) P = packedDataFromArray(P, tag);
    if (opts.n !== undefined && opts.size !== undefined && opts.n !== opts.size)
      throw new InvalidArgument(`${what}: contradictory n=${opts.n} and size=${opts.size}`);
    const n = opts.n ?? opts.size;
    if (!Number.isInteger(n) || n < 0)
      throw new InvalidArgument("packed BLAS call requires { n } with a flat buffer");
    const count = (n * (n + 1)) / 2;
    // libjabr reads (and may write) count * components values through this
    // buffer, so it must be long enough and of the dtype's element width.
    if (
      (P instanceof Float32Array || P instanceof Float64Array) &&
      P.BYTES_PER_ELEMENT !== typedArrayFor(tag).BYTES_PER_ELEMENT
    ) {
      throw new InvalidArgument(
        `packed buffer is a ${P.constructor.name}, which does not match dtype ${tag}`,
      );
    }
    const needed = count * components(tag);
    if (P.length < needed) {
      throw new DimensionMismatch(
        `packed buffer has ${P.length} values; order ${n} (${tag}) needs ${needed}`,
      );
    }
    return {
      tag,
      storage: P,
      n,
      count,
      upper: uploOf(opts, what) === "U",
      herm: boolOpt(opts.herm, false, `${what}: herm`),
      unit: boolOpt(opts.unit, false, `${what}: unit`),
    };
  }
  throw new InvalidArgument("expected a packed matrix or flat packed buffer");
}

export function createBLAS(owner: JabrInternal): BLAS {
  const blas = new BLAS(owner);
  // Bind methods so `const { dot } = jabr.BLAS` works too.
  for (const key of Object.getOwnPropertyNames(BLAS.prototype)) {
    if (key === "constructor") continue;
    const desc = Object.getOwnPropertyDescriptor(BLAS.prototype, key);
    if (desc && typeof desc.value === "function")
      (blas as any)[key] = (desc.value as Function).bind(blas);
  }
  return blas;
}
