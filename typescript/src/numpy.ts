/** NumPy-style API for the Jabr TS/JS wrapper (`jabr.numpy` / `jabr.np`). */

import {
  type Complex,
  type Dtype,
  type ScalarValue,
  absScalar,
  addScalar,
  components,
  conjValue,
  divScalar,
  isComplex,
  isComplexValue,
  mulScalar,
  negScalar,
  normalizeDiag,
  normalizeUplo,
  promoteDtype,
  readScalarAt,
  realDtype,
  subScalar,
  toComplex,
  unitComplex,
  writeScalarAt,
} from "./types.js";
import {
  DimensionMismatch,
  InvalidArgument,
  JabrError,
  SingularError,
  boolOpt,
  checkOptions,
} from "./errors.js";
import {
  type JabrOwner,
  type MatrixLike,
  JabrMatrix,
  JabrVector,
  allocateMatrix,
  allocateVector,
  copyAsDtypeMatrix,
  copyAsDtypeVector,
  isJabrVector,
  isMatrixLike,
  matrixFromRef,
  materializeMatrixLike,
} from "./matrix.js";

type AnyOperand = MatrixLike | JabrVector;

/** Thread/workspace options shared by every Jabr-backed routine. */
const WS_KEYS = ["threads", "ws", "workspace"] as const;
const withWs = (...keys: string[]): string[] => [...keys, ...WS_KEYS];
type NumpyArray = MatrixLike | JabrVector;

const isTyped = (x: any): boolean =>
  x instanceof Float32Array ||
  x instanceof Float64Array ||
  x instanceof Int32Array ||
  x instanceof Uint32Array ||
  x instanceof Int8Array ||
  x instanceof Uint8Array ||
  x instanceof Uint16Array ||
  x instanceof BigInt64Array ||
  x instanceof BigUint64Array;

function isScalar(x: any): boolean {
  if (typeof x === "number") return true;
  if (x && typeof x === "object" && !Array.isArray(x) && !isTyped(x)) {
    return "re" in x && "im" in x;
  }
  return false;
}

function scalarValue(x: any): ScalarValue {
  if (typeof x === "number") return x;
  if (x && typeof x === "object" && "re" in x && "im" in x) return x as Complex;
  if (Array.isArray(x) && x.length === 2 && typeof x[0] === "number" && typeof x[1] === "number") {
    return { re: x[0], im: x[1] };
  }
  throw new InvalidArgument(`expected a number or complex scalar, got ${String(x)}`);
}

function isVectorLike(owner: any, x: any): boolean {
  if (isJabrVector(x)) return true;
  if (isMatrixLike(x)) return false;
  if (isScalar(x)) return false;
  if (isTyped(x)) return true;
  if (Array.isArray(x)) {
    if (x.length === 0) return true;
    const first = x[0];
    if (typeof first === "number") return true;
    if (first && typeof first === "object" && !Array.isArray(first) && !isTyped(first)) {
      return "re" in first && "im" in first;
    }
    return false;
  }
  return owner._looksLikeVector(x);
}

function isMatrixLikeInput(x: any): boolean {
  if (isMatrixLike(x)) return true;
  if (isJabrVector(x) || isTyped(x) || isScalar(x)) return false;
  if (Array.isArray(x)) {
    if (x.length === 0) return false;
    const first = x[0];
    if (Array.isArray(first) || isTyped(first)) return true;
  }
  return false;
}

function dtypeOfScalar(x: any): Dtype | null {
  if (x && typeof x === "object" && !Array.isArray(x) && "re" in x && "im" in x) return "c64";
  if (Array.isArray(x) && x.length === 2 && typeof x[0] === "number" && typeof x[1] === "number")
    return "c64";
  return null;
}

function scalarAt(owner: any, x: any, dtype: Dtype): any {
  // Add/combine helper that tolerates numbers and complex objects.
  return scalarValue(x);
}

function convertValue(value: any, from: Dtype, to: Dtype): ScalarValue {
  if (isComplex(to) && !isComplex(from)) {
    const v = typeof value === "number" ? value : toComplex(value).re;
    return { re: v, im: 0 };
  }
  if (!isComplex(to) && isComplex(from)) {
    const c = toComplex(value);
    return c.re;
  }
  return value as ScalarValue;
}

function scalarAddTo(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue {
  return addScalar(tag, a, b);
}

function convertScalar(tag: Dtype, value: any): ScalarValue {
  if (isComplex(tag)) {
    const c = toComplex(value);
    return { re: c.re, im: c.im };
  }
  return typeof value === "number" ? value : toComplex(value).re;
}

function rowMajorCopy(owner: any, m: MatrixLike): MatrixLike {
  if (m instanceof JabrMatrix && m.layout === 0) {
    m._jabr = m._jabr ?? owner;
    return m;
  }
  const out = allocateMatrix(0, m.rows, m.cols, m.dtype, owner);
  for (let i = 0; i < m.rows; i++) {
    for (let j = 0; j < m.cols; j++) out.set(i, j, m.get(i, j));
  }
  return out;
}

function asRowMajorCopy(owner: any, m: any): any {
  if (isMatrixLike(m)) return rowMajorCopy(owner, m);
  return m;
}

function toOutput(value: any, owner: any): any {
  if (isMatrixLike(value)) return rowMajorCopy(owner, value);
  if (isJabrVector(value)) {
    value._jabr = value._jabr ?? owner;
    return value;
  }
  return value;
}

function checkShapeArgs(a: any): any {
  return a;
}

export interface NumpyArrayOptions {
  dtype?: Dtype;
  order?: "C" | "F" | "c" | "f" | "row" | "col" | "K" | "A";
  copy?: boolean;
  shape?: number | number[];
  layout?: "row" | "col";
}

export class NumpyLinalgAPI {
  private owner: any;

  constructor(owner: any) {
    this.owner = owner;
  }

  norm(x: any, ord: any = null, axis: number | null = null, keepdims = false): any {
    if (ord && typeof ord === "object" && !Array.isArray(ord)) {
      const o = ord as any;
      checkOptions(o, ["ord", "axis", "keepdims"], "norm");
      const kd = boolOpt(o.keepdims, false, "norm: keepdims");
      return computeNorm(this.owner, x, o.ord ?? null, o.axis ?? null, kd);
    }
    return computeNorm(this.owner, x, ord, axis, boolOpt(keepdims, false, "norm: keepdims"));
  }

  solve(a: any, b: any, opts: any = {}): any {
    checkOptions(opts, withWs("trans", "assume_a", "assumeA", "lower", "check"), "solve");
    opts = opts ?? {};
    const owner = this.owner;
    const op = solveTrans(opts.trans ?? "N");
    // op(A) x = b: solve with a zero-copy transpose/adjoint/conjugate view of
    // A (as Python's solve(trans=...)); the stored triangle read for
    // pos/sym/her flips with the transpose.
    const Araw = this._matrixOperand(a);
    const Am =
      op === "T" ? Araw.transpose() : op === "C" ? Araw.adjoint() : op === "J" ? Araw.conj() : Araw;
    const flip = op === "T" || op === "C";
    const bIsVector = isVectorLike(owner, b) || isJabrVector(b);
    let B: MatrixLike | JabrVector;
    if (bIsVector) B = owner._toVector(b, undefined);
    else B = this._matrixOperand(b);
    const tag = promoteDtype(Am.dtype, (B as any).dtype);
    const A = Am.dtype === tag ? Am : copyAsDtypeMatrix(Am, tag, owner);
    const Bc: any =
      (B as any).dtype === tag
        ? B
        : isJabrVector(B)
          ? copyAsDtypeVector(B, tag, owner)
          : copyAsDtypeMatrix(B as MatrixLike, tag, owner);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`solve requires a square matrix, got ${A.rows}\u00d7${A.cols}`);
    const assume = opts.assume_a ?? opts.assumeA ?? null;
    const check = boolOpt(opts.check, true, "solve: check");
    const lowerOpt = boolOpt(opts.lower, false, "solve: lower");
    const threads = opts.threads;
    const ws = opts.ws ?? opts.workspace;
    let F: any;
    if (
      assume === null ||
      assume === undefined ||
      ["gen", "general", "lu"].includes(String(assume))
    ) {
      F = owner.lu(A, { check, threads, ws });
    } else if (
      ["pos", "spd", "positive", "positive definite", "cholesky"].includes(
        String(assume).toLowerCase(),
      )
    ) {
      const lower = lowerOpt !== flip;
      F = owner.cholesky(A, { uplo: lower ? "L" : "U", check, threads, ws });
    } else if (["sym", "symmetric", "her", "hermitian"].includes(String(assume).toLowerCase())) {
      // "sym" is (complex) symmetric and "her" Hermitian, as in SciPy; a
      // plain matrix would otherwise be factored as Hermitian either way.
      const uplo = lowerOpt !== flip ? "L" : "U";
      const her = String(assume).toLowerCase().startsWith("her");
      const S = her ? A.hermitian(uplo) : A.symmetric(uplo);
      F = owner.ldlt(S, { uplo, check, threads, ws });
    } else {
      throw new InvalidArgument(
        `unsupported assume_a=${String(assume)}; use general, pos/spd, or sym/her`,
      );
    }
    const sol = F.solve(Bc, { threads, ws });
    if (bIsVector) return sol;
    return rowMajorCopy(owner, sol);
  }

  inv(a: any, opts: any = {}): MatrixLike {
    checkOptions(opts, withWs("check", "dtype"), "inv");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`inv requires a square matrix, got ${A.rows}\u00d7${A.cols}`);
    // An explicit dtype is the working dtype (as Python's inv(dtype=...)); a
    // complex -> real request with nonzero imaginary parts throws.
    const tag = (opts.dtype ?? A.dtype) as Dtype;
    const M = A.dtype === tag ? A : copyAsDtypeMatrix(A, tag, owner);
    const I = owner.eye(M.rows, { dtype: tag });
    const F = owner.lu(M, {
      check: boolOpt(opts.check, true, "inv: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    const sol = F.solve(I, { threads: opts.threads, ws: opts.ws ?? opts.workspace });
    return rowMajorCopy(owner, sol);
  }

  det(a: any, opts: any = {}): any {
    checkOptions(opts, withWs("check"), "det");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`det requires a square matrix, got ${A.rows}\u00d7${A.cols}`);
    return owner
      .lu(A, {
        check: boolOpt(opts.check, false, "det: check"),
        threads: opts.threads,
        ws: opts.ws ?? opts.workspace,
      })
      .det();
  }

  slogdet(a: any, opts: any = {}): [any, number] {
    checkOptions(opts, withWs("check"), "slogdet");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`slogdet requires a square matrix, got ${A.rows}\u00d7${A.cols}`);
    // check: true raises SingularError on an exactly singular matrix, as in Python.
    const F = owner.lu(A, {
      check: boolOpt(opts.check, false, "slogdet: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    const n = A.rows;
    const tag = A.dtype;
    let logabs = 0;
    let zero = false;
    let nan = false;
    let sign: ScalarValue = isComplex(tag) ? { re: 1, im: 0 } : 1;
    for (let i = 0; i < n; i++) {
      const v = F.factors.get(i, i);
      // Any NaN component counts: |Inf+NaN i| is +Inf, so the NaN would not
      // reach logabs.
      const c = toComplex(v);
      if (Number.isNaN(c.re) || Number.isNaN(c.im)) nan = true;
      const aVal = absScalar(tag, v);
      if (aVal === 0) {
        zero = true;
      } else {
        logabs += Math.log(aVal);
        const z = toComplex(v);
        sign = mulScalar(tag, sign, unitComplex(z) as any);
      }
    }
    const p = F.p;
    let parity = 0;
    for (let i = 0; i < p.length; i++) {
      for (let j = i + 1; j < p.length; j++) if (p[i] > p[j]) parity ^= 1;
    }
    if (parity) sign = negScalar(tag, sign);
    // A NaN pivot makes the result undefined even when another pivot is zero.
    // A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
    if (nan || Number.isNaN(logabs) || (zero && logabs === Infinity))
      return [isComplex(tag) ? { re: NaN, im: NaN } : NaN, NaN];
    if (zero) return [isComplex(tag) ? { re: 0, im: 0 } : 0, -Infinity];
    return [isComplex(tag) ? sign : Number((sign as any).re ?? sign), logabs];
  }

  cholesky(a: any, opts: any = {}): MatrixLike {
    checkOptions(opts, withWs("upper", "lower", "uplo", "check"), "cholesky");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(
        `cholesky requires a square matrix, got ${A.rows}\u00d7${A.cols}`,
      );
    // `upper` is NumPy 2's spelling, `lower` SciPy's; contradictory values raise.
    const upperOpt = boolOption(opts.upper, undefined as any, "cholesky: upper");
    const lowerOpt = boolOption(opts.lower, undefined as any, "cholesky: lower");
    if (upperOpt !== undefined && lowerOpt !== undefined && upperOpt === lowerOpt)
      throw new InvalidArgument(`cholesky: contradictory lower=${lowerOpt} and upper=${upperOpt}`);
    const lower = upperOpt !== undefined ? !upperOpt : (lowerOpt ?? true);
    const uplo = opts.uplo ?? "U";
    const F = owner.cholesky(A, {
      uplo,
      check: boolOpt(opts.check, true, "cholesky: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    const out = lower ? F.L.copy() : F.U.copy();
    return rowMajorCopy(owner, out);
  }

  qr(a: any, opts: any = {}): any {
    // NumPy's positional mode string (`qr(a, "complete")`) is accepted too.
    if (typeof opts === "string") opts = { mode: opts };
    checkOptions(opts, withWs("mode", "pivot"), "qr");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const mode = opts.mode ?? "reduced";
    if (!["reduced", "complete", "r"].includes(mode)) {
      throw new InvalidArgument("qr mode must be 'reduced', 'complete' or 'r'");
    }
    const pivot = boolOpt(opts.pivot, false, "qr: pivot");
    const full = mode === "complete";
    const F = owner.qr(A, { pivot, full, threads: opts.threads, ws: opts.ws ?? opts.workspace });
    const m = A.rows;
    const n = A.cols;
    if (mode === "r") {
      let R = rowMajorCopy(owner, F.R);
      if (full && m > n) {
        const pad = allocateMatrix(0, m, n, A.dtype, owner);
        for (let i = 0; i < n; i++)
          for (let j = 0; j < n; j++) pad.set(i, j, (R as MatrixLike).get(i, j));
        R = pad;
      }
      return pivot ? [R, F.p] : R;
    }
    const Q = rowMajorCopy(owner, F.Q);
    let R = rowMajorCopy(owner, F.R);
    if (full && m > n) {
      const pad = allocateMatrix(0, m, n, A.dtype, owner);
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) pad.set(i, j, (R as MatrixLike).get(i, j));
      R = pad;
    }
    return pivot ? [Q, R, F.p] : [Q, R];
  }

  lu(a: any, opts: any = {}): [MatrixLike, MatrixLike, MatrixLike] {
    checkOptions(opts, withWs("check"), "lu");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.lu(A, {
      check: boolOpt(opts.check, true, "lu: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    const m = A.rows;
    const n = A.cols;
    const P = allocateMatrix(0, m, m, A.dtype, owner);
    for (let j = 0; j < m; j++) P.set(F.p[j], j, isComplex(A.dtype) ? { re: 1, im: 0 } : 1);
    const L = rowMajorCopy(owner, F.L.copy());
    const U = rowMajorCopy(owner, F.U.copy());
    return [P, L, U];
  }

  lq(a: any, opts: any = {}): [MatrixLike, MatrixLike] {
    checkOptions(opts, WS_KEYS, "lq");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.lq(A, { threads: opts.threads, ws: opts.ws ?? opts.workspace });
    return [rowMajorCopy(owner, F.L.copy()), rowMajorCopy(owner, F.Q.copy())];
  }

  ldlt(a: any, opts: any = {}): [MatrixLike, MatrixLike, number[]] {
    checkOptions(opts, withWs("uplo", "lower", "pivot", "check"), "ldlt");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const lowerOpt = boolOpt(opts.lower, undefined, "ldlt: lower");
    if (opts.uplo !== undefined && lowerOpt !== undefined) {
      const fromUplo = normalizeUplo(opts.uplo) === "L";
      if (fromUplo !== lowerOpt)
        throw new InvalidArgument(
          `ldlt: contradictory uplo=${String(opts.uplo)} and lower=${String(lowerOpt)}`,
        );
    }
    const uplo = opts.uplo ?? (lowerOpt ? "L" : "U");
    const F = owner.ldlt(A, {
      uplo,
      pivot: opts.pivot ?? true,
      check: boolOpt(opts.check, true, "ldlt: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    const L = rowMajorCopy(owner, F.L.copy());
    const D = rowMajorCopy(owner, F.D.copy());
    return [L, D, F.p];
  }

  ldl(a: any, opts: any = {}): [MatrixLike, MatrixLike, number[]] {
    return this.ldlt(a, opts);
  }

  solve_triangular(a: any, b: any, opts: any = {}): any {
    checkOptions(
      opts,
      withWs("lower", "trans", "transa", "unit_diagonal", "unitDiagonal", "diag"),
      "solve_triangular",
    );
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(
        `solve_triangular requires a square matrix, got ${A.rows}\u00d7${A.cols}`,
      );
    const lowerOpt = boolOpt(opts.lower, undefined, "solve_triangular: lower");
    const lower = lowerOpt ?? false;
    // A triangular view carries its own triangle and unit flag: only explicit
    // options are forwarded (trsm throws on a contradiction), and it is never
    // densified for a dtype change (that would lose which triangle it is).
    const isTriView = A._kind() === "tri";
    // SciPy's trans is "N"/"T"/"C" or 0/1/2.
    const trans = triangularTrans(opts.trans ?? opts.transa ?? "N");
    const unitFlag = opts.unit_diagonal ?? opts.unitDiagonal;
    const unitOpt = boolOpt(unitFlag, undefined, "solve_triangular: unit_diagonal");
    const diagOpt = opts.diag === undefined ? undefined : normalizeDiag(opts.diag) === "U";
    if (unitOpt !== undefined && diagOpt !== undefined && unitOpt !== diagOpt)
      throw new InvalidArgument(
        `solve_triangular: contradictory unit_diagonal=${unitOpt} and diag=${String(opts.diag)}`,
      );
    const unit = unitOpt ?? diagOpt ?? false;
    const bIsVector = isVectorLike(owner, b) || isJabrVector(b);
    let Bm: MatrixLike;
    if (bIsVector) {
      const bv = owner._toVector(b, undefined);
      const col = allocateMatrix(0, bv.length, 1, bv.dtype, owner);
      for (let i = 0; i < bv.length; i++) col.set(i, 0, bv.get(i));
      Bm = col;
    } else {
      Bm = this._matrixOperand(b);
    }
    const tag = promoteDtype(A.dtype, Bm.dtype);
    const Am = A.dtype === tag || isTriView ? A : copyAsDtypeMatrix(A, tag, owner);
    const Bc = Bm.dtype === tag ? Bm : copyAsDtypeMatrix(Bm, tag, owner);
    const result = owner.trsm(Am, Bc, {
      side: "L",
      uplo: isTriView && lowerOpt === undefined ? undefined : lower ? "L" : "U",
      transa: trans,
      diag:
        isTriView && unitOpt === undefined && diagOpt === undefined ? undefined : unit ? "U" : "N",
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    if (bIsVector) {
      const v = allocateVector(A.rows, tag, owner);
      for (let i = 0; i < v.length; i++) v.set(i, result.get(i, 0));
      return v;
    }
    return rowMajorCopy(owner, result);
  }

  lu_factor(a: any, opts: any = {}): [MatrixLike, number[]] {
    checkOptions(opts, withWs("check"), "lu_factor");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.lu(A, {
      check: boolOpt(opts.check, true, "lu_factor: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    return [rowMajorCopy(owner, F.factors.copy()), F.ipiv.slice()];
  }

  lu_solve(luAndPiv: any, b: any, opts: any = {}): any {
    checkOptions(opts, withWs("trans", "transa"), "lu_solve");
    opts = opts ?? {};
    const owner = this.owner;
    const luArr = Array.isArray(luAndPiv) ? luAndPiv[0] : (luAndPiv.lu ?? luAndPiv.factors);
    const piv = Array.isArray(luAndPiv) ? luAndPiv[1] : (luAndPiv.piv ?? luAndPiv.ipiv);
    const LU = this._matrixOperand(luArr);
    if (LU.rows !== LU.cols)
      throw new DimensionMismatch("lu_solve requires a square compact LU matrix");
    const n = LU.rows;
    const k = Math.min(n, LU.cols);
    const bIsVector = isVectorLike(owner, b) || isJabrVector(b);
    const tag = LU.dtype;
    let X: MatrixLike;
    if (bIsVector) {
      const bv = owner._toVector(b, tag);
      if (bv.length !== n) throw new DimensionMismatch(`lu_solve: rhs length ${bv.length} != ${n}`);
      const col = allocateMatrix(0, n, 1, tag, owner);
      for (let i = 0; i < n; i++) col.set(i, 0, bv.get(i));
      X = col;
    } else {
      const Bm = this._matrixOperand(b);
      if (Bm.rows !== n) throw new DimensionMismatch(`lu_solve: rhs rows ${Bm.rows} != ${n}`);
      X = Bm.dtype === tag ? Bm.copy() : copyAsDtypeMatrix(Bm, tag, owner);
    }
    const trans = luSolveTrans(opts.trans ?? opts.transa ?? "N");
    const pivots = luSolvePivots(piv, k, n);
    const ws = owner._workspaceHandle(
      tag,
      owner._resolveThreads(opts.threads),
      opts.ws ?? opts.workspace,
    );
    const threads = owner._resolveThreads(opts.threads);
    const xref = X._denseInfo ? X._denseInfo().ref : (X as any)._denseInfo().ref;
    if (trans === 0) {
      for (let i = 0; i < k; i++) {
        const p = pivots[i];
        if (p !== i) {
          for (let j = 0; j < X.cols; j++) {
            const a = X.get(i, j);
            X.set(i, j, X.get(p, j));
            X.set(p, j, a);
          }
        }
      }
      factorTrsm(owner, tag, ws, LU, false, 0, true, xref, threads);
      factorTrsm(owner, tag, ws, LU, true, 0, false, xref, threads);
    } else {
      factorTrsm(owner, tag, ws, LU, true, trans, false, xref, threads);
      factorTrsm(owner, tag, ws, LU, false, trans, true, xref, threads);
      const p = Array.from({ length: n }, (_, i) => i);
      for (let i = 0; i < k; i++) {
        const q = pivots[i];
        const t = p[i];
        p[i] = p[q];
        p[q] = t;
      }
      const out = allocateMatrix(0, n, X.cols, tag, owner);
      for (let i = 0; i < n; i++) for (let j = 0; j < X.cols; j++) out.set(p[i], j, X.get(i, j));
      X = out;
    }
    if (bIsVector) {
      const v = allocateVector(n, tag, owner);
      for (let i = 0; i < n; i++) v.set(i, X.get(i, 0));
      return v;
    }
    return rowMajorCopy(owner, X);
  }

  cho_factor(a: any, opts: any = {}): [MatrixLike, boolean] {
    checkOptions(opts, withWs("lower", "check"), "cho_factor");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    // SciPy reads (and returns the factor in) the `lower` triangle.
    const lower = boolOpt(opts.lower, false, "cho_factor: lower");
    const uplo = lower ? "L" : "U";
    const F = owner.cholesky(A, {
      uplo,
      check: boolOpt(opts.check, true, "cho_factor: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    const c = lower ? F.L.copy() : F.U.copy();
    return [rowMajorCopy(owner, c), lower];
  }

  cho_solve(choAndLower: any, b: any, opts: any = {}): any {
    checkOptions(opts, WS_KEYS, "cho_solve");
    opts = opts ?? {};
    const owner = this.owner;
    const cArr = Array.isArray(choAndLower)
      ? choAndLower[0]
      : (choAndLower.c ?? choAndLower.factor);
    const lower = Array.isArray(choAndLower) ? Boolean(choAndLower[1]) : Boolean(choAndLower.lower);
    const C = this._matrixOperand(cArr);
    if (C.rows !== C.cols) throw new DimensionMismatch("cho_solve requires a square factor matrix");
    const tag = C.dtype;
    const n = C.rows;
    const bIsVector = isVectorLike(owner, b) || isJabrVector(b);
    let X: MatrixLike;
    if (bIsVector) {
      const bv = owner._toVector(b, tag);
      if (bv.length !== n)
        throw new DimensionMismatch(`cho_solve: rhs length ${bv.length} != ${n}`);
      const col = allocateMatrix(0, n, 1, tag, owner);
      for (let i = 0; i < n; i++) col.set(i, 0, bv.get(i));
      X = col;
    } else {
      const Bm = this._matrixOperand(b);
      if (Bm.rows !== n) throw new DimensionMismatch(`cho_solve: rhs rows ${Bm.rows} != ${n}`);
      X = Bm.dtype === tag ? Bm.copy() : copyAsDtypeMatrix(Bm, tag, owner);
    }
    const threads = owner._resolveThreads(opts.threads);
    const ws = owner._workspaceHandle(tag, threads, opts.ws ?? opts.workspace);
    const xref = X._denseInfo().ref;
    if (lower) {
      factorTrsm(owner, tag, ws, C, false, 0, false, xref, threads);
      factorTrsm(owner, tag, ws, C, false, 3, false, xref, threads);
    } else {
      factorTrsm(owner, tag, ws, C, true, 3, false, xref, threads);
      factorTrsm(owner, tag, ws, C, true, 0, false, xref, threads);
    }
    if (bIsVector) {
      const v = allocateVector(n, tag, owner);
      for (let i = 0; i < n; i++) v.set(i, X.get(i, 0));
      return v;
    }
    return rowMajorCopy(owner, X);
  }

  /** Numerical rank; `tol` may be passed positionally or as `{ tol }` (numpy.linalg.matrix_rank). */
  matrix_rank(a: any, opts: any = {}): number {
    opts = numberOrOptions(opts, "tol", "matrix_rank");
    checkOptions(opts, withWs("tol"), "matrix_rank");
    if (Number.isNaN(opts.tol)) throw new InvalidArgument("matrix_rank: tol is NaN");
    const A = this._matrixOperand(a);
    const s = this.owner.svdvals(A, { threads: opts.threads, ws: opts.ws ?? opts.workspace });
    if (s.length === 0) return 0;
    const tol = opts.tol ?? Math.max(A.rows, A.cols) * epsOf(A.dtype) * s[0];
    let rank = 0;
    for (const v of s) if (v > tol) rank++;
    return rank;
  }

  /** General eigenpairs `[w, v]` (complex, also for real input), like `numpy.linalg.eig`. */
  eig(a: any, opts: any = {}): [JabrVector, MatrixLike] {
    checkOptions(opts, WS_KEYS, "eig");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.eigen(A, {
      hermitian: false,
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    return [valuesVector(owner, F.values, F.vectors.dtype), rowMajorCopy(owner, F.vectors)];
  }

  /** General eigenvalues (complex), like `numpy.linalg.eigvals`. */
  eigvals(a: any, opts: any = {}): JabrVector {
    checkOptions(opts, WS_KEYS, "eigvals");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const vals = owner.eigvals(A, {
      hermitian: false,
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    return valuesVector(owner, vals, complexOf(A.dtype));
  }

  /** Symmetric/Hermitian eigenpairs `[w, v]` from the `UPLO` triangle (default `"L"`). */
  eigh(a: any, opts: any = {}): [JabrVector, MatrixLike] {
    if (typeof opts === "string") opts = { UPLO: opts };
    checkOptions(opts, withWs("UPLO", "uplo"), "eigh");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.eigen(A, {
      hermitian: true,
      uplo: opts.UPLO ?? opts.uplo ?? "L",
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    return [valuesVector(owner, F.values, realDtype(A.dtype)), rowMajorCopy(owner, F.vectors)];
  }

  /** Real ascending eigenvalues of a symmetric/Hermitian matrix. */
  eigvalsh(a: any, opts: any = {}): JabrVector {
    if (typeof opts === "string") opts = { UPLO: opts };
    checkOptions(opts, withWs("UPLO", "uplo"), "eigvalsh");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const vals = owner.eigvals(A, {
      hermitian: true,
      uplo: opts.UPLO ?? opts.uplo ?? "L",
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace,
    });
    return valuesVector(owner, vals, realDtype(A.dtype));
  }

  /**
   * Singular value decomposition like `numpy.linalg.svd`: `[U, S, Vh]`
   * (`full_matrices: false` for thin factors), or `S` with `compute_uv: false`.
   */
  svd(a: any, opts: any = {}): any {
    checkOptions(opts, withWs("full_matrices", "compute_uv"), "svd");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const common = { threads: opts.threads, ws: opts.ws ?? opts.workspace };
    const computeUv = boolOption(opts.compute_uv, true, "svd: compute_uv");
    const fullMatrices = boolOption(opts.full_matrices, true, "svd: full_matrices");
    if (!computeUv) {
      return valuesVector(owner, owner.svdvals(A, common), realDtype(A.dtype));
    }
    const F = owner.svd(A, { ...common, full: fullMatrices });
    return [
      rowMajorCopy(owner, F.U),
      valuesVector(owner, F.S, realDtype(A.dtype)),
      rowMajorCopy(owner, F.Vt),
    ];
  }

  /** Singular values, descending. */
  svdvals(a: any, opts: any = {}): JabrVector {
    checkOptions(opts, WS_KEYS, "svdvals");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const s = owner.svdvals(A, { threads: opts.threads, ws: opts.ws ?? opts.workspace });
    return valuesVector(owner, s, realDtype(A.dtype));
  }

  /** Condition number: singular value ratio for `p` 2/-2 (default), else `norm(a) * norm(inv(a))`. */
  cond(a: any, p: any = null): number {
    if (p !== null && typeof p === "object" && !Array.isArray(p)) {
      checkOptions(p, ["p"], "cond");
      p = p.p ?? null;
    }
    const owner = this.owner;
    const A = this._matrixOperand(a);
    // As numpy.linalg.cond, for every p (not only the spectral ones).
    if (A.rows === 0 || A.cols === 0) throw new InvalidArgument("cond of an empty matrix");
    if (p === null || p === undefined || p === 2 || p === -2) {
      const s: number[] = owner.svdvals(A);
      if (s.length === 0) throw new InvalidArgument("cond of an empty matrix");
      const r = p === -2 ? s[s.length - 1] / s[0] : s[0] / s[s.length - 1];
      // 0/0 (all-zero input) is singular: +Infinity, as in numpy.linalg.cond.
      return Number.isNaN(r) && !s.some(Number.isNaN) ? Infinity : r;
    }
    let inv: MatrixLike;
    try {
      inv = this.inv(A);
    } catch (err) {
      if (err instanceof SingularError) return Infinity;
      throw err;
    }
    return Number(owner.norm(A, p)) * Number(owner.norm(inv, p));
  }

  /** Moore-Penrose pseudo-inverse from Jabr's SVD (NumPy's default `rcond` = 1e-15). */
  pinv(a: any, opts: any = {}): MatrixLike {
    opts = numberOrOptions(opts, "rcond", "pinv");
    checkOptions(opts, withWs("rcond"), "pinv");
    if (Number.isNaN(opts.rcond)) throw new InvalidArgument("pinv: rcond is NaN");
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.svd(A, { full: false, threads: opts.threads, ws: opts.ws ?? opts.workspace });
    const s: number[] = F.S;
    const rcond = opts.rcond ?? 1e-15;
    const cutoff = rcond * (s.length ? s[0] : 0);
    const V = F.V;
    const k = s.length;
    for (let j = 0; j < k; j++) {
      const inv = s[j] > cutoff ? 1 / s[j] : 0;
      for (let i = 0; i < V.rows; i++) V.set(i, j, mulScalar(A.dtype, V.get(i, j), inv));
    }
    return rowMajorCopy(owner, owner.gemm(V, F.U.adjoint()));
  }

  private _matrixOperand(x: any): MatrixLike {
    const owner = this.owner;
    if (isJabrVector(x)) throw new InvalidArgument("expected a 2-D matrix, got a vector");
    if (isMatrixLike(x)) return x;
    if (isVectorLike(owner, x) || isScalar(x)) throw new InvalidArgument("expected a 2-D matrix");
    return owner._toMatrix(x, undefined);
  }
}

export class NumpyAPI {
  readonly linalg: NumpyLinalgAPI;
  private owner: any;

  constructor(owner: any) {
    this.owner = owner;
    this.linalg = new NumpyLinalgAPI(owner);
    bindAll(this, NumpyAPI);
    bindAll(this.linalg, NumpyLinalgAPI);
  }

  // Array creation ---------------------------------------------------------

  array(obj: any, opts: NumpyArrayOptions = {}): NumpyArray {
    return this._makeArray(obj, arrayOptions(opts, ARRAY_KEYS, "array"), true);
  }

  asarray(obj: any, opts: NumpyArrayOptions = {}): NumpyArray {
    return this._makeArray(obj, arrayOptions(opts, ARRAY_KEYS, "asarray"), false);
  }

  zeros(shape: any, optionsOrCols?: any, maybeOptions?: any): NumpyArray {
    const { shape: dims, opts } = parseShapeAndOptions(shape, optionsOrCols, maybeOptions, "zeros");
    return this._allocShape(dims, opts.dtype ?? "f64", opts.order ?? opts.layout, 0);
  }

  ones(shape: any, optionsOrCols?: any, maybeOptions?: any): NumpyArray {
    const { shape: dims, opts } = parseShapeAndOptions(shape, optionsOrCols, maybeOptions, "ones");
    return this._allocShape(dims, opts.dtype ?? "f64", opts.order ?? opts.layout, 1);
  }

  empty(shape: any, optionsOrCols?: any, maybeOptions?: any): NumpyArray {
    const { shape: dims, opts } = parseShapeAndOptions(shape, optionsOrCols, maybeOptions, "empty");
    return this._allocShape(dims, opts.dtype ?? "f64", opts.order ?? opts.layout, 0);
  }

  full(shape: any, fillValue: any, opts: NumpyArrayOptions = {}): NumpyArray {
    opts = arrayOptions(opts, SHAPE_KEYS, "full");
    const dims = normalizeShapeArg(shape);
    return this._allocShape(
      dims,
      opts.dtype ?? inferScalarDtype(fillValue) ?? "f64",
      opts.order ?? opts.layout,
      fillValue,
    );
  }

  zeros_like(a: any, opts: NumpyArrayOptions = {}): NumpyArray {
    opts = arrayOptions(opts, LIKE_KEYS, "zeros_like");
    const shape = this._shapeOf(a);
    return this.zeros(shape, { dtype: opts.dtype ?? this._dtypeOf(a), order: opts.order });
  }

  ones_like(a: any, opts: NumpyArrayOptions = {}): NumpyArray {
    opts = arrayOptions(opts, LIKE_KEYS, "ones_like");
    const shape = this._shapeOf(a);
    return this.ones(shape, { dtype: opts.dtype ?? this._dtypeOf(a), order: opts.order });
  }

  empty_like(a: any, opts: NumpyArrayOptions = {}): NumpyArray {
    opts = arrayOptions(opts, LIKE_KEYS, "empty_like");
    const shape = this._shapeOf(a);
    return this.empty(shape, { dtype: opts.dtype ?? this._dtypeOf(a), order: opts.order });
  }

  full_like(a: any, fillValue: any, opts: NumpyArrayOptions = {}): NumpyArray {
    opts = arrayOptions(opts, LIKE_KEYS, "full_like");
    const shape = this._shapeOf(a);
    return this.full(shape, fillValue, {
      dtype: opts.dtype ?? this._dtypeOf(a),
      order: opts.order,
    });
  }

  eye(n: number, mOrOpts?: any, kOrOpts?: any, maybeOpts?: any): MatrixLike {
    let m = n;
    let k = 0;
    let opts: NumpyArrayOptions = {};
    if (typeof mOrOpts === "number") {
      m = mOrOpts;
      if (typeof kOrOpts === "number") {
        k = kOrOpts;
        opts = maybeOpts ?? {};
      } else if (kOrOpts && typeof kOrOpts === "object") {
        opts = kOrOpts;
      }
    } else if (mOrOpts && typeof mOrOpts === "object") {
      opts = mOrOpts;
    } else if (mOrOpts !== undefined && mOrOpts !== null) {
      throw new InvalidArgument(`eye: expected a column count or options, got ${String(mOrOpts)}`);
    }
    opts = arrayOptions(opts, SHAPE_KEYS, "eye");
    const dtype = opts.dtype ?? "f64";
    const layout = isColOrder(opts.order ?? opts.layout) ? 1 : 0;
    const out = allocateMatrix(layout, n, m, dtype, this.owner);
    const one = isComplex(dtype) ? { re: 1, im: 0 } : 1;
    for (let i = 0; i < n; i++) {
      const j = i + k;
      if (j >= 0 && j < m) out.set(i, j, one);
    }
    return out;
  }

  identity(n: number, opts: NumpyArrayOptions = {}): MatrixLike {
    return this.eye(n, opts);
  }

  arange(
    start: number,
    stopOrOpts?: number | NumpyArrayOptions,
    stepOrOpts: number | NumpyArrayOptions = 1,
    maybeOpts?: NumpyArrayOptions,
  ): JabrVector {
    let stop: number;
    let step: number;
    let opts: NumpyArrayOptions = {};
    if (typeof stopOrOpts === "number") {
      stop = stopOrOpts;
      if (typeof stepOrOpts === "number") {
        step = stepOrOpts;
        opts = maybeOpts ?? {};
      } else {
        step = 1;
        opts = stepOrOpts ?? {};
      }
    } else {
      stop = start;
      start = 0;
      step = 1;
      opts = stopOrOpts ?? {};
    }
    checkOptions(opts, ["dtype"], "arange");
    if (step === 0) throw new InvalidArgument("arange step cannot be zero");
    const values: number[] = [];
    if (step > 0) for (let x = start; x < stop; x += step) values.push(x);
    else for (let x = start; x > stop; x += step) values.push(x);
    return this.owner.vector(values, { dtype: opts.dtype ?? "f64" });
  }

  linspace(start: number, stop: number, num = 50, opts: NumpyArrayOptions = {}): JabrVector {
    if (!Number.isInteger(num) || num < 0)
      throw new InvalidArgument("linspace num must be a non-negative integer");
    checkOptions(opts, ["dtype"], "linspace");
    const values: number[] = [];
    if (num === 1) values.push(start);
    else if (num > 1) {
      const step = (stop - start) / (num - 1);
      for (let i = 0; i < num; i++) values.push(start + i * step);
    }
    return this.owner.vector(values, { dtype: opts.dtype ?? "f64" });
  }

  // Linear algebra / array operations --------------------------------------

  matmul(a: any, b: any, outOrOpts?: any): any {
    const owner = this.owner;
    let out: any = undefined;
    let opts: any = {};
    if (isJabrVector(outOrOpts) || isMatrixLike(outOrOpts)) {
      out = outOrOpts;
    } else if (outOrOpts && typeof outOrOpts === "object") {
      checkOptions(outOrOpts, withWs("out", "alpha", "beta"), "matmul");
      opts = outOrOpts;
      out = opts.out;
    } else if (outOrOpts !== undefined && outOrOpts !== null) {
      throw new InvalidArgument(
        `matmul: expected an out array or options, got ${String(outOrOpts)}`,
      );
    }
    const alphaIn = opts.alpha ?? 1;
    const betaIn = opts.beta ?? 0;
    const aVec = isVectorLike(owner, a);
    const bVec = isVectorLike(owner, b);
    const aa: AnyOperand = aVec ? owner._toVector(a, undefined) : this._asMatrix(a);
    const bb: AnyOperand = bVec ? owner._toVector(b, undefined) : this._asMatrix(b);
    let tag = promoteDtype(aa.dtype, bb.dtype);
    if ((dtypeOfScalar(alphaIn) === "c64" || dtypeOfScalar(betaIn) === "c64") && !isComplex(tag)) {
      tag = tag === "f32" ? "c32" : "c64";
    }
    const alpha = convertScalar(tag, alphaIn);
    const beta = convertScalar(tag, betaIn);
    const A: any =
      aa.dtype === tag
        ? aa
        : isJabrVector(aa)
          ? copyAsDtypeVector(aa, tag, owner)
          : copyAsDtypeMatrix(aa, tag, owner);
    const B: any =
      bb.dtype === tag
        ? bb
        : isJabrVector(bb)
          ? copyAsDtypeVector(bb, tag, owner)
          : copyAsDtypeMatrix(bb, tag, owner);
    const threads = opts.threads;
    const ws = opts.ws ?? opts.workspace;

    let result: any;
    if (isJabrVector(A) && isJabrVector(B)) {
      if (A.length !== B.length) {
        throw new DimensionMismatch(`matmul dimension mismatch: (${A.length},) @ (${B.length},)`);
      }
      let value = owner.BLAS.dotu(A, B);
      value = mulScalar(tag, value, alpha);
      if (out !== undefined) {
        if (out && typeof out === "object" && "value" in out) {
          out.value = value;
          return out;
        }
        throw new InvalidArgument(
          "matmul of two 1-D arrays returns a scalar; scalar out is not supported",
        );
      }
      return value;
    }
    if (isJabrVector(A) && isMatrixLike(B)) {
      if (A.length !== B.rows) {
        throw new DimensionMismatch(
          `matmul dimension mismatch: (${A.length},) @ (${B.rows},${B.cols})`,
        );
      }
      if (out !== undefined)
        return owner.BLAS.gemv("T", alpha, B, A, beta, this._vecOut(out, tag, B.cols));
      return owner.BLAS.gemv("T", alpha, B, A);
    }
    if (isMatrixLike(A) && isJabrVector(B)) {
      if (A.cols !== B.length) {
        throw new DimensionMismatch(
          `matmul dimension mismatch: (${A.rows},${A.cols}) @ (${B.length},)`,
        );
      }
      if (out !== undefined)
        return owner.BLAS.gemv("N", alpha, A, B, beta, this._vecOut(out, tag, A.rows));
      return owner.BLAS.gemv("N", alpha, A, B);
    }
    if (isMatrixLike(A) && isMatrixLike(B)) {
      if (A.cols !== B.rows) {
        throw new DimensionMismatch(
          `matmul dimension mismatch: (${A.rows},${A.cols}) @ (${B.rows},${B.cols})`,
        );
      }
      if (out !== undefined) {
        // out is written directly by GEMM: exact dtype, describable layout.
        if (!isMatrixLike(out))
          throw new InvalidArgument(`out must be a matrix of shape (${A.rows},${B.cols})`);
        requireOutDtype(out.dtype, tag);
        return owner.mulInto(out, A, B, alpha, beta, { threads, ws });
      }
      result = owner.mul(A, B, { alpha, threads, ws });
      return rowMajorCopy(owner, result);
    }
    throw new InvalidArgument("matmul: unsupported operand shapes");
  }

  dot(a: any, b: any, out?: any): any {
    const owner = this.owner;
    const av = isVectorLike(owner, a);
    const bv = isVectorLike(owner, b);
    if (av && bv) {
      const A = owner._toVector(a, undefined);
      const B = owner._toVector(b, undefined);
      const tag = promoteDtype(A.dtype, B.dtype);
      const Ax = A.dtype === tag ? A : copyAsDtypeVector(A, tag, owner);
      const Bx = B.dtype === tag ? B : copyAsDtypeVector(B, tag, owner);
      if (Ax.length !== Bx.length)
        throw new DimensionMismatch(`dot dimension mismatch: ${Ax.length} vs ${Bx.length}`);
      const value = owner.BLAS.dotu(Ax, Bx);
      if (out !== undefined)
        throw new InvalidArgument(
          "dot of two vectors returns a scalar; scalar out is not supported",
        );
      return value;
    }
    return this.matmul(a, b, out);
  }

  vdot(a: any, b: any, out?: any): any {
    const owner = this.owner;
    const A = this._flattenVector(a);
    const B = this._flattenVector(b);
    if (A.length !== B.length)
      throw new DimensionMismatch(`vdot dimension mismatch: ${A.length} vs ${B.length}`);
    const tag = promoteDtype(A.dtype, B.dtype);
    const Ax = A.dtype === tag ? A : copyAsDtypeVector(A, tag, owner);
    const Bx = B.dtype === tag ? B : copyAsDtypeVector(B, tag, owner);
    const value = owner.BLAS.dotc(Ax, Bx);
    if (out !== undefined)
      throw new InvalidArgument("vdot returns a scalar; scalar out is not supported");
    return value;
  }

  inner(a: any, b: any): any {
    const owner = this.owner;
    const av = isVectorLike(owner, a);
    const bv = isVectorLike(owner, b);
    if (av && bv) return this.dot(a, b);
    // numpy.inner contracts the last axis of each operand.
    if (av) {
      const B = this._asMatrix(b);
      const v = owner._toVector(a, undefined);
      if (v.length !== B.cols)
        throw new DimensionMismatch(`inner dimension mismatch: ${v.length} vs ${B.cols}`);
      return this.matmul(B, v);
    }
    const A = this._asMatrix(a);
    if (bv) {
      const v = owner._toVector(b, undefined);
      if (A.cols !== v.length)
        throw new DimensionMismatch(`inner dimension mismatch: ${A.cols} vs ${v.length}`);
      return this.matmul(A, v);
    }
    const B = this._asMatrix(b);
    if (A.cols !== B.cols)
      throw new DimensionMismatch(`inner dimension mismatch: ${A.cols} vs ${B.cols}`);
    return this.matmul(A, B.transpose());
  }

  outer(a: any, b: any, out?: any): MatrixLike {
    const owner = this.owner;
    const A = this._flattenVector(a);
    const B = this._flattenVector(b);
    const tag = promoteDtype(A.dtype, B.dtype);
    const Ax = A.dtype === tag ? A : copyAsDtypeVector(A, tag, owner);
    const Bx = B.dtype === tag ? B : copyAsDtypeVector(B, tag, owner);
    const C = allocateMatrix(0, Ax.length, Bx.length, tag, owner);
    owner.BLAS.ger(1, Ax, Bx, C);
    if (out !== undefined) return this._writeOut(out, C);
    return rowMajorCopy(owner, C);
  }

  norm(x: any, ord: any = null, axis: number | null = null, keepdims = false): any {
    if (ord && typeof ord === "object" && !Array.isArray(ord)) {
      const o = ord as any;
      checkOptions(o, ["ord", "axis", "keepdims"], "norm");
      const kd = boolOpt(o.keepdims, false, "norm: keepdims");
      return computeNorm(this.owner, x, o.ord ?? null, o.axis ?? null, kd);
    }
    return computeNorm(this.owner, x, ord, axis, boolOpt(keepdims, false, "norm: keepdims"));
  }

  trace(a: any, offset = 0): any {
    return this.owner.tr(a, offset);
  }

  diag(a: any, k = 0): any {
    return this.owner.diag(a, k);
  }

  triu(a: any, k = 0): MatrixLike {
    return rowMajorCopy(this.owner, this.owner.triu(a, k));
  }

  tril(a: any, k = 0): MatrixLike {
    return rowMajorCopy(this.owner, this.owner.tril(a, k));
  }

  transpose(a: any, axes?: any): any {
    const owner = this.owner;
    if (isJabrVector(a)) return a;
    if (isVectorLike(owner, a)) return owner._toVector(a, undefined);
    const M = this._asMatrix(a);
    const doTranspose = () => {
      if (M instanceof JabrMatrix) {
        // Zero-copy dense transpose view (swap rows/cols and layout, keep ld).
        return matrixFromRef(
          owner,
          {
            data: M.data,
            offset: M.offset,
            rows: M.cols,
            cols: M.rows,
            ld: M.ld,
            layout: M.layout === 0 ? 1 : 0,
          },
          M.dtype,
        );
      }
      return M.transpose();
    };
    if (axes && Array.isArray(axes)) {
      if (axes.length === 2 && axes[0] === 1 && axes[1] === 0) return doTranspose();
      if (axes.length === 2 && axes[0] === 0 && axes[1] === 1) return M;
      throw new InvalidArgument("transpose axes only supports 2-D arrays");
    }
    return doTranspose();
  }

  conj(a: any): any {
    const owner = this.owner;
    if (isScalar(a)) {
      if (a && typeof a === "object" && "re" in a && "im" in a)
        return { re: Number(a.re), im: -Number(a.im) };
      return a;
    }
    if (isJabrVector(a)) return (a as JabrVector).conj();
    if (isMatrixLike(a)) {
      const out = materializeMatrixLike(a.conj());
      out._jabr = owner;
      return out;
    }
    if (isVectorLike(owner, a)) return owner._toVector(a, undefined).conj();
    return this._asMatrix(a).conj().copy();
  }

  conjugate(a: any): any {
    return this.conj(a);
  }

  reshape(a: any, ...shapeArgs: any[]): NumpyArray {
    let dims: number[];
    if (shapeArgs.length === 1) dims = normalizeShapeArg(shapeArgs[0]);
    else dims = shapeArgs.map((x) => Number(x));
    const flat = this._flattenVector(a);
    const total = flat.length;
    if (dims.length === 1) {
      const n = dims[0];
      if (n !== -1 && n !== total)
        throw new DimensionMismatch(`cannot reshape array of size ${total} into shape (${n},)`);
      return flat.copy();
    }
    if (dims.length !== 2) throw new InvalidArgument("reshape supports only 1-D and 2-D shapes");
    let [rows, cols] = dims;
    if (rows === -1 && cols === -1)
      throw new InvalidArgument("can only specify one unknown dimension");
    if (rows === -1) rows = total / cols;
    else if (cols === -1) cols = total / rows;
    if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows * cols !== total) {
      throw new DimensionMismatch(
        `cannot reshape array of size ${total} into shape (${dims.join(",")})`,
      );
    }
    const out = allocateMatrix(0, rows, cols, flat.dtype, this.owner);
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) out.set(i, j, flat.get(i * cols + j));
    return out;
  }

  ravel(a: any): JabrVector {
    return this._flattenVector(a, true);
  }

  flatten(a: any): JabrVector {
    return this._flattenVector(a, true);
  }

  astype(a: any, dtype: Dtype): NumpyArray {
    if (isJabrVector(a)) return copyAsDtypeVector(a, dtype, this.owner);
    if (isMatrixLike(a)) {
      if (a.dtype === dtype) return a.copy();
      return copyAsDtypeMatrix(a, dtype, this.owner);
    }
    const arr = this.asarray(a);
    return isJabrVector(arr)
      ? copyAsDtypeVector(arr, dtype, this.owner)
      : copyAsDtypeMatrix(arr as MatrixLike, dtype, this.owner);
  }

  // Helpers ----------------------------------------------------------------

  private _makeArray(obj: any, opts: NumpyArrayOptions, defaultCopy: boolean): NumpyArray {
    const owner = this.owner;
    if (obj === null || obj === undefined)
      throw new InvalidArgument("cannot convert null/undefined to a Jabr array");
    if (isScalar(obj))
      throw new InvalidArgument(
        "Jabr TS arrays are 1-D or 2-D; 0-D scalar arrays are not supported",
      );
    const wantCopy = opts.copy ?? defaultCopy;
    const forceNoCopy = opts.copy === false;
    if (isJabrVector(obj)) {
      let out: JabrVector = obj;
      if (opts.dtype && opts.dtype !== obj.dtype) {
        if (forceNoCopy)
          throw new InvalidArgument("asarray(copy=false): dtype conversion requires a copy");
        out = copyAsDtypeVector(obj, opts.dtype, owner);
      } else if (wantCopy) {
        out = obj.copy();
      }
      out._jabr = owner;
      return out;
    }
    if (isMatrixLike(obj)) {
      let out: MatrixLike = obj;
      if (opts.dtype && opts.dtype !== obj.dtype) {
        if (forceNoCopy)
          throw new InvalidArgument("asarray(copy=false): dtype conversion requires a copy");
        out = copyAsDtypeMatrix(obj, opts.dtype, owner);
      } else if (wantCopy) {
        out = obj.copy();
      }
      if (!(out instanceof JabrMatrix)) {
        // Views/structured objects materialize into a plain array: a copy,
        // which copy=false forbids (NumPy's asarray(copy=False) raises too).
        if (out._kind() !== "dense" || (out as any)._conj || (out as any)._transpose) {
          if (forceNoCopy)
            throw new InvalidArgument(
              "asarray(copy=false): a copy is required to materialize a view or structured matrix",
            );
          out = materializeMatrixLike(out);
        }
      }
      const order = opts.order ?? opts.layout;
      if (isColOrder(order) && out.layout !== 1) {
        if (forceNoCopy)
          throw new InvalidArgument("asarray(copy=false): column-major order requires a copy");
        out = copyMatrixLayout(owner, out, 1);
      } else if (isRowOrder(order) && out.layout !== 0) {
        if (forceNoCopy)
          throw new InvalidArgument("asarray(copy=false): row-major order requires a copy");
        out = copyMatrixLayout(owner, out, 0);
      }
      out._jabr = owner;
      return out;
    }
    if (isVectorLike(owner, obj)) {
      let v: JabrVector;
      if (opts.dtype) v = owner._toVector(obj, opts.dtype);
      else v = owner._toVector(obj, undefined);
      // A typed array of another element width than dtype was converted.
      const converted = ArrayBuffer.isView(obj) && v.data !== (obj as any);
      if (converted && forceNoCopy)
        throw new InvalidArgument("asarray(copy=false): dtype conversion requires a copy");
      if (wantCopy && !Array.isArray(obj) && !converted) v = v.copy();
      else if (wantCopy && Array.isArray(obj)) {
        // _toVector already allocated for nested arrays; no extra copy needed.
      }
      v._jabr = owner;
      return v;
    }
    // 2-D nested array / array of typed-array rows.
    const layout = isColOrder(opts.order ?? opts.layout) ? 1 : 0;
    let m: MatrixLike;
    if (layout === 1) m = owner.colMajor(obj, { dtype: opts.dtype });
    else m = owner.rowMajor(obj, { dtype: opts.dtype });
    m._jabr = owner;
    return m;
  }

  private _allocShape(dims: number[], dtype: Dtype, order: any, fill: any): NumpyArray {
    const owner = this.owner;
    if (dims.length === 1) {
      const [n] = dims;
      if (!Number.isInteger(n) || n < 0)
        throw new InvalidArgument(`invalid shape (${dims.join(",")})`);
      const v = allocateVector(n, dtype, owner);
      if (fill !== 0) {
        const value = convertScalar(dtype, fill);
        for (let i = 0; i < n; i++) v.set(i, value);
      }
      return v;
    }
    if (dims.length !== 2) throw new InvalidArgument("Jabr TS arrays are 1-D or 2-D");
    const [rows, cols] = dims;
    if (!Number.isInteger(rows) || rows < 0 || !Number.isInteger(cols) || cols < 0) {
      throw new InvalidArgument(`invalid shape (${dims.join(",")})`);
    }
    const layout = isColOrder(order) ? 1 : 0;
    const m = allocateMatrix(layout, rows, cols, dtype, owner);
    if (fill !== 0) {
      const value = convertScalar(dtype, fill);
      for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) m.set(i, j, value);
    }
    return m;
  }

  private _asMatrix(a: any): MatrixLike {
    const owner = this.owner;
    if (isMatrixLike(a)) return a;
    if (isJabrVector(a) || isVectorLike(owner, a) || isScalar(a)) {
      throw new InvalidArgument("expected a 2-D matrix");
    }
    return owner._toMatrix(a, undefined);
  }

  private _flattenVector(a: any, copy = false): JabrVector {
    const owner = this.owner;
    if (isJabrVector(a)) return copy ? a.copy() : a;
    if (isMatrixLike(a)) return a.ravel();
    if (isVectorLike(owner, a)) {
      const v = owner._toVector(a, undefined);
      return copy ? v.copy() : v;
    }
    const m = this._asMatrix(a);
    return m.ravel();
  }

  private _shapeOf(a: any): number[] {
    const owner = this.owner;
    if (isJabrVector(a)) return [a.length];
    if (isMatrixLike(a)) return [a.rows, a.cols];
    if (isVectorLike(owner, a)) return [owner._toVector(a, undefined).length];
    if (isMatrixLikeInput(a)) {
      const m = owner._toMatrix(a, undefined);
      return [m.rows, m.cols];
    }
    throw new InvalidArgument("expected an array");
  }

  private _dtypeOf(a: any): Dtype {
    const owner = this.owner;
    if (isJabrVector(a) || isMatrixLike(a)) return a.dtype;
    if (isVectorLike(owner, a)) return owner._toVector(a, undefined).dtype;
    return owner._toMatrix(a, undefined).dtype;
  }

  // A vector out= written directly by GEMV: a JabrVector (or a Float64Array /
  // Float32Array wrapped without copying) of exactly the result dtype.
  private _vecOut(out: any, tag: Dtype, length: number): JabrVector {
    let v: any = out;
    if (out instanceof Float64Array || out instanceof Float32Array) {
      requireOutDtype(out instanceof Float64Array ? "f64" : "f32", tag);
      v = this.owner._toVector(out, undefined);
    }
    if (!isJabrVector(v)) throw new InvalidArgument(`out must be a vector of shape (${length},)`);
    requireOutDtype(v.dtype, tag);
    if (v.length !== length) throw new DimensionMismatch(`out must have shape (${length},)`);
    return v;
  }

  private _writeOut(out: any, result: any, beta: ScalarValue = 0, tag: Dtype = result.dtype): any {
    if (isJabrVector(result)) {
      if (isJabrVector(out)) {
        requireOutDtype(out.dtype, result.dtype);
        if (out.length !== result.length)
          throw new DimensionMismatch(`out must have shape (${result.length},)`);
        for (let i = 0; i < result.length; i++) out.set(i, result.get(i));
        return out;
      }
      throw new InvalidArgument("out shape does not match the vector result");
    }
    if (!isMatrixLike(out)) throw new InvalidArgument("out must be a Jabr matrix/vector");
    requireOutDtype(out.dtype, result.dtype);
    if (out.rows !== result.rows || out.cols !== result.cols) {
      throw new DimensionMismatch(`out must have shape (${result.rows},${result.cols})`);
    }
    const outTag = out.dtype;
    for (let i = 0; i < result.rows; i++) {
      for (let j = 0; j < result.cols; j++) {
        let val: ScalarValue = convertValue(result.get(i, j), tag, outTag);
        if (!isZeroScalarSafe(beta)) {
          const old = convertValue(out.get(i, j), outTag, tag);
          const combined = addScalar(
            tag,
            convertValue(val, outTag, tag),
            mulScalar(tag, beta, old),
          );
          val = convertValue(combined, tag, outTag);
        }
        out.set(i, j, val);
      }
    }
    return out;
  }
}

// out= receives the result as computed: its dtype must match exactly (no
// same_kind casting, which would narrow f64 into f32 or drop imaginary parts).
function requireOutDtype(have: Dtype, want: Dtype): void {
  if (have !== want)
    throw new InvalidArgument(
      `out has dtype ${have} but the result has dtype ${want}; Jabr never casts results. ` +
        `Pass an out of dtype ${want} and convert explicitly afterwards if needed`,
    );
}

function isZeroScalarSafe(v: any): boolean {
  if (typeof v === "number") return v === 0;
  if (!v || typeof v !== "object") return false;
  return Number(v.re ?? 0) === 0 && Number(v.im ?? 0) === 0;
}

function inferScalarDtype(value: any): Dtype | null {
  if (value && typeof value === "object" && ("re" in value || Array.isArray(value))) return "c64";
  return null;
}

function isColOrder(order: any): boolean {
  if (order === undefined || order === null) return false;
  const v = String(order).toLowerCase();
  return v === "f" || v === "col" || v === "column" || v === "1" || v === "fortran";
}

function isRowOrder(order: any): boolean {
  if (order === undefined || order === null) return false;
  const v = String(order).toLowerCase();
  return v === "c" || v === "row" || v === "0" || v === "contiguous";
}

function copyMatrixLayout(owner: any, m: MatrixLike, layout: 0 | 1): MatrixLike {
  const out = allocateMatrix(layout, m.rows, m.cols, m.dtype, owner);
  for (let i = 0; i < m.rows; i++) for (let j = 0; j < m.cols; j++) out.set(i, j, m.get(i, j));
  return out;
}

function normalizeShapeArg(shape: any): number[] {
  if (typeof shape === "number") return [shape];
  if (Array.isArray(shape) || isTyped(shape))
    return Array.from(shape as any, (x: any) => Number(x));
  if (shape && typeof shape === "object" && "length" in shape)
    return Array.from(shape as any, (x: any) => Number(x));
  throw new InvalidArgument(`invalid shape ${String(shape)}`);
}

function parseShapeAndOptions(
  shape: any,
  optionsOrCols: any,
  maybeOptions: any,
  what: string,
): { shape: number[]; opts: NumpyArrayOptions } {
  if (typeof optionsOrCols === "number") {
    return {
      shape: [Number(shape), optionsOrCols],
      opts: arrayOptions(maybeOptions, SHAPE_KEYS, what),
    };
  }
  if (maybeOptions !== undefined)
    throw new InvalidArgument(`${what}: unexpected third argument ${String(maybeOptions)}`);
  return { shape: normalizeShapeArg(shape), opts: arrayOptions(optionsOrCols, SHAPE_KEYS, what) };
}

const ARRAY_KEYS = ["dtype", "order", "layout", "copy"];
const SHAPE_KEYS = ["dtype", "order", "layout"];
const LIKE_KEYS = ["dtype", "order"];

/**
 * Validated array-creation options: unknown keys, a non-boolean `copy` and an
 * unrecognized `order`/`layout` throw instead of silently meaning row-major.
 */
function arrayOptions(opts: any, allowed: readonly string[], what: string): NumpyArrayOptions {
  checkOptions(opts, allowed, what);
  const o = (opts ?? {}) as NumpyArrayOptions;
  boolOpt(o.copy, undefined, `${what}: copy`);
  for (const key of ["order", "layout"] as const) {
    const v = o[key];
    if (v === undefined || v === null) continue;
    const lv = String(v).toLowerCase();
    if (!isColOrder(v) && !isRowOrder(v) && lv !== "k" && lv !== "a")
      throw new InvalidArgument(
        `${what}: ${key} must be "C"/"row", "F"/"col", "A" or "K", got ${String(v)}`,
      );
  }
  const explicit = (v: any): boolean => isColOrder(v) || isRowOrder(v);
  if (explicit(o.order) && explicit(o.layout) && isColOrder(o.order) !== isColOrder(o.layout))
    throw new InvalidArgument(
      `${what}: contradictory order=${String(o.order)} and layout=${String(o.layout)}`,
    );
  return o;
}

function bindAll(target: any, cls: any): void {
  for (const key of Object.getOwnPropertyNames(cls.prototype)) {
    if (key === "constructor") continue;
    const desc = Object.getOwnPropertyDescriptor(cls.prototype, key);
    if (desc && typeof desc.value === "function") target[key] = desc.value.bind(target);
  }
}

// ---------------------------------------------------------------------------
// Shared norm implementation (NumPy/Julia semantics on Jabr kernels)
// ---------------------------------------------------------------------------

export function computeNorm(
  owner: any,
  x: any,
  ord: any = null,
  axis: number | null = null,
  keepdims = false,
): any {
  const isVec = isVectorLike(owner, x);
  const isMat = isMatrixLike(x) || isMatrixLikeInput(x);
  if (isScalar(x)) return absScalar(isComplexValue(x) ? "c64" : "f64", scalarValue(x));
  if (isVec) {
    const v = owner._toVector(x, undefined);
    // NumPy normalizes a negative axis against ndim: -1 is axis 0 of a 1-D array.
    if (axis !== null && axis !== undefined && axis !== 0 && axis !== -1) {
      throw new InvalidArgument("axis is out of bounds for a 1-D array");
    }
    // keepdims retains the reduced axis even when axis is omitted (shape (1,)).
    if (keepdims) {
      const out = allocateVector(1, realDtype(v.dtype), owner);
      out.set(0, vectorNorm(owner, v, ord));
      return out as any;
    }
    return vectorNorm(owner, v, ord);
  }
  if (!isMat) throw new InvalidArgument("norm expects a vector or 2-D matrix");
  const m = isMatrixLike(x) ? x : owner._toMatrix(x, undefined);
  if (axis !== null && axis !== undefined) {
    if (axis !== 0 && axis !== 1 && axis !== -1 && axis !== -2)
      throw new InvalidArgument("axis must be 0, 1, -1 or -2 for a 2-D array");
    if (axis < 0) axis += 2;
    const len = axis === 0 ? m.cols : m.rows;
    // A zero-length reduced axis with no outputs still validates ord and
    // raises where NumPy does (e.g. ord -inf over an empty axis).
    if (len === 0 && (axis === 0 ? m.rows : m.cols) === 0)
      vectorNorm(owner, allocateVector(0, m.dtype, owner), ord);
    const vals: number[] = new Array(len);
    if (axis === 0) {
      for (let j = 0; j < m.cols; j++) {
        let acc = 0;
        // Build a temporary vector along the column.
        const vec = allocateVector(m.rows, m.dtype, owner);
        for (let i = 0; i < m.rows; i++) vec.set(i, m.get(i, j));
        vals[j] = vectorNorm(owner, vec, ord);
      }
    } else {
      for (let i = 0; i < m.rows; i++) {
        const vec = allocateVector(m.cols, m.dtype, owner);
        for (let j = 0; j < m.cols; j++) vec.set(j, m.get(i, j));
        vals[i] = vectorNorm(owner, vec, ord);
      }
    }
    const outDtype = realDtype(m.dtype);
    if (keepdims) {
      const out = allocateMatrix(
        0,
        axis === 0 ? 1 : m.rows,
        axis === 0 ? m.cols : 1,
        outDtype,
        owner,
      );
      for (let k = 0; k < vals.length; k++) {
        if (axis === 0) out.set(0, k, vals[k]);
        else out.set(k, 0, vals[k]);
      }
      return out as any;
    }
    const v = allocateVector(vals.length, outDtype, owner);
    for (let k = 0; k < vals.length; k++) v.set(k, vals[k]);
    return v as any;
  }
  if (keepdims) {
    // keepdims without axis reduces both axes to length 1 (shape (1, 1)).
    const out = allocateMatrix(0, 1, 1, realDtype(m.dtype), owner);
    out.set(0, 0, computeNorm(owner, m, ord, null, false));
    return out as any;
  }
  const order = typeof ord === "string" ? ord.toLowerCase() : ord;
  if (order === null || order === undefined || order === "fro" || order === "f") {
    return frobeniusNorm(owner, m);
  }
  // Empty inputs follow NumPy 2: a max over nonnegative sums starts at 0,
  // a min over no sums has no identity and raises.
  if (order === 1) {
    let best = 0;
    for (let j = 0; j < m.cols; j++) {
      let s = 0;
      for (let i = 0; i < m.rows; i++) s += absScalar(m.dtype, m.get(i, j));
      if (j === 0 || s > best) best = s;
    }
    return best;
  }
  if (order === -1) {
    if (m.cols === 0) throw emptyReduction("minimum");
    let best = Infinity;
    for (let j = 0; j < m.cols; j++) {
      let s = 0;
      for (let i = 0; i < m.rows; i++) s += absScalar(m.dtype, m.get(i, j));
      if (s < best) best = s;
    }
    return best;
  }
  if (order === Infinity || order === "inf") {
    let best = 0;
    for (let i = 0; i < m.rows; i++) {
      let s = 0;
      for (let j = 0; j < m.cols; j++) s += absScalar(m.dtype, m.get(i, j));
      if (i === 0 || s > best) best = s;
    }
    return best;
  }
  if (order === -Infinity || order === "-inf") {
    if (m.rows === 0) throw emptyReduction("minimum");
    let best = Infinity;
    for (let i = 0; i < m.rows; i++) {
      let s = 0;
      for (let j = 0; j < m.cols; j++) s += absScalar(m.dtype, m.get(i, j));
      if (s < best) best = s;
    }
    return best;
  }
  if (order === 2 || order === -2 || order === "nuc") {
    if (m.rows === 0 || m.cols === 0) {
      // As numpy.linalg.norm: the min over no singular values has no
      // identity, while the max (ord 2) and the sum (nuc) start at 0.
      if (order === -2)
        throw new InvalidArgument("norm ord -2 of an empty matrix (no singular values)");
      return 0;
    }
    const s: number[] = owner.svdvals(m);
    if (order === 2) return s[0];
    if (order === -2) return s[s.length - 1];
    return s.reduce((acc, x) => acc + x, 0);
  }
  throw new InvalidArgument(`invalid matrix norm order ${String(ord)}`);
}

/**
 * Left TRSM with a factor matrix `F`, where `upper` and `op` (0 N, 1 T, 3 C)
 * describe the logical (viewed) matrix. A transpose/conjugate view is folded
 * into the descriptor's stored triangle and op flags (zero-copy), as in the
 * LinearAlgebra-style `trsm`.
 */
function factorTrsm(
  owner: any,
  tag: Dtype,
  ws: any,
  F: MatrixLike,
  upper: boolean,
  op: 0 | 1 | 3,
  unit: boolean,
  xref: any,
  threads: number,
): void {
  const info = F._denseInfo();
  const tr = info.transpose !== (op !== 0);
  const cj = info.conj !== (op === 3);
  const opA = (tr ? 1 : 0) | (cj ? 2 : 0);
  owner._abi.trsm(
    tag,
    ws,
    info.ref,
    upper !== info.transpose,
    opA,
    unit,
    xref,
    convertScalar(tag, 1),
    true,
    threads,
  );
}

/** `solve`'s trans option: N, T, C (also H) or J (conjugate), as in Python. */
function solveTrans(trans: any): "N" | "T" | "C" | "J" {
  const t = typeof trans === "string" ? trans.toUpperCase() : trans;
  if (t === "N" || t === 0) return "N";
  if (t === "T" || t === 1) return "T";
  if (t === "C" || t === "H" || t === 2) return "C";
  if (t === "J") return "J";
  throw new InvalidArgument(`solve: trans must be "N", "T", "C" or "J", got ${String(trans)}`);
}

/** A `solve_triangular` trans option: SciPy's "N"/"T"/"C" or 0/1/2. */
function triangularTrans(trans: any): "N" | "T" | "C" {
  if (trans === 0) return "N";
  if (trans === 1) return "T";
  if (trans === 2) return "C";
  const t = typeof trans === "string" ? trans.trim().toUpperCase() : trans;
  if (t === "N" || t === "T" || t === "C") return t;
  if (t === "H") return "C";
  throw new InvalidArgument(
    `solve_triangular: trans must be "N", "T" or "C" (or 0, 1, 2), got ${String(trans)}`,
  );
}

/** The C ABI op code of an `lu_solve` trans option (SciPy's N/T/C or 0/1/2). */
function luSolveTrans(trans: any): 0 | 1 | 3 {
  if (trans === 0 || trans === "N" || trans === "n") return 0;
  if (trans === 1 || trans === "T" || trans === "t") return 1;
  if (trans === 2 || trans === "C" || trans === "c" || trans === "H" || trans === "h") return 3;
  throw new InvalidArgument(
    `lu_solve: trans must be "N", "T" or "C" (or 0, 1, 2), got ${String(trans)}`,
  );
}

/**
 * Validated LAPACK-style pivots of `lu_factor`: `k` integers with
 * `i <= piv[i] < n` (row i was swapped with row piv[i] at step i).
 */
function luSolvePivots(piv: any, k: number, n: number): number[] {
  if (
    piv === null ||
    piv === undefined ||
    typeof piv.length !== "number" ||
    typeof piv === "string"
  )
    throw new InvalidArgument("lu_solve: piv must be a 1-D array of pivot indices");
  if (piv.length !== k)
    throw new DimensionMismatch(`lu_solve: piv has ${piv.length} entries, need ${k}`);
  const out: number[] = new Array(k);
  for (let i = 0; i < k; i++) {
    const raw = piv[i];
    const p = typeof raw === "bigint" ? Number(raw) : raw;
    if (typeof p !== "number" || !Number.isInteger(p) || p < i || p >= n)
      throw new InvalidArgument(
        `lu_solve: piv[${i}] = ${String(raw)} is not a valid pivot (need an integer in [${i}, ${n}))`,
      );
    out[i] = p;
  }
  return out;
}

/** A boolean option: `undefined` gives the default; anything but a boolean is an error. */
function boolOption(value: any, fallback: boolean, what: string): boolean {
  if (value === undefined) return fallback;
  if (typeof value !== "boolean")
    throw new InvalidArgument(`${what} must be true or false, got ${String(value)}`);
  return value;
}

function complexOf(tag: Dtype): Dtype {
  return tag === "f32" ? "c32" : tag === "f64" ? "c64" : tag;
}

/** Accept NumPy's positional tolerance (`f(a, 1e-3)`) or an options object. */
function numberOrOptions(opts: any, key: string, fn: string): any {
  if (typeof opts === "number") return { [key]: opts };
  if (opts === null || opts === undefined) return {};
  if (typeof opts !== "object")
    throw new InvalidArgument(`${fn}: expected a number or an options object, got ${typeof opts}`);
  return opts;
}

function epsOf(tag: Dtype): number {
  return tag === "f32" || tag === "c32" ? 2 ** -23 : Number.EPSILON;
}

/** A Jabr vector of `dtype` holding `values` (numbers or complex values). */
function valuesVector(owner: any, values: ArrayLike<any>, dtype: Dtype): JabrVector {
  const v = allocateVector(values.length, dtype, owner);
  for (let i = 0; i < values.length; i++) v.set(i, values[i]);
  return v;
}

function frobeniusNorm(owner: any, m: MatrixLike): number {
  const v = m.ravel();
  if (v.length === 0) return 0;
  return owner.BLAS.nrm2(v);
}

/** NumPy's error for a max/min norm reduction over an empty axis (no identity). */
function emptyReduction(op: "maximum" | "minimum"): InvalidArgument {
  return new InvalidArgument(
    `norm: zero-size array to reduction operation ${op} which has no identity`,
  );
}

function vectorNorm(owner: any, v: JabrVector, ord: any): number {
  const n = v.length;
  const order = typeof ord === "string" ? ord.toLowerCase() : ord;
  if (order === null || order === undefined || order === 2 || order === "2") {
    if (n === 0) return 0;
    return owner.BLAS.nrm2(v);
  }
  if (order === 1 || order === "1") {
    let s = 0;
    for (let i = 0; i < n; i++) s += absScalar(v.dtype, v.get(i));
    return s;
  }
  if (order === Infinity || order === "inf") {
    // NumPy 2: a max over nonnegative values starts at 0 (empty gives 0).
    let best = 0;
    for (let i = 0; i < n; i++) {
      const a = absScalar(v.dtype, v.get(i));
      if (a > best) best = a;
    }
    return best;
  }
  if (order === -Infinity || order === "-inf") {
    if (n === 0) throw emptyReduction("minimum");
    let best = Infinity;
    for (let i = 0; i < n; i++) {
      const a = absScalar(v.dtype, v.get(i));
      if (a < best) best = a;
    }
    return best;
  }
  if (order === 0 || order === "0") {
    let count = 0;
    for (let i = 0; i < n; i++) if (absScalar(v.dtype, v.get(i)) !== 0) count++;
    return count;
  }
  if (typeof order === "number" && Number.isFinite(order)) {
    // As NumPy: sum(|x|^p)^(1/p). An empty sum is 0, so an empty vector
    // gives 0 for p > 0 and +Infinity for p < 0; a zero entry with p < 0
    // makes the sum +Infinity and the norm 0.
    let s = 0;
    for (let i = 0; i < n; i++) s += Math.pow(absScalar(v.dtype, v.get(i)), order);
    return Math.pow(s, 1 / order);
  }
  throw new InvalidArgument(`unsupported vector norm order ${String(ord)}`);
}

export function createNumpy(owner: any): NumpyAPI {
  return new NumpyAPI(owner);
}
