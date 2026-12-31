/** Shared scalar, descriptor and option types for the Jabr TS/JS wrapper. */

import { InvalidArgument } from "./errors.js";

export const SUPPORTED_DTYPES = ["f32", "f64", "c32", "c64"] as const;
export type Dtype = (typeof SUPPORTED_DTYPES)[number];
export type RealDtype = "f32" | "f64";
export type LayoutName = "row" | "col";
export type LayoutCode = 0 | 1;
export type Dir = "in" | "out" | "inout";

export interface Complex {
  re: number;
  im: number;
}

export type ScalarValue = number | Complex | readonly [number, number];
export type RealTypedArray = Float32Array | Float64Array;
export type AnyTypedArray =
  | Float32Array
  | Float64Array
  | Int8Array
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | BigInt64Array
  | BigUint64Array;

export type WsHandle = number | bigint;

export interface MatRef {
  data: RealTypedArray;
  /** Offset in scalar elements of the scalar type T (complex pairs count as one element). */
  offset: number;
  rows: number;
  cols: number;
  ld: number;
  layout: LayoutCode;
}

export interface VecRef {
  data: RealTypedArray;
  /** Offset in scalar elements of T. */
  offset: number;
  len: number;
  inc: number;
}

/** Borrowed 0-based CSC descriptor matching the C ABI `jabr_sparse_csc`. */
export interface SparseCscRef {
  /** Interleaved scalar values (`nnz * components(dtype)` components). */
  data: RealTypedArray;
  colptr: ArrayLike<number>;
  rowval: ArrayLike<number>;
  rows: number;
  cols: number;
  nnz: number;
}

export function isComplex(tag: Dtype): boolean {
  return tag === "c32" || tag === "c64";
}

export function components(tag: Dtype): 1 | 2 {
  return isComplex(tag) ? 2 : 1;
}

/** Bytes per real or imaginary component. */
export function componentBytes(tag: Dtype): number {
  return tag === "f32" || tag === "c32" ? 4 : 8;
}

/** Bytes per scalar element T (a complex pair counts as one element). */
export function elementBytes(tag: Dtype): number {
  return componentBytes(tag) * components(tag);
}

export function realBytes(tag: Dtype): number {
  return componentBytes(tag);
}

export function realDtype(tag: Dtype): RealDtype {
  return tag === "f32" || tag === "c32" ? "f32" : "f64";
}

export function typedArrayFor(tag: Dtype): Float32ArrayConstructor | Float64ArrayConstructor {
  return componentBytes(tag) === 4 ? Float32Array : Float64Array;
}

export function realTypedArrayFor(tag: Dtype): Float32ArrayConstructor | Float64ArrayConstructor {
  return realBytes(tag) === 4 ? Float32Array : Float64Array;
}

export function makeScalarArray(tag: Dtype, count = 1): RealTypedArray {
  return new (typedArrayFor(tag))(count * components(tag));
}

export function makeRealArray(tag: Dtype, count = 1): RealTypedArray {
  return new (realTypedArrayFor(tag))(count);
}

/**
 * `z / |z|`, with infinite components treated as ±1 (and the finite components
 * of an infinite value as 0), so an infinite pivot keeps its sign instead of
 * giving `Inf / Inf = NaN`.
 */
export function unitComplex(z: Complex): Complex {
  let { re, im } = z;
  if (Math.abs(re) === Infinity || Math.abs(im) === Infinity) {
    const inf = (x: number) => (Math.abs(x) === Infinity ? Math.sign(x) : Number.isNaN(x) ? x : 0);
    re = inf(re);
    im = inf(im);
  }
  // Scale by the larger component first, so a finite value whose modulus
  // overflows (1.5e308+1.5e308i) still has a direction.
  const big = Math.max(Math.abs(re), Math.abs(im));
  if (big > 0 && Number.isFinite(big)) {
    re /= big;
    im /= big;
  }
  const a = Math.hypot(re, im);
  return { re: re / a, im: im / a };
}

export function toComplex(value: ScalarValue): Complex {
  if (typeof value === "number") return { re: value, im: 0 };
  if (Array.isArray(value)) {
    return { re: Number(value[0] ?? 0), im: Number(value[1] ?? 0) };
  }
  const c = value as Complex;
  return { re: Number(c.re ?? 0), im: Number(c.im ?? 0) };
}

export function isComplexValue(value: unknown): boolean {
  if (Array.isArray(value)) return value.length === 2;
  return (
    typeof value === "object" &&
    value !== null &&
    "re" in (value as Record<string, unknown>) &&
    "im" in (value as Record<string, unknown>)
  );
}

/**
 * A scalar for a real dtype. A complex value with a nonzero imaginary part
 * (e.g. a complex alpha for a real matrix) is an error, never silently cut to
 * its real part: the caller must use a complex dtype.
 */
export function realScalarValue(tag: Dtype, value: ScalarValue): number {
  if (typeof value === "number") return value;
  const c = toComplex(value);
  // A NaN in either part is NaN (e.g. the sign of a NaN pivot is NaN+NaNi).
  if (Number.isNaN(c.im)) return NaN;
  if (c.im !== 0)
    throw new InvalidArgument(
      `cannot use the complex value ${c.re}${c.im < 0 ? "-" : "+"}${Math.abs(c.im)}i with real dtype ${tag}; use a complex dtype`,
    );
  return c.re;
}

export function writeScalarAt(
  data: RealTypedArray,
  componentOffset: number,
  tag: Dtype,
  value: ScalarValue,
): void {
  if (isComplex(tag)) {
    const c = toComplex(value);
    data[componentOffset] = c.re;
    data[componentOffset + 1] = c.im;
  } else {
    data[componentOffset] = realScalarValue(tag, value);
  }
}

export function readScalarAt(
  data: RealTypedArray,
  componentOffset: number,
  tag: Dtype,
): number | Complex {
  if (isComplex(tag)) {
    return { re: Number(data[componentOffset]), im: Number(data[componentOffset + 1]) };
  }
  return Number(data[componentOffset]);
}

export function sameComplex(a: Complex, b: Complex): boolean {
  return a.re === b.re && a.im === b.im;
}

export function conjValue(tag: Dtype, value: ScalarValue): ScalarValue {
  if (!isComplex(tag)) return realScalarValue(tag, value);
  const c = toComplex(value);
  return { re: c.re, im: -c.im };
}

export function addScalar(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue {
  if (!isComplex(tag)) {
    const av = realScalarValue(tag, a);
    const bv = realScalarValue(tag, b);
    return av + bv;
  }
  const x = toComplex(a);
  const y = toComplex(b);
  return { re: x.re + y.re, im: x.im + y.im };
}

export function subScalar(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue {
  if (!isComplex(tag)) {
    const av = realScalarValue(tag, a);
    const bv = realScalarValue(tag, b);
    return av - bv;
  }
  const x = toComplex(a);
  const y = toComplex(b);
  return { re: x.re - y.re, im: x.im - y.im };
}

export function mulScalar(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue {
  if (!isComplex(tag)) {
    const av = realScalarValue(tag, a);
    const bv = realScalarValue(tag, b);
    return av * bv;
  }
  const x = toComplex(a);
  const y = toComplex(b);
  return { re: x.re * y.re - x.im * y.im, im: x.re * y.im + x.im * y.re };
}

export function divScalar(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue {
  if (!isComplex(tag)) {
    const av = realScalarValue(tag, a);
    const bv = realScalarValue(tag, b);
    return av / bv;
  }
  const x = toComplex(a);
  const y = toComplex(b);
  const den = y.re * y.re + y.im * y.im;
  return {
    re: (x.re * y.re + x.im * y.im) / den,
    im: (x.im * y.re - x.re * y.im) / den,
  };
}

export function negScalar(tag: Dtype, a: ScalarValue): ScalarValue {
  if (!isComplex(tag)) return -realScalarValue(tag, a);
  const x = toComplex(a);
  return { re: -x.re, im: -x.im };
}

export function isZeroScalar(tag: Dtype, a: ScalarValue): boolean {
  if (!isComplex(tag)) return realScalarValue(tag, a) === 0;
  const x = toComplex(a);
  return x.re === 0 && x.im === 0;
}

export function isOneScalar(tag: Dtype, a: ScalarValue): boolean {
  if (!isComplex(tag)) return realScalarValue(tag, a) === 1;
  const x = toComplex(a);
  return x.re === 1 && x.im === 0;
}

export function absScalar(tag: Dtype, a: ScalarValue): number {
  if (!isComplex(tag)) return Math.abs(realScalarValue(tag, a));
  const x = toComplex(a);
  return Math.hypot(x.re, x.im);
}

export function promoteDtype(...tags: Dtype[]): Dtype {
  let anyComplex = false;
  let double = false;
  for (const tag of tags) {
    if (isComplex(tag)) anyComplex = true;
    if (componentBytes(tag) === 8) double = true;
  }
  if (anyComplex) return double ? "c64" : "c32";
  return double ? "f64" : "f32";
}

export function spanElements(rows: number, cols: number, ld: number, layout: LayoutCode): number {
  if (rows === 0 || cols === 0) return 0;
  return layout === 0 ? (rows - 1) * ld + cols : (cols - 1) * ld + rows;
}

export function validateShape(
  rows: number,
  cols: number,
  ld: number,
  layout: LayoutCode,
  what = "matrix",
): void {
  if (!Number.isInteger(rows) || rows < 0 || !Number.isInteger(cols) || cols < 0) {
    throw new RangeError(`${what}: rows and cols must be non-negative integers`);
  }
  if (!Number.isInteger(ld)) throw new RangeError(`${what}: ld must be an integer`);
  const minLd = layout === 0 ? cols : rows;
  if (rows > 0 && cols > 0 && ld < minLd) {
    throw new RangeError(
      `${what}: ld (${ld}) must be >= ${minLd} for layout ${layout === 0 ? "row" : "col"}`,
    );
  }
}

export function normalizeUplo(value: unknown, fallback = "U"): "U" | "L" {
  if (value === undefined) return fallback as "U" | "L";
  if (typeof value === "boolean") return value ? "U" : "L";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "U" || v === "UPPER" || v === "UP") return "U";
    if (v === "L" || v === "LOWER" || v === "LOW") return "L";
  }
  throw new RangeError(`invalid uplo: ${String(value)}`);
}

export function normalizeSide(value: unknown, fallback = "L"): "L" | "R" {
  if (value === undefined) return fallback as "L" | "R";
  if (typeof value === "boolean") return value ? "L" : "R";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "L" || v === "LEFT") return "L";
    if (v === "R" || v === "RIGHT") return "R";
  }
  throw new RangeError(`invalid side: ${String(value)}`);
}

export function normalizeDiag(value: unknown, fallback = "N"): "N" | "U" {
  if (value === undefined) return fallback as "N" | "U";
  if (typeof value === "boolean") return value ? "U" : "N";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "N" || v === "NONUNIT" || v === "NON_UNIT") return "N";
    if (v === "U" || v === "UNIT") return "U";
  }
  throw new RangeError(`invalid diag: ${String(value)}`);
}

export function normalizeOp(value: unknown, fallback: "N" | "T" | "C" = "N"): "N" | "T" | "C" {
  if (value === undefined) return fallback;
  if (typeof value === "boolean") return value ? "T" : "N";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "N" || v === "NO" || v === "NONE") return "N";
    if (v === "T" || v === "TRANSPOSE") return "T";
    if (v === "C" || v === "ADJOINT" || v === "CONJTRANS" || v === "HERMITIAN") return "C";
    if (v === "J") return "T";
  }
  throw new RangeError(`invalid transpose option: ${String(value)}`);
}
