/** Shared scalar, descriptor and option types for the Jabr TS/JS wrapper. */
export declare const SUPPORTED_DTYPES: readonly ["f32", "f64", "c32", "c64"];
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
export type AnyTypedArray = Float32Array | Float64Array | Int8Array | Uint8Array | Uint16Array | Uint32Array | BigInt64Array | BigUint64Array;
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
export declare function isComplex(tag: Dtype): boolean;
export declare function components(tag: Dtype): 1 | 2;
/** Bytes per real or imaginary component. */
export declare function componentBytes(tag: Dtype): number;
/** Bytes per scalar element T (a complex pair counts as one element). */
export declare function elementBytes(tag: Dtype): number;
export declare function realBytes(tag: Dtype): number;
export declare function realDtype(tag: Dtype): RealDtype;
export declare function typedArrayFor(tag: Dtype): Float32ArrayConstructor | Float64ArrayConstructor;
export declare function realTypedArrayFor(tag: Dtype): Float32ArrayConstructor | Float64ArrayConstructor;
export declare function makeScalarArray(tag: Dtype, count?: number): RealTypedArray;
export declare function makeRealArray(tag: Dtype, count?: number): RealTypedArray;
/**
 * `z / |z|`, with infinite components treated as ±1 (and the finite components
 * of an infinite value as 0), so an infinite pivot keeps its sign instead of
 * giving `Inf / Inf = NaN`.
 */
export declare function unitComplex(z: Complex): Complex;
export declare function toComplex(value: ScalarValue): Complex;
export declare function isComplexValue(value: unknown): boolean;
/**
 * A scalar for a real dtype. A complex value with a nonzero imaginary part
 * (e.g. a complex alpha for a real matrix) is an error, never silently cut to
 * its real part: the caller must use a complex dtype.
 */
export declare function realScalarValue(tag: Dtype, value: ScalarValue): number;
export declare function writeScalarAt(data: RealTypedArray, componentOffset: number, tag: Dtype, value: ScalarValue): void;
export declare function readScalarAt(data: RealTypedArray, componentOffset: number, tag: Dtype): number | Complex;
export declare function sameComplex(a: Complex, b: Complex): boolean;
export declare function conjValue(tag: Dtype, value: ScalarValue): ScalarValue;
export declare function addScalar(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue;
export declare function subScalar(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue;
export declare function mulScalar(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue;
export declare function divScalar(tag: Dtype, a: ScalarValue, b: ScalarValue): ScalarValue;
export declare function negScalar(tag: Dtype, a: ScalarValue): ScalarValue;
export declare function isZeroScalar(tag: Dtype, a: ScalarValue): boolean;
export declare function isOneScalar(tag: Dtype, a: ScalarValue): boolean;
export declare function absScalar(tag: Dtype, a: ScalarValue): number;
export declare function promoteDtype(...tags: Dtype[]): Dtype;
export declare function spanElements(rows: number, cols: number, ld: number, layout: LayoutCode): number;
export declare function validateShape(rows: number, cols: number, ld: number, layout: LayoutCode, what?: string): void;
export declare function normalizeUplo(value: unknown, fallback?: string): "U" | "L";
export declare function normalizeSide(value: unknown, fallback?: string): "L" | "R";
export declare function normalizeDiag(value: unknown, fallback?: string): "N" | "U";
export declare function normalizeOp(value: unknown, fallback?: "N" | "T" | "C"): "N" | "T" | "C";
