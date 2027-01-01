/** Dense matrices, vectors, lazy views and packed storage. */
import { type Complex, type Dtype, type LayoutCode, type LayoutName, type MatRef, type RealTypedArray, type ScalarValue, type VecRef } from "./types.js";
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
export type MatrixInput = MatrixLike | JabrVector | NestedArray | RealTypedArray | ArrayLike<number>;
/**
 * Layout code of a layout option (`"row"`/`"col"`, their long spellings, or
 * 0/1). An unrecognized value throws instead of silently meaning row-major.
 */
export declare function layoutCode(layout: LayoutName | string | number | undefined): LayoutCode;
export declare function isMatrixLike(value: unknown): value is MatrixLike;
export declare function isJabrVector(value: unknown): value is JabrVector;
export interface DenseInfo {
    ref: MatRef;
    transpose: boolean;
    conj: boolean;
}
export declare abstract class MatrixLike {
    abstract readonly rows: number;
    abstract readonly cols: number;
    abstract readonly dtype: Dtype;
    abstract readonly layout: LayoutCode;
    _jabr?: JabrOwner;
    get shape(): [number, number];
    get length(): number;
    abstract _kind(): "dense" | "tri" | "sym" | "packed-sym" | "packed-herm" | "packed-tri";
    abstract _denseInfo(): DenseInfo;
    abstract get(i: number, j: number): number | Complex;
    abstract set(i: number, j: number, value: ScalarValue): this;
    abstract copy(): MatrixLike;
    abstract toArray(): any[];
    /** Tightly packed row-major copy of the logical matrix. */
    toTypedArray(): RealTypedArray;
    /** Underlying storage view when meaningful; copies for lazy views. */
    storage(): RealTypedArray;
    get ndim(): number;
    get size(): number;
    get T(): MatrixLike;
    get H(): MatrixLike;
    tolist(): any[];
    conjugate(): MatrixLike;
    astype(dtype: Dtype): MatrixLike;
    /** Flatten in row-major (C) order to a 1-D vector (copy). */
    ravel(): JabrVector;
    flatten(): JabrVector;
    dot(other: MatrixLike | JabrVector | ArrayLike<any>): any;
    matmul(other: MatrixLike | JabrVector | ArrayLike<any>, opts?: any): any;
    transpose(): MatrixLike;
    adjoint(): MatrixLike;
    conj(): MatrixLike;
    lower(): MatrixLike;
    upper(): MatrixLike;
    unitlower(): MatrixLike;
    unitupper(): MatrixLike;
    symmetric(uplo?: "U" | "L" | boolean): MatrixLike;
    hermitian(uplo?: "U" | "L" | boolean): MatrixLike;
    mul(other: MatrixLike | JabrVector | ArrayLike<number>, opts?: any): any;
    ldiv(other: MatrixLike | JabrVector | ArrayLike<number>, opts?: any): any;
    rdiv(other: MatrixLike | JabrVector | ArrayLike<number>, opts?: any): any;
    solve(rhs: MatrixLike | JabrVector | ArrayLike<number>, opts?: any): any;
    [Symbol.iterator](): Iterator<any>;
    toString(): string;
}
export declare class JabrMatrix extends MatrixLike {
    rows: number;
    cols: number;
    dtype: Dtype;
    layout: LayoutCode;
    ld: number;
    data: RealTypedArray;
    offset: number;
    constructor(...args: any[]);
    _kind(): "dense";
    _denseInfo(): DenseInfo;
    _elementComponentOffset(i: number, j: number): number;
    get(i: number, j: number): number | Complex;
    set(i: number, j: number, value: ScalarValue): this;
    copy(): JabrMatrix;
    toArray(): any[];
    storage(): RealTypedArray;
    /** Alias for the underlying typed array view (for plain dense matrices). */
    get typedArray(): RealTypedArray;
}
export declare class RowMajorMatrix extends JabrMatrix {
    constructor(...args: any[]);
}
export declare class ColMajorMatrix extends JabrMatrix {
    constructor(...args: any[]);
}
export declare function allocateMatrix(layout: LayoutCode | LayoutName, rows: number, cols: number, dtype?: Dtype, owner?: JabrOwner, ld?: number): JabrMatrix;
/** Wrap an existing dense descriptor as a Row-/ColMajorMatrix view (zero copy). */
export declare function matrixFromRef(owner: JabrOwner | undefined, ref: MatRef, dtype: Dtype): JabrMatrix;
export declare function matrixFromNested(source: any, layout: LayoutCode | LayoutName, options?: MatrixOptions, owner?: JabrOwner): JabrMatrix;
export declare function matrixFromFlat(data: RealTypedArray | ArrayLike<number>, rows: number, cols: number, layout: LayoutCode | LayoutName, options?: MatrixOptions, owner?: JabrOwner): JabrMatrix;
export declare function makeOpView(base: MatrixLike, transpose: boolean, conj: boolean): MatrixLike;
export declare class OpView extends MatrixLike {
    readonly _base: MatrixLike;
    readonly _transpose: boolean;
    readonly _conj: boolean;
    readonly rows: number;
    readonly cols: number;
    readonly dtype: Dtype;
    readonly layout: LayoutCode;
    constructor(base: MatrixLike, transpose: boolean, conj: boolean);
    _kind(): "dense";
    _denseInfo(): DenseInfo;
    private map;
    get(i: number, j: number): number | Complex;
    set(i: number, j: number, value: ScalarValue): this;
    copy(): MatrixLike;
    toArray(): any[];
    transpose(): MatrixLike;
    adjoint(): MatrixLike;
    conj(): MatrixLike;
    lower(): MatrixLike;
    upper(): MatrixLike;
    unitlower(): MatrixLike;
    unitupper(): MatrixLike;
    symmetric(uplo?: "U" | "L" | boolean): MatrixLike;
    hermitian(uplo?: "U" | "L" | boolean): MatrixLike;
}
export declare function materializeMatrixLike(src: MatrixLike): JabrMatrix;
/**
 * Plain descriptor of a dense operand's logical values, for native calls that
 * take no op flag. A transposed view is its base descriptor with rows/cols
 * and layout swapped (no copy); conjugation is the identity for real dtypes,
 * and a conjugated complex input is copied. A conjugated complex output
 * cannot be written in place and is rejected.
 */
export declare function plainDenseRef(src: MatrixLike, what: string, output?: boolean): MatRef;
export interface TriInfo {
    ref: MatRef;
    upper: boolean;
    unit: boolean;
    transpose: boolean;
    conj: boolean;
}
export declare class TriangularView extends MatrixLike {
    readonly _base: MatrixLike;
    readonly isUpper: boolean;
    readonly unit: boolean;
    readonly rows: number;
    readonly cols: number;
    readonly dtype: Dtype;
    readonly layout: LayoutCode;
    constructor(base: MatrixLike, upper: boolean, unit: boolean);
    _kind(): "tri";
    _denseInfo(): DenseInfo;
    _resolveTri(): TriInfo;
    _inTriangle(i: number, j: number): boolean;
    get(i: number, j: number): number | Complex;
    set(i: number, j: number, value: ScalarValue): this;
    copy(): MatrixLike;
    toArray(): any[];
    transpose(): MatrixLike;
    adjoint(): MatrixLike;
    conj(): MatrixLike;
}
export interface SymInfo {
    ref: MatRef;
    upper: boolean;
    herm: boolean;
    conjA: boolean;
}
export declare class SymmetricView extends MatrixLike {
    readonly _base: MatrixLike;
    readonly isUpper: boolean;
    readonly isHermitian: boolean;
    readonly rows: number;
    readonly cols: number;
    readonly dtype: Dtype;
    readonly layout: LayoutCode;
    constructor(base: MatrixLike, upper: boolean, herm: boolean);
    _kind(): "sym";
    _denseInfo(): DenseInfo;
    _resolveSym(): SymInfo;
    _inTriangle(i: number, j: number): boolean;
    get(i: number, j: number): number | Complex;
    set(i: number, j: number, value: ScalarValue): this;
    copy(): MatrixLike;
    toArray(): any[];
    transpose(): MatrixLike;
    adjoint(): MatrixLike;
    conj(): MatrixLike;
}
export declare class JabrVector {
    readonly length: number;
    readonly dtype: Dtype;
    readonly data: RealTypedArray;
    readonly offset: number;
    readonly inc: number;
    _jabr?: JabrOwner;
    constructor(...args: any[]);
    get size(): number;
    get shape(): [number];
    get ndim(): number;
    get T(): JabrVector;
    tolist(): any[];
    astype(dtype: Dtype): JabrVector;
    conjugate(): JabrVector;
    conj(): JabrVector;
    ravel(): JabrVector;
    flatten(): JabrVector;
    dot(other: MatrixLike | JabrVector | ArrayLike<any>): any;
    matmul(other: MatrixLike | JabrVector | ArrayLike<any>, opts?: any): any;
    _vecRef(): VecRef;
    _componentOffset(i: number): number;
    get(i: number): number | Complex;
    set(i: number, value: ScalarValue): this;
    copy(): JabrVector;
    toArray(): any[];
    toTypedArray(): RealTypedArray;
    storage(): RealTypedArray;
    get typedArray(): RealTypedArray;
}
export declare function allocateVector(length: number, dtype?: Dtype, owner?: JabrOwner): JabrVector;
export declare function copyAsDtypeMatrix(src: MatrixLike, dtype: Dtype, owner?: JabrOwner): JabrMatrix;
export declare function copyAsDtypeVector(src: JabrVector | ArrayLike<number | Complex>, dtype: Dtype, owner?: JabrOwner): JabrVector;
