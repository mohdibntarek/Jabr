/** Packed symmetric, Hermitian and triangular matrices (BLAS column packing). */
import { type Complex, type Dtype, type ScalarValue } from "./types.js";
import { MatrixLike } from "./matrix.js";
export declare function packedLength(n: number): number;
export declare function packedDataFromArray(raw: readonly unknown[], dtype: Dtype): Float32Array | Float64Array;
export declare class PackedMatrix extends MatrixLike {
    readonly n: number;
    readonly dtype: Dtype;
    readonly isUpper: boolean;
    readonly unit: boolean;
    readonly _herm: boolean;
    readonly _tri: boolean;
    readonly data: Float32Array | Float64Array;
    readonly offset: number;
    readonly layout: 0;
    constructor(kind: "sym" | "herm" | "tri", source: any, options?: {
        dtype?: Dtype;
        uplo?: "U" | "L" | boolean;
        upper?: boolean;
        unit?: boolean;
        data?: Float32Array | Float64Array | ArrayLike<number>;
        n?: number;
        offset?: number;
    });
    get rows(): number;
    get cols(): number;
    _kind(): "packed-sym" | "packed-herm" | "packed-tri";
    _denseInfo(): never;
    _inStoredTriangle(i: number, j: number): boolean;
    _checkIndex(i: number, j: number): void;
    get(i: number, j: number): number | Complex;
    set(i: number, j: number, value: ScalarValue): this;
    storage(): Float32Array | Float64Array;
    toMatrix(): MatrixLike;
    copy(): MatrixLike;
    toArray(): any[];
    transpose(): MatrixLike;
    adjoint(): MatrixLike;
    conj(): MatrixLike;
}
export declare class PackedSymmetric extends PackedMatrix {
    constructor(source: any, options?: any);
}
export declare class PackedHermitian extends PackedMatrix {
    constructor(source: any, options?: any);
}
export declare class PackedTriangular extends PackedMatrix {
    constructor(source: any, options?: any);
}
export declare function isPacked(value: unknown): value is PackedMatrix;
export declare function rankUpdate(owner: any, P: any, x: any, yOrOptions?: any, maybeOptions?: any): any;
