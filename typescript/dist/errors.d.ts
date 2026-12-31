/** Exceptions raised by the Jabr wrapper and the libjabr C ABI. */
export declare class JabrError extends Error {
    constructor(message: string);
}
/**
 * No native backend is available (no libjabr was found, or Koffi is not
 * installed). The "auto" target falls back to WASM only on this error; any
 * other error (a bad setting, a library that fails to load) is reported.
 */
export declare class NativeUnavailable extends JabrError {
}
export declare class DimensionMismatch extends JabrError {
}
export declare class InvalidArgument extends JabrError {
}
export declare class InvalidThreadCount extends InvalidArgument {
}
export declare class OutOfMemory extends JabrError {
}
export declare class LinAlgError extends JabrError {
    /** 1-based pivot index from libjabr, or 0 when unknown. */
    info: number;
    constructor(message: string, info?: number);
}
export declare class SingularError extends LinAlgError {
}
export declare class PosDefError extends LinAlgError {
}
/** An eigenvalue or SVD iteration did not converge. */
export declare class ConvergenceError extends LinAlgError {
}
export declare function statusName(code: number): string;
export declare function errorFromStatus(code: number, what: string, info?: number): JabrError;
export declare function checkStatus(code: number, what: string, info?: number): void;
