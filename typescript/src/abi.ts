/**
 * Low-level bridge to the libjabr C ABI.
 *
 * Two runtimes share one ABI surface:
 *  - `WasmRuntime` loads the standalone WASI-compiled `jabr.wasm` (frontend /
 *    any JavaScript runtime, including browsers and workers). Matrix buffers
 *    are allocated in the module's linear memory through `jabr_wasm_alloc`.
 *  - `NativeRuntime` loads the host `libjabr` shared library through Koffi
 *    (backend / Node.js and N-API compatible runtimes) and passes JS typed
 *    arrays to the C ABI without copying them.
 *
 * Both expose the same `invoke(tag, name, args, ret)` interface, so all
 * higher-level matrix, BLAS and factorization code is shared.
 */

import {
  type Dtype,
  type LayoutCode,
  type MatRef,
  type RealTypedArray,
  type ScalarValue,
  type SparseCscRef,
  type VecRef,
  type WsHandle,
  componentBytes,
  components,
  elementBytes,
  isComplex,
  makeRealArray,
  makeScalarArray,
  readScalarAt,
  realBytes,
  realTypedArrayFor,
  toComplex,
  typedArrayFor,
  writeScalarAt,
  realScalarValue,
} from "./types.js";
import {
  checkStatus,
  errorFromStatus,
  InvalidArgument,
  JabrError,
  NativeUnavailable,
} from "./errors.js";

export type Dir = "in" | "out" | "inout";
export type RetKind = "i32" | "void" | "usize" | "ptr";

export type Arg =
  | { kind: "ws"; value: WsHandle }
  | { kind: "ptr"; value: any }
  | { kind: "mat"; value: MatRef | null; dir?: Dir; _tag?: Dtype }
  | { kind: "vec"; value: VecRef | null; dir?: Dir; _tag?: Dtype }
  | { kind: "sparse"; value: SparseCscRef | null; _tag?: Dtype }
  | { kind: "scalar"; value: ScalarValue; tag: Dtype }
  | { kind: "scalarOut"; tag: Dtype }
  | { kind: "scalarInout"; value: ScalarValue; tag: Dtype }
  | { kind: "realOut"; tag: Dtype }
  | { kind: "realInout"; value: number; tag: Dtype }
  | { kind: "sizeOut" }
  | { kind: "ptrOut" }
  | { kind: "sizeArray"; count: number; dir?: Dir; value?: ArrayLike<number> }
  | {
      kind: "typedArray";
      tag: Dtype;
      count: number;
      dir?: Dir;
      value?: RealTypedArray | ArrayLike<number>;
    }
  | {
      kind: "realArray";
      tag: Dtype;
      count: number;
      dir?: Dir;
      value?: RealTypedArray | ArrayLike<number>;
    }
  | { kind: "u8Array"; count: number; dir?: Dir; value?: Uint8Array | ArrayLike<number> }
  | { kind: "int"; value: number }
  | { kind: "size"; value: number }
  | { kind: "cstr"; value: string };

export interface InvokeResult {
  value: any;
  outs: any[];
}

export interface Runtime {
  readonly target: "frontend" | "backend";
  readonly libraryPath?: string;
  readonly isWasm: boolean;
  invoke(tag: string, name: string, args: Arg[], ret: RetKind): InvokeResult;
  invokeGlobal(name: string, args: Arg[], ret: RetKind): InvokeResult;
  hasType(tag: string): boolean;
  scalarSize(tag: string): number;
  scalarAlign(tag: string): number;
  destroy(): void;
}

function dirOf(dir: Dir | undefined, fallback: Dir = "in"): Dir {
  return dir ?? fallback;
}

function joinsOut(dir: Dir): boolean {
  return dir === "out" || dir === "inout";
}

function joinsIn(dir: Dir): boolean {
  return dir === "in" || dir === "inout";
}

/**
 * Koffi hands a typed array's memory straight to libjabr, so the array must
 * cover every component the C side will touch.  Checked at call time: a typed
 * array over a resizable or transferred ArrayBuffer can shrink after the
 * Jabr object wrapping it was validated.
 */
function checkSpan(data: ArrayLike<unknown>, needed: number, what: string): void {
  if (!Number.isSafeInteger(needed) || needed < 0 || data.length < needed) {
    throw new JabrError(
      `${what} buffer has ${data.length} components, need ${needed} (was it resized or transferred?)`,
    );
  }
}

function nonNegInt(v: number, what: string): number {
  if (!Number.isSafeInteger(v) || v < 0) {
    throw new JabrError(`internal: ${what} must be a non-negative integer, got ${v}`);
  }
  return v;
}

// ---------------------------------------------------------------------------
// WebAssembly / WASI runtime
// ---------------------------------------------------------------------------

export interface WasmExports {
  memory: WebAssembly.Memory;
  jabr_version: () => number;
  jabr_has_type: (ptr: number) => number;
  jabr_scalar_size: (ptr: number) => number;
  jabr_scalar_align: (ptr: number) => number;
  jabr_wasm_alloc?: (size: number) => number;
  jabr_wasm_free?: (ptr: number, size: number) => void;
  [name: string]: any;
}

export class WasmRuntime implements Runtime {
  readonly target = "frontend" as const;
  readonly isWasm = true;
  readonly exports: WasmExports;
  private encoder = new TextEncoder();
  private decoder = new TextDecoder();

  constructor(instance: WebAssembly.Instance) {
    const exports = instance.exports as unknown as WasmExports;
    if (!exports.memory) throw new JabrError("WASM module does not export memory");
    if (
      typeof exports.jabr_wasm_alloc !== "function" ||
      typeof exports.jabr_wasm_free !== "function"
    ) {
      throw new JabrError(
        "WASM module is missing jabr_wasm_alloc/jabr_wasm_free (rebuild with `zig build wasi`)",
      );
    }
    this.exports = exports;
  }

  get version(): number {
    return Number(this.exports.jabr_version());
  }

  private alloc(size: number): number {
    if (size <= 0) return 0;
    const ptr = Number(this.exports.jabr_wasm_alloc!(size));
    if (!ptr) throw new JabrError(`WASM allocation of ${size} bytes failed`);
    return ptr;
  }

  private free(ptr: number, size: number): void {
    if (ptr && size > 0) this.exports.jabr_wasm_free!(ptr, size);
  }

  private writeBytes(ptr: number, src: ArrayBufferView, srcByteOffset = 0, length?: number): void {
    const len = length ?? src.byteLength - srcByteOffset;
    if (len <= 0) return;
    const dst = new Uint8Array(this.exports.memory.buffer, ptr, len);
    const srcBytes = new Uint8Array(src.buffer, src.byteOffset + srcByteOffset, len);
    dst.set(srcBytes);
  }

  private readBytes(ptr: number, len: number): Uint8Array {
    if (len <= 0) return new Uint8Array(0);
    return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
  }

  private writeMatrixDescriptor(
    ptr: number,
    dataPtr: number,
    rows: number,
    cols: number,
    ld: number,
    layout: LayoutCode,
  ): void {
    const dv = new DataView(this.exports.memory.buffer, ptr, 20);
    dv.setUint32(0, dataPtr, true);
    dv.setUint32(4, rows, true);
    dv.setUint32(8, cols, true);
    dv.setUint32(12, ld, true);
    dv.setInt32(16, layout, true);
  }

  private writeVectorDescriptor(ptr: number, dataPtr: number, len: number, inc: number): void {
    const dv = new DataView(this.exports.memory.buffer, ptr, 12);
    dv.setUint32(0, dataPtr, true);
    dv.setUint32(4, len, true);
    dv.setInt32(8, inc, true);
  }

  private readScalar(ptr: number, tag: Dtype): number | { re: number; im: number } {
    const dv = new DataView(this.exports.memory.buffer, ptr, elementBytes(tag));
    if (componentBytes(tag) === 4) {
      if (isComplex(tag)) {
        return { re: dv.getFloat32(0, true), im: dv.getFloat32(4, true) };
      }
      return dv.getFloat32(0, true);
    }
    if (isComplex(tag)) {
      return { re: dv.getFloat64(0, true), im: dv.getFloat64(8, true) };
    }
    return dv.getFloat64(0, true);
  }

  private writeScalar(ptr: number, tag: Dtype, value: ScalarValue): void {
    const dv = new DataView(this.exports.memory.buffer, ptr, elementBytes(tag));
    if (componentBytes(tag) === 4) {
      if (isComplex(tag)) {
        const c = toComplex(value);
        dv.setFloat32(0, c.re, true);
        dv.setFloat32(4, c.im, true);
      } else {
        dv.setFloat32(0, realScalarValue(tag, value), true);
      }
    } else if (isComplex(tag)) {
      const c = toComplex(value);
      dv.setFloat64(0, c.re, true);
      dv.setFloat64(8, c.im, true);
    } else {
      dv.setFloat64(0, realScalarValue(tag, value), true);
    }
  }

  private readReal(ptr: number, tag: Dtype): number {
    const dv = new DataView(this.exports.memory.buffer, ptr, realBytes(tag));
    return realBytes(tag) === 4 ? dv.getFloat32(0, true) : dv.getFloat64(0, true);
  }

  private writeReal(ptr: number, tag: Dtype, value: number): void {
    const dv = new DataView(this.exports.memory.buffer, ptr, realBytes(tag));
    if (realBytes(tag) === 4) dv.setFloat32(0, value, true);
    else dv.setFloat64(0, value, true);
  }

  private invokeWith(fn: (...args: number[]) => any, args: Arg[], ret: RetKind): InvokeResult {
    const callArgs: number[] = [];
    const cleanups: Array<() => void> = [];
    const readers: Array<() => any> = [];
    const outs: any[] = [];

    const pushOut = (reader: () => any) => {
      outs.push(undefined);
      const idx = outs.length - 1;
      readers.push(() => {
        outs[idx] = reader();
      });
    };

    try {
      for (const arg of args) {
        switch (arg.kind) {
          case "ws":
            callArgs.push(Number(arg.value));
            break;
          case "ptr":
            callArgs.push(Number(arg.value ?? 0));
            break;
          case "int":
            callArgs.push(arg.value | 0);
            break;
          case "size":
            callArgs.push(arg.value >>> 0);
            break;
          case "cstr": {
            const bytes = this.encoder.encode(arg.value + "\0");
            const ptr = this.alloc(bytes.length);
            this.writeBytes(ptr, bytes);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes.length));
            break;
          }
          case "mat": {
            if (arg.value === null) {
              callArgs.push(0);
              break;
            }
            const ref = arg.value;
            const dir = dirOf(arg.dir);
            const tag = arg._tag;
            if (!tag) throw new JabrError("internal: matrix argument missing dtype");
            const eb = elementBytes(tag);
            const bytesPerElem = eb;
            const comps = components(tag);
            const span =
              ref.rows === 0 || ref.cols === 0
                ? 0
                : ref.layout === 0
                  ? (ref.rows - 1) * ref.ld + ref.cols
                  : (ref.cols - 1) * ref.ld + ref.rows;
            const dataLen = span * bytesPerElem;
            const dataPtr = this.alloc(dataLen);
            const descPtr = this.alloc(20);
            callArgs.push(descPtr);
            if (dataLen > 0) {
              const dst = new Uint8Array(this.exports.memory.buffer, dataPtr, dataLen);
              if (joinsIn(dir)) {
                const src = new Uint8Array(
                  ref.data.buffer,
                  ref.data.byteOffset + ref.offset * eb,
                  dataLen,
                );
                dst.set(src);
              } else {
                dst.fill(0);
              }
            }
            this.writeMatrixDescriptor(descPtr, dataPtr, ref.rows, ref.cols, ref.ld, ref.layout);
            if (joinsOut(dir)) {
              readers.push(() => {
                if (dataLen > 0) {
                  const dst = new Uint8Array(
                    ref.data.buffer,
                    ref.data.byteOffset + ref.offset * eb,
                    dataLen,
                  );
                  dst.set(this.readBytes(dataPtr, dataLen));
                }
              });
            }
            cleanups.push(() => this.free(descPtr, 20));
            cleanups.push(() => this.free(dataPtr, dataLen));
            break;
          }
          case "sparse": {
            if (arg.value === null) {
              callArgs.push(0);
              break;
            }
            const ref = arg.value;
            const tag = arg._tag;
            if (!tag) throw new JabrError("internal: sparse argument missing dtype");
            // Checked before allocating so a short (resized or transferred)
            // buffer leaks no WASM memory and never reaches libjabr, exactly
            // as the native backend checks it.
            nonNegInt(ref.rows, "sparse rows");
            nonNegInt(ref.cols, "sparse cols");
            nonNegInt(ref.nnz, "sparse nnz");
            checkSpan(ref.data, ref.nnz * components(tag), "sparse values");
            checkSpan(ref.colptr, ref.cols + 1, "sparse colptr");
            checkSpan(ref.rowval, ref.nnz, "sparse rowval");
            const dataLen = ref.nnz * elementBytes(tag);
            const colptrBytes = (ref.cols + 1) * 4;
            const rowvalBytes = ref.nnz * 4;
            const dataPtr = this.alloc(dataLen);
            const colptrPtr = this.alloc(colptrBytes);
            const rowvalPtr = this.alloc(rowvalBytes);
            const descPtr = this.alloc(24);
            callArgs.push(descPtr);
            if (dataLen > 0) {
              const dst = new Uint8Array(this.exports.memory.buffer, dataPtr, dataLen);
              dst.set(new Uint8Array(ref.data.buffer, ref.data.byteOffset, dataLen));
            }
            if (colptrBytes > 0) {
              const view = new Uint32Array(this.exports.memory.buffer, colptrPtr, ref.cols + 1);
              for (let i = 0; i <= ref.cols; i++) view[i] = Number(ref.colptr[i]) >>> 0;
            }
            if (rowvalBytes > 0) {
              const view = new Uint32Array(this.exports.memory.buffer, rowvalPtr, ref.nnz);
              for (let i = 0; i < ref.nnz; i++) view[i] = Number(ref.rowval[i]) >>> 0;
            }
            const dv = new DataView(this.exports.memory.buffer, descPtr, 24);
            dv.setUint32(0, dataPtr, true);
            dv.setUint32(4, colptrPtr, true);
            dv.setUint32(8, rowvalPtr, true);
            dv.setUint32(12, ref.rows, true);
            dv.setUint32(16, ref.cols, true);
            dv.setUint32(20, ref.nnz, true);
            cleanups.push(() => this.free(descPtr, 24));
            cleanups.push(() => this.free(dataPtr, dataLen));
            cleanups.push(() => this.free(colptrPtr, colptrBytes));
            cleanups.push(() => this.free(rowvalPtr, rowvalBytes));
            break;
          }
          case "vec": {
            if (arg.value === null) {
              callArgs.push(0);
              break;
            }
            const ref = arg.value;
            const tag = arg._tag;
            if (!tag) throw new JabrError("internal: vector argument missing dtype");
            const eb = elementBytes(tag);
            const dir = dirOf(arg.dir);
            const span = ref.len === 0 ? 0 : (ref.len - 1) * Math.abs(ref.inc) + 1;
            const dataLen = span * eb;
            const dataPtr = this.alloc(dataLen);
            const descPtr = this.alloc(12);
            callArgs.push(descPtr);
            if (dataLen > 0) {
              const dst = new Uint8Array(this.exports.memory.buffer, dataPtr, dataLen);
              if (joinsIn(dir)) {
                const src = new Uint8Array(
                  ref.data.buffer,
                  ref.data.byteOffset + ref.offset * eb,
                  dataLen,
                );
                dst.set(src);
              } else {
                dst.fill(0);
              }
            }
            this.writeVectorDescriptor(descPtr, dataPtr, ref.len, ref.inc);
            if (joinsOut(dir)) {
              readers.push(() => {
                if (dataLen > 0) {
                  const dst = new Uint8Array(
                    ref.data.buffer,
                    ref.data.byteOffset + ref.offset * eb,
                    dataLen,
                  );
                  dst.set(this.readBytes(dataPtr, dataLen));
                }
              });
            }
            cleanups.push(() => this.free(descPtr, 12));
            cleanups.push(() => this.free(dataPtr, dataLen));
            break;
          }
          case "scalar": {
            const bytes = elementBytes(arg.tag);
            const ptr = this.alloc(bytes);
            this.writeScalar(ptr, arg.tag, arg.value);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            break;
          }
          case "scalarOut": {
            const bytes = elementBytes(arg.tag);
            const ptr = this.alloc(bytes);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            pushOut(() => this.readScalar(ptr, arg.tag));
            break;
          }
          case "scalarInout": {
            const bytes = elementBytes(arg.tag);
            const ptr = this.alloc(bytes);
            this.writeScalar(ptr, arg.tag, arg.value);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            pushOut(() => this.readScalar(ptr, arg.tag));
            break;
          }
          case "realOut": {
            const bytes = realBytes(arg.tag);
            const ptr = this.alloc(bytes);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            pushOut(() => this.readReal(ptr, arg.tag));
            break;
          }
          case "realInout": {
            const bytes = realBytes(arg.tag);
            const ptr = this.alloc(bytes);
            this.writeReal(ptr, arg.tag, arg.value);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            pushOut(() => this.readReal(ptr, arg.tag));
            break;
          }
          case "sizeOut": {
            const bytes = 4;
            const ptr = this.alloc(bytes);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            pushOut(() =>
              Number(new DataView(this.exports.memory.buffer, ptr, 4).getUint32(0, true)),
            );
            break;
          }
          case "ptrOut": {
            const bytes = 4;
            const ptr = this.alloc(bytes);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            pushOut(() =>
              Number(new DataView(this.exports.memory.buffer, ptr, 4).getUint32(0, true)),
            );
            break;
          }
          case "sizeArray": {
            const dir = dirOf(arg.dir);
            const bytes = arg.count * 4;
            const ptr = this.alloc(bytes);
            if (joinsIn(dir) && arg.value) {
              const view = new Uint32Array(this.exports.memory.buffer, ptr, arg.count);
              for (let i = 0; i < arg.count; i++) view[i] = Number(arg.value[i] ?? 0) >>> 0;
            } else if (arg.count > 0) {
              new Uint8Array(this.exports.memory.buffer, ptr, bytes).fill(0);
            }
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            if (joinsOut(dir)) {
              pushOut(() => {
                const view = new Uint32Array(this.exports.memory.buffer, ptr, arg.count);
                return Array.from(view);
              });
            }
            break;
          }
          case "typedArray": {
            const dir = dirOf(arg.dir);
            const eb = elementBytes(arg.tag);
            const comps = components(arg.tag);
            const bytes = arg.count * eb;
            const ptr = this.alloc(bytes);
            const provided = arg.value;
            let target: RealTypedArray;
            if (provided instanceof Float32Array || provided instanceof Float64Array) {
              target = provided;
            } else {
              target = new (typedArrayFor(arg.tag))(arg.count * comps);
              if (provided) {
                for (let i = 0; i < target.length && i < provided.length; i++) {
                  target[i] = Number(provided[i]);
                }
              }
            }
            if (joinsIn(dir) && bytes > 0) {
              this.writeBytes(ptr, target, 0, bytes);
            }
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            if (joinsOut(dir)) {
              pushOut(() => {
                if (bytes > 0) {
                  const src = this.readBytes(ptr, bytes);
                  new Uint8Array(target.buffer, target.byteOffset, bytes).set(src);
                }
                return target;
              });
            }
            break;
          }
          case "realArray": {
            const dir = dirOf(arg.dir);
            const rb = realBytes(arg.tag);
            const bytes = arg.count * rb;
            const ptr = this.alloc(bytes);
            const provided = arg.value;
            let target: RealTypedArray;
            const Ctor = realTypedArrayFor(arg.tag);
            if (provided instanceof Ctor) {
              target = provided as RealTypedArray;
            } else {
              target = new Ctor(arg.count) as RealTypedArray;
              if (provided) {
                for (let i = 0; i < target.length && i < provided.length; i++) {
                  target[i] = Number(provided[i]);
                }
              }
            }
            if (joinsIn(dir) && bytes > 0) {
              this.writeBytes(ptr, target, 0, bytes);
            }
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            if (joinsOut(dir)) {
              pushOut(() => {
                if (bytes > 0) {
                  const src = this.readBytes(ptr, bytes);
                  new Uint8Array(target.buffer, target.byteOffset, bytes).set(src);
                }
                return target;
              });
            }
            break;
          }
          case "u8Array": {
            const dir = dirOf(arg.dir);
            const bytes = arg.count;
            const ptr = this.alloc(bytes);
            const provided = arg.value;
            let target: Uint8Array;
            if (provided instanceof Uint8Array) target = provided;
            else {
              target = new Uint8Array(arg.count);
              if (provided) {
                for (let i = 0; i < target.length && i < provided.length; i++)
                  target[i] = Number(provided[i]);
              }
            }
            if (joinsIn(dir) && bytes > 0) this.writeBytes(ptr, target);
            callArgs.push(ptr);
            cleanups.push(() => this.free(ptr, bytes));
            if (joinsOut(dir)) {
              pushOut(() => {
                if (bytes > 0) target.set(this.readBytes(ptr, bytes));
                return target;
              });
            }
            break;
          }
          default: {
            const _exhaustive: never = arg;
            throw new JabrError(`internal: unknown argument kind ${JSON.stringify(_exhaustive)}`);
          }
        }
      }

      const raw = fn(...callArgs);
      for (const reader of readers) reader();
      let value: any = raw;
      if (ret === "void") value = 0;
      else if (ret === "i32" || ret === "usize" || ret === "ptr") value = Number(raw);
      return { value, outs };
    } finally {
      for (const cleanup of cleanups) {
        try {
          cleanup();
        } catch {
          // best effort cleanup
        }
      }
    }
  }

  invoke(tag: string, name: string, args: Arg[], ret: RetKind): InvokeResult {
    const fn = this.exports[`jabr_${tag}_${name}`];
    if (typeof fn !== "function") {
      throw new JabrError(
        `WASM module does not export jabr_${tag}_${name}; rebuild jabr.wasm with the needed -Dtypes`,
      );
    }
    return this.invokeWith(fn, args, ret);
  }

  invokeGlobal(name: string, args: Arg[], ret: RetKind): InvokeResult {
    const fn = this.exports[name];
    if (typeof fn !== "function") throw new JabrError(`WASM module does not export ${name}`);
    return this.invokeWith(fn, args, ret);
  }

  hasType(tag: string): boolean {
    const res = this.invokeGlobal("jabr_has_type", [{ kind: "cstr", value: tag }], "i32");
    return Number(res.value) !== 0;
  }

  scalarSize(tag: string): number {
    return Number(
      this.invokeGlobal("jabr_scalar_size", [{ kind: "cstr", value: tag }], "usize").value,
    );
  }

  scalarAlign(tag: string): number {
    return Number(
      this.invokeGlobal("jabr_scalar_align", [{ kind: "cstr", value: tag }], "usize").value,
    );
  }

  destroy(): void {
    // Module memory is released with the instance; nothing to do.
  }
}

// ---------------------------------------------------------------------------
// Native / Koffi runtime
// ---------------------------------------------------------------------------

interface KoffiState {
  koffi: any;
  matName: string;
  vecName: string;
  sparseName: string;
  Mat: any;
  Vec: any;
  SparseCsc: any;
}

let koffiState: KoffiState | null = null;

export async function getKoffi(): Promise<KoffiState> {
  if (koffiState) return koffiState;
  let imported: any;
  try {
    // Use a variable specifier so browser bundlers do not try to include the
    // optional Node-only native dependency in frontend builds.
    const specifier = "koffi";
    imported = await import(/* @vite-ignore */ specifier);
  } catch (err) {
    throw new NativeUnavailable(
      "Backend mode needs Koffi to call the native libjabr C ABI. " +
        "Install it with your package manager (npm/pnpm/yarn/bun add koffi), " +
        "or use { target: 'frontend' } to load the standalone WASI module.",
    );
  }
  const koffi = imported.default ?? imported;
  // Unique names avoid clashes if several copies of this module share one
  // Node process.
  const nonce = Math.random().toString(36).slice(2, 10);
  const matName = `jabr_matrix_${nonce}`;
  const vecName = `jabr_vector_${nonce}`;
  const sparseName = `jabr_sparse_csc_${nonce}`;
  const Mat = koffi.struct(matName, {
    data: "void *",
    rows: "size_t",
    cols: "size_t",
    ld: "size_t",
    layout: "int",
  });
  const Vec = koffi.struct(vecName, {
    data: "void *",
    len: "size_t",
    inc: "intptr_t",
  });
  const SparseCsc = koffi.struct(sparseName, {
    data: "void *",
    colptr: "size_t *",
    rowval: "size_t *",
    rows: "size_t",
    cols: "size_t",
    nnz: "size_t",
  });
  koffiState = { koffi, matName, vecName, sparseName, Mat, Vec, SparseCsc };
  return koffiState;
}

function pointerSizeClass(koffi: any): any {
  return koffi.sizeof("size_t") === 8 ? BigUint64Array : Uint32Array;
}

export class NativeRuntime implements Runtime {
  readonly target = "backend" as const;
  readonly isWasm = false;
  readonly libraryPath: string;
  private state: KoffiState;
  private lib: any;
  private functions = new Map<string, any>();

  private constructor(state: KoffiState, lib: any, libraryPath: string) {
    this.state = state;
    this.lib = lib;
    this.libraryPath = libraryPath;
  }

  static async load(libraryPath: string): Promise<NativeRuntime> {
    const state = await getKoffi();
    let lib: any;
    try {
      lib = state.koffi.load(libraryPath);
    } catch (err: any) {
      throw new JabrError(`Could not load libjabr at ${libraryPath}: ${err?.message ?? err}`);
    }
    return new NativeRuntime(state, lib, libraryPath);
  }

  private koffiPointerType(tag: Dtype, real = false): string {
    if (real) return realBytes(tag) === 4 ? "float" : "double";
    return componentBytes(tag) === 4 ? "float" : "double";
  }

  private argSignature(arg: Arg): string {
    const { matName, vecName, sparseName } = this.state;
    switch (arg.kind) {
      case "ws":
      case "ptr":
        return "void *";
      case "int":
        return "int";
      case "size":
        return "size_t";
      case "cstr":
        return "const char *";
      case "mat":
        return `${matName} *`;
      case "vec":
        return `${vecName} *`;
      case "sparse":
        return `${sparseName} *`;
      case "scalar":
        return `${this.koffiPointerType(arg.tag)} *`;
      case "scalarOut":
        return `_Out_ ${this.koffiPointerType(arg.tag)} *`;
      case "scalarInout":
        return `_Inout_ ${this.koffiPointerType(arg.tag)} *`;
      case "realOut":
        return `_Out_ ${this.koffiPointerType(arg.tag, true)} *`;
      case "realInout":
        return `_Inout_ ${this.koffiPointerType(arg.tag, true)} *`;
      case "sizeOut":
        return "_Out_ size_t *";
      case "ptrOut":
        return "_Out_ void **";
      case "sizeArray": {
        const dir = dirOf(arg.dir);
        if (dir === "out") return "_Out_ size_t *";
        if (dir === "inout") return "_Inout_ size_t *";
        return "size_t *";
      }
      case "typedArray": {
        const dir = dirOf(arg.dir);
        const base = `${this.koffiPointerType(arg.tag)} *`;
        if (dir === "out") return `_Out_ ${base}`;
        if (dir === "inout") return `_Inout_ ${base}`;
        return base;
      }
      case "realArray": {
        const dir = dirOf(arg.dir);
        const base = `${this.koffiPointerType(arg.tag, true)} *`;
        if (dir === "out") return `_Out_ ${base}`;
        if (dir === "inout") return `_Inout_ ${base}`;
        return base;
      }
      case "u8Array": {
        const dir = dirOf(arg.dir);
        if (dir === "out") return "_Out_ uint8_t *";
        if (dir === "inout") return "_Inout_ uint8_t *";
        return "uint8_t *";
      }
      default: {
        const _exhaustive: never = arg;
        throw new JabrError(`internal: unknown arg kind ${JSON.stringify(_exhaustive)}`);
      }
    }
  }

  private retSignature(ret: RetKind): string {
    switch (ret) {
      case "i32":
        return "int";
      case "void":
        return "void";
      case "usize":
        return "size_t";
      case "ptr":
        return "void *";
    }
  }

  private getFunction(tagPrefix: string | null, name: string, args: Arg[], ret: RetKind): any {
    const fullName = tagPrefix ? `jabr_${tagPrefix}_${name}` : name;
    const key = fullName;
    const cached = this.functions.get(key);
    if (cached) return cached;
    const params = args.map((arg, i) => `${this.argSignature(arg)} p${i}`).join(", ");
    const proto = `${this.retSignature(ret)} ${fullName}(${params})`;
    let fn: any;
    try {
      fn = this.lib.func(proto);
    } catch (err: any) {
      throw new JabrError(`Could not bind ${fullName}: ${err?.message ?? err}`);
    }
    this.functions.set(key, fn);
    return fn;
  }

  private invokeWith(
    tagPrefix: string | null,
    name: string,
    args: Arg[],
    ret: RetKind,
  ): InvokeResult {
    const fn = this.getFunction(tagPrefix, name, args, ret);
    const callArgs: any[] = [];
    const outs: any[] = [];
    const outReaders: Array<() => void> = [];
    const compsOf = (tag: Dtype) => components(tag);

    for (const arg of args) {
      switch (arg.kind) {
        case "ws":
        case "ptr":
          callArgs.push(arg.value ?? null);
          break;
        case "int":
        case "size":
          callArgs.push(arg.value);
          break;
        case "sparse": {
          if (arg.value === null) {
            callArgs.push(null);
            break;
          }
          const ref = arg.value;
          const tag = arg._tag;
          if (!tag) throw new JabrError("internal: sparse argument missing dtype");
          const comps = components(tag);
          nonNegInt(ref.rows, "sparse rows");
          nonNegInt(ref.cols, "sparse cols");
          nonNegInt(ref.nnz, "sparse nnz");
          checkSpan(ref.data, ref.nnz * comps, "sparse values");
          checkSpan(ref.colptr, ref.cols + 1, "sparse colptr");
          checkSpan(ref.rowval, ref.nnz, "sparse rowval");
          const Ctor = pointerSizeClass(this.state.koffi);
          const wide = Ctor === BigUint64Array;
          const cp = wide ? new BigUint64Array(ref.cols + 1) : new Uint32Array(ref.cols + 1);
          for (let i = 0; i <= ref.cols; i++) {
            const v = Number(ref.colptr[i]);
            if (wide) cp[i] = BigInt(v) as any;
            else cp[i] = v >>> 0;
          }
          const rv = wide ? new BigUint64Array(ref.nnz) : new Uint32Array(ref.nnz);
          for (let i = 0; i < ref.nnz; i++) {
            const v = Number(ref.rowval[i]);
            if (wide) rv[i] = BigInt(v) as any;
            else rv[i] = v >>> 0;
          }
          const data =
            ref.data.length === ref.nnz * comps ? ref.data : ref.data.subarray(0, ref.nnz * comps);
          callArgs.push({
            data,
            colptr: cp,
            rowval: rv,
            rows: ref.rows,
            cols: ref.cols,
            nnz: ref.nnz,
          });
          break;
        }
        case "cstr":
          callArgs.push(arg.value);
          break;
        case "mat": {
          if (arg.value === null) {
            callArgs.push(null);
            break;
          }
          const ref = arg.value;
          const tag = arg._tag;
          if (!tag) throw new JabrError("internal: matrix argument missing dtype");
          const rows = nonNegInt(ref.rows, "matrix rows");
          const cols = nonNegInt(ref.cols, "matrix cols");
          const offset = nonNegInt(ref.offset, "matrix offset");
          const ld = nonNegInt(ref.ld, "matrix ld");
          const span =
            rows === 0 || cols === 0
              ? 0
              : ref.layout === 0
                ? (rows - 1) * ld + cols
                : (cols - 1) * ld + rows;
          checkSpan(ref.data, (offset + span) * compsOf(tag), "matrix");
          const view = ref.data.subarray(offset * compsOf(tag));
          callArgs.push({
            data: view,
            rows: ref.rows,
            cols: ref.cols,
            ld: ref.ld,
            layout: ref.layout,
          });
          break;
        }
        case "vec": {
          if (arg.value === null) {
            callArgs.push(null);
            break;
          }
          const ref = arg.value;
          const tag = arg._tag;
          if (!tag) throw new JabrError("internal: vector argument missing dtype");
          const len = nonNegInt(ref.len, "vector length");
          const offset = nonNegInt(ref.offset, "vector offset");
          if (!Number.isSafeInteger(ref.inc)) {
            throw new JabrError(`internal: vector increment must be an integer, got ${ref.inc}`);
          }
          const span = len === 0 ? 0 : (len - 1) * Math.abs(ref.inc) + 1;
          checkSpan(ref.data, (offset + span) * compsOf(tag), "vector");
          const view = ref.data.subarray(offset * compsOf(tag));
          callArgs.push({ data: view, len: ref.len, inc: ref.inc });
          break;
        }
        case "scalar": {
          const buf = makeScalarArray(arg.tag, 1);
          writeScalarAt(buf, 0, arg.tag, arg.value);
          callArgs.push(buf);
          break;
        }
        case "scalarOut": {
          const buf = makeScalarArray(arg.tag, 1);
          callArgs.push(buf);
          const idx = outs.length;
          outs.push(undefined);
          outReaders.push(() => {
            outs[idx] = readScalarAt(buf, 0, arg.tag);
          });
          break;
        }
        case "scalarInout": {
          const buf = makeScalarArray(arg.tag, 1);
          writeScalarAt(buf, 0, arg.tag, arg.value);
          callArgs.push(buf);
          const idx = outs.length;
          outs.push(undefined);
          outReaders.push(() => {
            outs[idx] = readScalarAt(buf, 0, arg.tag);
          });
          break;
        }
        case "realOut": {
          const buf = makeRealArray(arg.tag, 1);
          callArgs.push(buf);
          const idx = outs.length;
          outs.push(undefined);
          outReaders.push(() => {
            outs[idx] = Number(buf[0]);
          });
          break;
        }
        case "realInout": {
          const buf = makeRealArray(arg.tag, 1);
          buf[0] = arg.value;
          callArgs.push(buf);
          const idx = outs.length;
          outs.push(undefined);
          outReaders.push(() => {
            outs[idx] = Number(buf[0]);
          });
          break;
        }
        case "sizeOut": {
          const Ctor = pointerSizeClass(this.state.koffi);
          const buf = Ctor === BigUint64Array ? new BigUint64Array(1) : new Uint32Array(1);
          callArgs.push(buf);
          const idx = outs.length;
          outs.push(undefined);
          outReaders.push(() => {
            outs[idx] = Number(buf[0]);
          });
          break;
        }
        case "ptrOut": {
          const holder = [null];
          callArgs.push(holder);
          const idx = outs.length;
          outs.push(undefined);
          outReaders.push(() => {
            outs[idx] = holder[0];
          });
          break;
        }
        case "sizeArray": {
          const dir = dirOf(arg.dir);
          const Ctor = pointerSizeClass(this.state.koffi);
          const buf =
            Ctor === BigUint64Array ? new BigUint64Array(arg.count) : new Uint32Array(arg.count);
          if (joinsIn(dir) && arg.value) {
            for (let i = 0; i < arg.count; i++) buf[i] = BigInt(Number(arg.value[i] ?? 0)) as any;
          }
          callArgs.push(buf);
          if (joinsOut(dir)) {
            const idx = outs.length;
            outs.push(undefined);
            outReaders.push(() => {
              const result = new Array<number>(arg.count);
              for (let i = 0; i < arg.count; i++) result[i] = Number(buf[i]);
              outs[idx] = result;
            });
          }
          break;
        }
        case "typedArray": {
          const dir = dirOf(arg.dir);
          const countComps = nonNegInt(arg.count, "array count") * components(arg.tag);
          let buf: RealTypedArray;
          if (arg.value instanceof typedArrayFor(arg.tag)) {
            buf = arg.value as RealTypedArray;
            checkSpan(buf, countComps, "array");
          } else {
            const Ctor = typedArrayFor(arg.tag);
            buf = new Ctor(countComps);
            if (arg.value) {
              for (let i = 0; i < buf.length && i < arg.value.length; i++)
                buf[i] = Number(arg.value[i]);
            }
          }
          callArgs.push(buf);
          if (joinsOut(dir)) {
            const idx = outs.length;
            outs.push(undefined);
            outReaders.push(() => {
              outs[idx] = buf;
            });
          }
          break;
        }
        case "realArray": {
          const dir = dirOf(arg.dir);
          let buf: RealTypedArray;
          const Ctor = realTypedArrayFor(arg.tag);
          if (arg.value instanceof Ctor) {
            buf = arg.value as RealTypedArray;
            checkSpan(buf, nonNegInt(arg.count, "array count"), "array");
          } else {
            buf = new Ctor(arg.count) as RealTypedArray;
            if (arg.value) {
              for (let i = 0; i < buf.length && i < arg.value.length; i++)
                buf[i] = Number(arg.value[i]);
            }
          }
          callArgs.push(buf);
          if (joinsOut(dir)) {
            const idx = outs.length;
            outs.push(undefined);
            outReaders.push(() => {
              outs[idx] = buf;
            });
          }
          break;
        }
        case "u8Array": {
          const dir = dirOf(arg.dir);
          let buf: Uint8Array;
          if (arg.value instanceof Uint8Array) {
            buf = arg.value;
            checkSpan(buf, nonNegInt(arg.count, "array count"), "array");
          } else {
            buf = new Uint8Array(arg.count);
            if (arg.value) {
              for (let i = 0; i < buf.length && i < arg.value.length; i++)
                buf[i] = Number(arg.value[i]);
            }
          }
          callArgs.push(buf);
          if (joinsOut(dir)) {
            const idx = outs.length;
            outs.push(undefined);
            outReaders.push(() => {
              outs[idx] = buf;
            });
          }
          break;
        }
        default: {
          const _exhaustive: never = arg;
          throw new JabrError(`internal: unknown arg kind ${JSON.stringify(_exhaustive)}`);
        }
      }
    }

    let value: any;
    try {
      value = fn(...callArgs);
    } catch (err: any) {
      throw new JabrError(
        `Native call ${tagPrefix ? `jabr_${tagPrefix}_` : ""}${name} failed: ${err?.message ?? err}`,
      );
    }
    for (const reader of outReaders) reader();
    if (ret === "void") value = 0;
    return { value, outs };
  }

  invoke(tag: string, name: string, args: Arg[], ret: RetKind): InvokeResult {
    return this.invokeWith(tag, name, args, ret);
  }

  invokeGlobal(name: string, args: Arg[], ret: RetKind): InvokeResult {
    return this.invokeWith(null, name, args, ret);
  }

  hasType(tag: string): boolean {
    try {
      return (
        Number(this.invokeGlobal("jabr_has_type", [{ kind: "cstr", value: tag }], "i32").value) !==
        0
      );
    } catch {
      return false;
    }
  }

  scalarSize(tag: string): number {
    return Number(
      this.invokeGlobal("jabr_scalar_size", [{ kind: "cstr", value: tag }], "usize").value,
    );
  }

  scalarAlign(tag: string): number {
    return Number(
      this.invokeGlobal("jabr_scalar_align", [{ kind: "cstr", value: tag }], "usize").value,
    );
  }

  destroy(): void {
    try {
      if (this.state.koffi.state_unload) this.state.koffi.unload?.(this.lib);
      else this.lib.unload?.();
    } catch {
      // ignore unload failures
    }
  }
}

// ---------------------------------------------------------------------------
// Output/input aliasing
// ---------------------------------------------------------------------------

/**
 * The byte footprint of one buffer argument: `count` elements of `elem`
 * bytes inside `[lo, hi)` of `buffer`; `offsets(visit)` walks the element
 * byte offsets relative to `start`.
 */
interface Footprint {
  buffer: ArrayBufferLike;
  start: number;
  lo: number;
  hi: number;
  elem: number;
  count: number;
  key: string;
  offsets(visit: (off: number) => void): void;
}

function isTypedView(v: unknown): v is RealTypedArray | Uint8Array {
  return ArrayBuffer.isView(v) && !(v instanceof DataView);
}

function contiguousFootprint(data: ArrayBufferView, n: number, kind: string): Footprint | null {
  const elem = (data as unknown as { BYTES_PER_ELEMENT: number }).BYTES_PER_ELEMENT;
  if (!(n > 0)) return null;
  const start = data.byteOffset;
  return {
    buffer: data.buffer,
    start,
    lo: start,
    hi: start + n * elem,
    elem,
    count: n,
    key: `${kind}${start}:${n}:${elem}`,
    offsets(visit) {
      for (let k = 0; k < n; k++) visit(k * elem);
    },
  };
}

function footprint(arg: Arg, tag: Dtype): Footprint | null {
  switch (arg.kind) {
    case "mat": {
      const ref = arg.value;
      if (!ref || !isTypedView(ref.data)) return null;
      const elem = elementBytes(arg._tag ?? tag);
      const { rows, cols, ld, layout } = ref;
      if (!(rows > 0 && cols > 0)) return null;
      const start = ref.data.byteOffset + ref.offset * elem;
      const [outer, inner] = layout === 0 ? [rows, cols] : [cols, rows];
      return {
        buffer: ref.data.buffer,
        start,
        lo: start,
        hi: start + ((outer - 1) * ld + inner) * elem,
        elem,
        count: rows * cols,
        key: `m${start}:${rows}:${cols}:${ld}:${layout}:${elem}`,
        offsets(visit) {
          for (let o = 0; o < outer; o++)
            for (let i = 0; i < inner; i++) visit((o * ld + i) * elem);
        },
      };
    }
    case "vec": {
      const ref = arg.value;
      if (!ref || !isTypedView(ref.data) || !(ref.len > 0)) return null;
      const elem = elementBytes(arg._tag ?? tag);
      // `offset` addresses the lowest element, also for a negative increment.
      const start = ref.data.byteOffset + ref.offset * elem;
      const step = Math.abs(ref.inc) * elem;
      const len = ref.len;
      return {
        buffer: ref.data.buffer,
        start,
        lo: start,
        hi: start + (len - 1) * step + elem,
        elem,
        count: len,
        key: `v${start}:${len}:${ref.inc}:${elem}`,
        offsets(visit) {
          for (let k = 0; k < len; k++) visit(k * step);
        },
      };
    }
    case "sparse": {
      const ref = arg.value;
      if (!ref || !isTypedView(ref.data) || !(ref.nnz > 0)) return null;
      return contiguousFootprint(ref.data, ref.nnz * components(arg._tag ?? tag), "s");
    }
    case "typedArray":
    case "realArray":
    case "u8Array":
    case "sizeArray": {
      if (!isTypedView(arg.value) || !(arg.count > 0)) return null;
      const n = arg.kind === "typedArray" ? arg.count * components(arg.tag) : arg.count;
      return contiguousFootprint(arg.value, Math.min(n, arg.value.length), "a");
    }
    default:
      return null;
  }
}

/** Whether two footprints share a byte (exact, not just overlapping spans). */
function footprintsOverlap(a: Footprint, b: Footprint): boolean {
  if (a.buffer !== b.buffer || a.hi <= b.lo || b.hi <= a.lo) return false;
  // Interleaved spans (e.g. two columns of a row-major matrix) can still be
  // disjoint: compare the element byte ranges inside the common span.
  const lo = Math.max(a.lo, b.lo);
  const hi = Math.min(a.hi, b.hi);
  const [small, big] = a.count <= b.count ? [a, b] : [b, a];
  const starts: number[] = [];
  small.offsets((off) => {
    const s = small.start + off;
    if (s + small.elem > lo && s < hi) starts.push(s);
  });
  if (starts.length === 0) return false;
  starts.sort((x, y) => x - y);
  let hit = false;
  big.offsets((off) => {
    if (hit) return;
    const s = big.start + off;
    const e = s + big.elem;
    if (e <= lo || s >= hi) return;
    // First small element not entirely before s; it intersects iff it starts before e.
    let l = 0;
    let h = starts.length;
    while (l < h) {
      const m = (l + h) >> 1;
      if (starts[m] + small.elem <= s) l = m + 1;
      else h = m;
    }
    if (l < starts.length && starts[l] < e) hit = true;
  });
  return hit;
}

/**
 * Calls whose output may be exactly the same view as an input: elementwise
 * Level-1 kernels, and square sparse solves (`b == x`, allowed by the C ABI).
 */
const SAME_VIEW_OK = new Set(["axpy", "axpby", "copy", "swap", "sparse_factor_solve"]);

/**
 * libjabr requires outputs not to overlap inputs or other outputs. The native
 * backend hands typed arrays to it directly, so two Jabr objects over one
 * buffer (a matrix and a view of it, a vector over a matrix's storage) would
 * silently compute garbage; this raises instead. The WebAssembly runtime,
 * which copies every argument, is checked too so both runtimes agree.
 */
function checkNoAliasing(name: string, tag: Dtype, args: Arg[]): void {
  let prints: (Footprint | null)[] | null = null;
  for (let i = 0; i < args.length; i++) {
    const dir = (args[i] as { dir?: Dir }).dir;
    if (dir !== "out" && dir !== "inout") continue;
    prints ??= args.map((x) => footprint(x, tag));
    const out = prints[i];
    if (!out) continue;
    for (let j = 0; j < args.length; j++) {
      const other = prints[j];
      if (j === i || !other || !footprintsOverlap(out, other)) continue;
      if (out.key === other.key && SAME_VIEW_OK.has(name)) continue;
      throw new InvalidArgument(
        `${name}: an output overlaps the memory of another argument (libjabr requires ` +
          "outputs not to alias inputs, and Jabr never copies silently); pass a " +
          "separate output, or copy the input explicitly first",
      );
    }
  }
}

// ---------------------------------------------------------------------------
// Typed ABI helpers shared by high-level code
// ---------------------------------------------------------------------------

export interface CallOptions {
  ws?: WsHandle;
  threads?: number;
}

/** C ABI version of libjabr / jabr.wasm that these bindings require. */
export const ABI_VERSION = 4;

export class ABI {
  readonly runtime: Runtime;
  readonly version: number;

  constructor(runtime: Runtime) {
    this.runtime = runtime;
    const res = runtime.invokeGlobal("jabr_version", [], "i32");
    this.version = Number(res.value);
    if (this.version !== ABI_VERSION) {
      const rebuild = runtime.target === "frontend" ? "zig build wasi" : "zig build lib";
      throw new JabrError(
        `${runtime.target} library has ABI version ${this.version}; expected ${ABI_VERSION} (rebuild with \`${rebuild}\`)`,
      );
    }
  }

  get target(): "frontend" | "backend" {
    return this.runtime.target;
  }

  hasType(tag: string): boolean {
    return this.runtime.hasType(tag);
  }

  scalarSize(tag: string): number {
    return this.runtime.scalarSize(tag);
  }

  scalarAlign(tag: string): number {
    return this.runtime.scalarAlign(tag);
  }

  raw(tag: string, name: string, args: Arg[], ret: RetKind = "i32"): InvokeResult {
    // Attach dtype metadata to matrix/vector args once, centrally.
    const prepared = args.map((arg) => {
      if (arg.kind === "mat" || arg.kind === "vec" || arg.kind === "sparse") {
        return { ...arg, _tag: (arg as { _tag?: string })._tag ?? (tag as Dtype) } as Arg;
      }
      return arg;
    });
    // size_t arguments: a fraction or a negative value would be truncated or
    // wrapped by the FFI layer (`>>> 0` on wasm32) instead of being an error.
    const maxSize = this.runtime.isWasm ? 0xffffffff : Number.MAX_SAFE_INTEGER;
    for (const arg of prepared) {
      if (
        arg.kind === "size" &&
        !(Number.isSafeInteger(arg.value) && arg.value >= 0 && arg.value <= maxSize)
      )
        throw new InvalidArgument(
          `${name}: size argument must be a non-negative integer, got ${String(arg.value)}`,
        );
    }
    checkNoAliasing(name, tag as Dtype, prepared);
    return this.runtime.invoke(tag, name, prepared, ret);
  }

  call(tag: string, name: string, args: Arg[], ret: RetKind = "i32"): InvokeResult {
    const res = this.raw(tag, name, args, ret);
    return res;
  }

  callStatus(
    tag: string,
    name: string,
    args: Arg[],
    ret: RetKind = "i32",
    what = name,
  ): InvokeResult {
    const res = this.raw(tag, name, args, ret);
    checkStatus(Number(res.value), what);
    return res;
  }

  workspaceCreate(tag: Dtype, maxThreads: number): WsHandle {
    const res = this.call(tag, "workspace_create", [
      { kind: "size", value: maxThreads },
      { kind: "ptrOut" },
    ]);
    checkStatus(Number(res.value), "workspace_create");
    return res.outs[0] as WsHandle;
  }

  workspaceDestroy(tag: Dtype, ws: WsHandle): void {
    this.raw(tag, "workspace_destroy", [{ kind: "ws", value: ws }], "void");
  }

  workspaceMaxThreads(tag: Dtype, ws: WsHandle): number {
    return Number(
      this.call(tag, "workspace_max_threads", [{ kind: "ws", value: ws }], "usize").value,
    );
  }

  // Common Level-3 wrappers -------------------------------------------------

  gemm(
    tag: Dtype,
    ws: WsHandle,
    c: MatRef,
    a: MatRef,
    opA: number,
    b: MatRef,
    opB: number,
    alpha: ScalarValue,
    beta: ScalarValue,
    threads: number,
  ): void {
    this.callStatus(
      tag,
      "gemm",
      [
        { kind: "ws", value: ws },
        { kind: "mat", value: c, dir: "inout" },
        { kind: "mat", value: a },
        { kind: "int", value: opA },
        { kind: "mat", value: b },
        { kind: "int", value: opB },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag },
        { kind: "size", value: threads },
      ],
      "i32",
      "gemm",
    );
  }

  gemmt(
    tag: Dtype,
    ws: WsHandle,
    c: MatRef,
    upper: boolean,
    a: MatRef,
    opA: number,
    b: MatRef,
    opB: number,
    alpha: ScalarValue,
    beta: ScalarValue,
    threads: number,
  ): void {
    this.callStatus(
      tag,
      "gemmt",
      [
        { kind: "ws", value: ws },
        { kind: "mat", value: c, dir: "inout" },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "mat", value: a },
        { kind: "int", value: opA },
        { kind: "mat", value: b },
        { kind: "int", value: opB },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag },
        { kind: "size", value: threads },
      ],
      "i32",
      "gemmt",
    );
  }

  rankk(
    tag: Dtype,
    ws: WsHandle,
    c: MatRef,
    upper: boolean,
    herm: boolean,
    a: MatRef,
    opA: number,
    b: MatRef | null,
    opB: number,
    alpha: ScalarValue,
    beta: ScalarValue,
    threads: number,
  ): void {
    this.callStatus(
      tag,
      "rankk",
      [
        { kind: "ws", value: ws },
        { kind: "mat", value: c, dir: "inout" },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: herm ? 1 : 0 },
        { kind: "mat", value: a },
        { kind: "int", value: opA },
        { kind: "mat", value: b },
        { kind: "int", value: opB },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag },
        { kind: "size", value: threads },
      ],
      "i32",
      "rankk",
    );
  }

  symm(
    tag: Dtype,
    ws: WsHandle,
    c: MatRef,
    a: MatRef,
    upper: boolean,
    herm: boolean,
    conjA: boolean,
    b: MatRef,
    opB: number,
    alpha: ScalarValue,
    beta: ScalarValue,
    sideLeft: boolean,
    threads: number,
  ): void {
    this.callStatus(
      tag,
      "symm",
      [
        { kind: "ws", value: ws },
        { kind: "mat", value: c, dir: "inout" },
        { kind: "mat", value: a },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: herm ? 1 : 0 },
        { kind: "int", value: conjA ? 1 : 0 },
        { kind: "mat", value: b },
        { kind: "int", value: opB },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag },
        { kind: "int", value: sideLeft ? 1 : 0 },
        { kind: "size", value: threads },
      ],
      "i32",
      "symm",
    );
  }

  trmm(
    tag: Dtype,
    ws: WsHandle,
    a: MatRef,
    upper: boolean,
    opA: number,
    unit: boolean,
    x: MatRef,
    alpha: ScalarValue,
    sideLeft: boolean,
    threads: number,
  ): void {
    this.callStatus(
      tag,
      "trmm",
      [
        { kind: "ws", value: ws },
        { kind: "mat", value: a },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: opA },
        { kind: "int", value: unit ? 1 : 0 },
        { kind: "mat", value: x, dir: "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "int", value: sideLeft ? 1 : 0 },
        { kind: "size", value: threads },
      ],
      "i32",
      "trmm",
    );
  }

  trsm(
    tag: Dtype,
    ws: WsHandle,
    a: MatRef,
    upper: boolean,
    opA: number,
    unit: boolean,
    x: MatRef,
    alpha: ScalarValue,
    sideLeft: boolean,
    threads: number,
  ): void {
    this.callStatus(
      tag,
      "trsm",
      [
        { kind: "ws", value: ws },
        { kind: "mat", value: a },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: opA },
        { kind: "int", value: unit ? 1 : 0 },
        { kind: "mat", value: x, dir: "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "int", value: sideLeft ? 1 : 0 },
        { kind: "size", value: threads },
      ],
      "i32",
      "trsm",
    );
  }
}

export function toDtype(tag: string): Dtype {
  if (tag === "f32" || tag === "f64" || tag === "c32" || tag === "c64") return tag;
  throw new JabrError(`unsupported scalar type ${tag} (supported: f32, f64, c32, c64)`);
}

export function statusError(code: number, what: string, info = 0): JabrError {
  return errorFromStatus(code, what, info);
}
