"use strict";
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __esm = (fn, res, err) => function __init() {
  if (err) throw err[0];
  try {
    return fn && (res = (0, fn[__getOwnPropNames(fn)[0]])(fn = 0)), res;
  } catch (e) {
    throw err = [e], e;
  }
};
var __export = (target, all) => {
  for (var name in all)
    __defProp(target, name, { get: all[name], enumerable: true });
};
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

// typescript/src/errors.ts
function statusName(code) {
  switch (code) {
    case 0:
      return "ok";
    case 1:
      return "out of memory";
    case 2:
      return "dimension mismatch";
    case 3:
      return "invalid thread count";
    case 4:
      return "invalid argument";
    case 5:
      return "singular";
    case 6:
      return "not positive definite";
    case 7:
      return "no convergence";
    default:
      return `unknown status ${code}`;
  }
}
function errorFromStatus(code, what, info = 0) {
  const msg = `${what}: ${statusName(code)}`;
  switch (code) {
    case 1:
      return new OutOfMemory(msg);
    case 2:
      return new DimensionMismatch(msg);
    case 3:
      return new InvalidThreadCount(msg);
    case 4:
      return new InvalidArgument(msg);
    case 5:
      return new SingularError(msg, info);
    case 6:
      return new PosDefError(msg, info);
    case 7:
      return new ConvergenceError(msg, info);
    default:
      return new JabrError(msg);
  }
}
function checkStatus(code, what, info = 0) {
  if (code !== 0) throw errorFromStatus(code, what, info);
}
function checkOptions(opts, allowed, what) {
  if (opts === void 0 || opts === null) return;
  if (typeof opts !== "object" || Array.isArray(opts) || ArrayBuffer.isView(opts))
    throw new InvalidArgument(`${what}: expected an options object, got ${describeOption(opts)}`);
  const unknown = Object.keys(opts).filter((k) => !allowed.includes(k));
  if (unknown.length > 0)
    throw new InvalidArgument(
      `${what}: unknown option${unknown.length > 1 ? "s" : ""} ${unknown.join(", ")} (supported: ${allowed.length ? allowed.join(", ") : "none"})`
    );
}
function boolOpt(value, fallback, what) {
  if (value === void 0) return fallback;
  if (typeof value !== "boolean")
    throw new InvalidArgument(`${what} must be true or false, got ${describeOption(value)}`);
  return value;
}
function describeOption(v) {
  if (Array.isArray(v)) return "an array";
  if (ArrayBuffer.isView(v)) return "a typed array";
  return typeof v === "string" ? JSON.stringify(v) : String(v);
}
var JabrError, NativeUnavailable, DimensionMismatch, InvalidArgument, InvalidThreadCount, OutOfMemory, LinAlgError, SingularError, PosDefError, ConvergenceError;
var init_errors = __esm({
  "typescript/src/errors.ts"() {
    "use strict";
    JabrError = class extends Error {
      constructor(message) {
        super(message);
        this.name = new.target.name;
      }
    };
    NativeUnavailable = class extends JabrError {
    };
    DimensionMismatch = class extends JabrError {
    };
    InvalidArgument = class extends JabrError {
    };
    InvalidThreadCount = class extends InvalidArgument {
    };
    OutOfMemory = class extends JabrError {
    };
    LinAlgError = class extends JabrError {
      /** 1-based pivot index from libjabr, or 0 when unknown. */
      info;
      constructor(message, info = 0) {
        super(message);
        this.info = info;
      }
    };
    SingularError = class extends LinAlgError {
    };
    PosDefError = class extends LinAlgError {
    };
    ConvergenceError = class extends LinAlgError {
    };
  }
});

// typescript/src/types.ts
function isComplex(tag) {
  return tag === "c32" || tag === "c64";
}
function components(tag) {
  return isComplex(tag) ? 2 : 1;
}
function componentBytes(tag) {
  return tag === "f32" || tag === "c32" ? 4 : 8;
}
function elementBytes(tag) {
  return componentBytes(tag) * components(tag);
}
function realBytes(tag) {
  return componentBytes(tag);
}
function realDtype(tag) {
  return tag === "f32" || tag === "c32" ? "f32" : "f64";
}
function typedArrayFor(tag) {
  return componentBytes(tag) === 4 ? Float32Array : Float64Array;
}
function realTypedArrayFor(tag) {
  return realBytes(tag) === 4 ? Float32Array : Float64Array;
}
function makeScalarArray(tag, count = 1) {
  return new (typedArrayFor(tag))(count * components(tag));
}
function makeRealArray(tag, count = 1) {
  return new (realTypedArrayFor(tag))(count);
}
function unitComplex(z) {
  let { re, im } = z;
  if (Math.abs(re) === Infinity || Math.abs(im) === Infinity) {
    const inf = (x) => Math.abs(x) === Infinity ? Math.sign(x) : Number.isNaN(x) ? x : 0;
    re = inf(re);
    im = inf(im);
  }
  const big = Math.max(Math.abs(re), Math.abs(im));
  if (big > 0 && Number.isFinite(big)) {
    re /= big;
    im /= big;
  }
  const a = Math.hypot(re, im);
  return { re: re / a, im: im / a };
}
function toComplex(value) {
  if (typeof value === "number") return { re: value, im: 0 };
  if (Array.isArray(value)) {
    return { re: Number(value[0] ?? 0), im: Number(value[1] ?? 0) };
  }
  const c = value;
  return { re: Number(c.re ?? 0), im: Number(c.im ?? 0) };
}
function isComplexValue(value) {
  if (Array.isArray(value)) return value.length === 2;
  return typeof value === "object" && value !== null && "re" in value && "im" in value;
}
function realScalarValue(tag, value) {
  if (typeof value === "number") return value;
  const c = toComplex(value);
  if (Number.isNaN(c.im)) return NaN;
  if (c.im !== 0)
    throw new InvalidArgument(
      `cannot use the complex value ${c.re}${c.im < 0 ? "-" : "+"}${Math.abs(c.im)}i with real dtype ${tag}; use a complex dtype`
    );
  return c.re;
}
function writeScalarAt(data, componentOffset, tag, value) {
  if (isComplex(tag)) {
    const c = toComplex(value);
    data[componentOffset] = c.re;
    data[componentOffset + 1] = c.im;
  } else {
    data[componentOffset] = realScalarValue(tag, value);
  }
}
function readScalarAt(data, componentOffset, tag) {
  if (isComplex(tag)) {
    return { re: Number(data[componentOffset]), im: Number(data[componentOffset + 1]) };
  }
  return Number(data[componentOffset]);
}
function conjValue(tag, value) {
  if (!isComplex(tag)) return realScalarValue(tag, value);
  const c = toComplex(value);
  return { re: c.re, im: -c.im };
}
function addScalar(tag, a, b) {
  if (!isComplex(tag)) {
    const av = realScalarValue(tag, a);
    const bv = realScalarValue(tag, b);
    return av + bv;
  }
  const x = toComplex(a);
  const y = toComplex(b);
  return { re: x.re + y.re, im: x.im + y.im };
}
function subScalar(tag, a, b) {
  if (!isComplex(tag)) {
    const av = realScalarValue(tag, a);
    const bv = realScalarValue(tag, b);
    return av - bv;
  }
  const x = toComplex(a);
  const y = toComplex(b);
  return { re: x.re - y.re, im: x.im - y.im };
}
function mulScalar(tag, a, b) {
  if (!isComplex(tag)) {
    const av = realScalarValue(tag, a);
    const bv = realScalarValue(tag, b);
    return av * bv;
  }
  const x = toComplex(a);
  const y = toComplex(b);
  return { re: x.re * y.re - x.im * y.im, im: x.re * y.im + x.im * y.re };
}
function divScalar(tag, a, b) {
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
    im: (x.im * y.re - x.re * y.im) / den
  };
}
function negScalar(tag, a) {
  if (!isComplex(tag)) return -realScalarValue(tag, a);
  const x = toComplex(a);
  return { re: -x.re, im: -x.im };
}
function isZeroScalar(tag, a) {
  if (!isComplex(tag)) return realScalarValue(tag, a) === 0;
  const x = toComplex(a);
  return x.re === 0 && x.im === 0;
}
function absScalar(tag, a) {
  if (!isComplex(tag)) return Math.abs(realScalarValue(tag, a));
  const x = toComplex(a);
  return Math.hypot(x.re, x.im);
}
function promoteDtype(...tags) {
  let anyComplex = false;
  let double = false;
  for (const tag of tags) {
    if (isComplex(tag)) anyComplex = true;
    if (componentBytes(tag) === 8) double = true;
  }
  if (anyComplex) return double ? "c64" : "c32";
  return double ? "f64" : "f32";
}
function spanElements(rows, cols, ld, layout) {
  if (rows === 0 || cols === 0) return 0;
  return layout === 0 ? (rows - 1) * ld + cols : (cols - 1) * ld + rows;
}
function validateShape(rows, cols, ld, layout, what = "matrix") {
  if (!Number.isInteger(rows) || rows < 0 || !Number.isInteger(cols) || cols < 0) {
    throw new RangeError(`${what}: rows and cols must be non-negative integers`);
  }
  if (!Number.isInteger(ld)) throw new RangeError(`${what}: ld must be an integer`);
  const minLd = layout === 0 ? cols : rows;
  if (rows > 0 && cols > 0 && ld < minLd) {
    throw new RangeError(
      `${what}: ld (${ld}) must be >= ${minLd} for layout ${layout === 0 ? "row" : "col"}`
    );
  }
}
function normalizeUplo(value, fallback = "U") {
  if (value === void 0) return fallback;
  if (typeof value === "boolean") return value ? "U" : "L";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "U" || v === "UPPER" || v === "UP") return "U";
    if (v === "L" || v === "LOWER" || v === "LOW") return "L";
  }
  throw new RangeError(`invalid uplo: ${String(value)}`);
}
function normalizeSide(value, fallback = "L") {
  if (value === void 0) return fallback;
  if (typeof value === "boolean") return value ? "L" : "R";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "L" || v === "LEFT") return "L";
    if (v === "R" || v === "RIGHT") return "R";
  }
  throw new RangeError(`invalid side: ${String(value)}`);
}
function normalizeDiag(value, fallback = "N") {
  if (value === void 0) return fallback;
  if (typeof value === "boolean") return value ? "U" : "N";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "N" || v === "NONUNIT" || v === "NON_UNIT") return "N";
    if (v === "U" || v === "UNIT") return "U";
  }
  throw new RangeError(`invalid diag: ${String(value)}`);
}
function normalizeOp(value, fallback = "N") {
  if (value === void 0) return fallback;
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
var SUPPORTED_DTYPES;
var init_types = __esm({
  "typescript/src/types.ts"() {
    "use strict";
    init_errors();
    SUPPORTED_DTYPES = ["f32", "f64", "c32", "c64"];
  }
});

// typescript/src/abi.ts
var abi_exports = {};
__export(abi_exports, {
  ABI: () => ABI,
  ABI_VERSION: () => ABI_VERSION,
  NativeRuntime: () => NativeRuntime,
  WasmRuntime: () => WasmRuntime,
  getKoffi: () => getKoffi,
  statusError: () => statusError,
  toDtype: () => toDtype
});
function dirOf(dir, fallback = "in") {
  return dir ?? fallback;
}
function joinsOut(dir) {
  return dir === "out" || dir === "inout";
}
function joinsIn(dir) {
  return dir === "in" || dir === "inout";
}
function checkSpan(data, needed, what) {
  if (!Number.isSafeInteger(needed) || needed < 0 || data.length < needed) {
    throw new JabrError(
      `${what} buffer has ${data.length} components, need ${needed} (was it resized or transferred?)`
    );
  }
}
function nonNegInt(v, what) {
  if (!Number.isSafeInteger(v) || v < 0) {
    throw new JabrError(`internal: ${what} must be a non-negative integer, got ${v}`);
  }
  return v;
}
async function getKoffi() {
  if (koffiState) return koffiState;
  let imported;
  try {
    const specifier = "koffi";
    imported = await import(
      /* @vite-ignore */
      specifier
    );
  } catch (err) {
    throw new NativeUnavailable(
      "Backend mode needs Koffi to call the native libjabr C ABI. Install it with your package manager (npm/pnpm/yarn/bun add koffi), or use { target: 'frontend' } to load the standalone WASI module."
    );
  }
  const koffi = imported.default ?? imported;
  const nonce = Math.random().toString(36).slice(2, 10);
  const matName = `jabr_matrix_${nonce}`;
  const vecName = `jabr_vector_${nonce}`;
  const sparseName = `jabr_sparse_csc_${nonce}`;
  const Mat = koffi.struct(matName, {
    data: "void *",
    rows: "size_t",
    cols: "size_t",
    ld: "size_t",
    layout: "int"
  });
  const Vec = koffi.struct(vecName, {
    data: "void *",
    len: "size_t",
    inc: "intptr_t"
  });
  const SparseCsc = koffi.struct(sparseName, {
    data: "void *",
    colptr: "size_t *",
    rowval: "size_t *",
    rows: "size_t",
    cols: "size_t",
    nnz: "size_t"
  });
  koffiState = { koffi, matName, vecName, sparseName, Mat, Vec, SparseCsc };
  return koffiState;
}
function pointerSizeClass(koffi) {
  return koffi.sizeof("size_t") === 8 ? BigUint64Array : Uint32Array;
}
function isTypedView(v) {
  return ArrayBuffer.isView(v) && !(v instanceof DataView);
}
function contiguousFootprint(data, n, kind) {
  const elem = data.BYTES_PER_ELEMENT;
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
    }
  };
}
function footprint(arg, tag) {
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
        }
      };
    }
    case "vec": {
      const ref = arg.value;
      if (!ref || !isTypedView(ref.data) || !(ref.len > 0)) return null;
      const elem = elementBytes(arg._tag ?? tag);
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
        }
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
function footprintsOverlap(a, b) {
  if (a.buffer !== b.buffer || a.hi <= b.lo || b.hi <= a.lo) return false;
  const lo = Math.max(a.lo, b.lo);
  const hi = Math.min(a.hi, b.hi);
  const [small, big] = a.count <= b.count ? [a, b] : [b, a];
  const starts = [];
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
    let l = 0;
    let h = starts.length;
    while (l < h) {
      const m = l + h >> 1;
      if (starts[m] + small.elem <= s) l = m + 1;
      else h = m;
    }
    if (l < starts.length && starts[l] < e) hit = true;
  });
  return hit;
}
function checkNoAliasing(name, tag, args) {
  let prints = null;
  for (let i = 0; i < args.length; i++) {
    const dir = args[i].dir;
    if (dir !== "out" && dir !== "inout") continue;
    prints ??= args.map((x) => footprint(x, tag));
    const out = prints[i];
    if (!out) continue;
    for (let j = 0; j < args.length; j++) {
      const other = prints[j];
      if (j === i || !other || !footprintsOverlap(out, other)) continue;
      if (out.key === other.key && SAME_VIEW_OK.has(name)) continue;
      throw new InvalidArgument(
        `${name}: an output overlaps the memory of another argument (libjabr requires outputs not to alias inputs, and Jabr never copies silently); pass a separate output, or copy the input explicitly first`
      );
    }
  }
}
function toDtype(tag) {
  if (tag === "f32" || tag === "f64" || tag === "c32" || tag === "c64") return tag;
  throw new JabrError(`unsupported scalar type ${tag} (supported: f32, f64, c32, c64)`);
}
function statusError(code, what, info = 0) {
  return errorFromStatus(code, what, info);
}
var WasmRuntime, koffiState, NativeRuntime, SAME_VIEW_OK, ABI_VERSION, ABI;
var init_abi = __esm({
  "typescript/src/abi.ts"() {
    "use strict";
    init_types();
    init_errors();
    WasmRuntime = class {
      target = "frontend";
      isWasm = true;
      exports;
      encoder = new TextEncoder();
      decoder = new TextDecoder();
      constructor(instance) {
        const exports2 = instance.exports;
        if (!exports2.memory) throw new JabrError("WASM module does not export memory");
        if (typeof exports2.jabr_wasm_alloc !== "function" || typeof exports2.jabr_wasm_free !== "function") {
          throw new JabrError(
            "WASM module is missing jabr_wasm_alloc/jabr_wasm_free (rebuild with `zig build wasi`)"
          );
        }
        this.exports = exports2;
      }
      get version() {
        return Number(this.exports.jabr_version());
      }
      alloc(size) {
        if (size <= 0) return 0;
        const ptr = Number(this.exports.jabr_wasm_alloc(size));
        if (!ptr) throw new JabrError(`WASM allocation of ${size} bytes failed`);
        return ptr;
      }
      free(ptr, size) {
        if (ptr && size > 0) this.exports.jabr_wasm_free(ptr, size);
      }
      writeBytes(ptr, src, srcByteOffset = 0, length) {
        const len = length ?? src.byteLength - srcByteOffset;
        if (len <= 0) return;
        const dst = new Uint8Array(this.exports.memory.buffer, ptr, len);
        const srcBytes = new Uint8Array(src.buffer, src.byteOffset + srcByteOffset, len);
        dst.set(srcBytes);
      }
      readBytes(ptr, len) {
        if (len <= 0) return new Uint8Array(0);
        return new Uint8Array(this.exports.memory.buffer, ptr, len).slice();
      }
      writeMatrixDescriptor(ptr, dataPtr, rows, cols, ld, layout) {
        const dv = new DataView(this.exports.memory.buffer, ptr, 20);
        dv.setUint32(0, dataPtr, true);
        dv.setUint32(4, rows, true);
        dv.setUint32(8, cols, true);
        dv.setUint32(12, ld, true);
        dv.setInt32(16, layout, true);
      }
      writeVectorDescriptor(ptr, dataPtr, len, inc) {
        const dv = new DataView(this.exports.memory.buffer, ptr, 12);
        dv.setUint32(0, dataPtr, true);
        dv.setUint32(4, len, true);
        dv.setInt32(8, inc, true);
      }
      readScalar(ptr, tag) {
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
      writeScalar(ptr, tag, value) {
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
      readReal(ptr, tag) {
        const dv = new DataView(this.exports.memory.buffer, ptr, realBytes(tag));
        return realBytes(tag) === 4 ? dv.getFloat32(0, true) : dv.getFloat64(0, true);
      }
      writeReal(ptr, tag, value) {
        const dv = new DataView(this.exports.memory.buffer, ptr, realBytes(tag));
        if (realBytes(tag) === 4) dv.setFloat32(0, value, true);
        else dv.setFloat64(0, value, true);
      }
      invokeWith(fn, args, ret) {
        const callArgs = [];
        const cleanups = [];
        const readers = [];
        const outs = [];
        const pushOut = (reader) => {
          outs.push(void 0);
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
                const span = ref.rows === 0 || ref.cols === 0 ? 0 : ref.layout === 0 ? (ref.rows - 1) * ref.ld + ref.cols : (ref.cols - 1) * ref.ld + ref.rows;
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
                      dataLen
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
                        dataLen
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
                      dataLen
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
                        dataLen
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
                pushOut(
                  () => Number(new DataView(this.exports.memory.buffer, ptr, 4).getUint32(0, true))
                );
                break;
              }
              case "ptrOut": {
                const bytes = 4;
                const ptr = this.alloc(bytes);
                callArgs.push(ptr);
                cleanups.push(() => this.free(ptr, bytes));
                pushOut(
                  () => Number(new DataView(this.exports.memory.buffer, ptr, 4).getUint32(0, true))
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
                let target;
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
                let target;
                const Ctor = realTypedArrayFor(arg.tag);
                if (provided instanceof Ctor) {
                  target = provided;
                } else {
                  target = new Ctor(arg.count);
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
                let target;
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
                const _exhaustive = arg;
                throw new JabrError(`internal: unknown argument kind ${JSON.stringify(_exhaustive)}`);
              }
            }
          }
          const raw = fn(...callArgs);
          for (const reader of readers) reader();
          let value = raw;
          if (ret === "void") value = 0;
          else if (ret === "i32" || ret === "usize" || ret === "ptr") value = Number(raw);
          return { value, outs };
        } finally {
          for (const cleanup of cleanups) {
            try {
              cleanup();
            } catch {
            }
          }
        }
      }
      invoke(tag, name, args, ret) {
        const fn = this.exports[`jabr_${tag}_${name}`];
        if (typeof fn !== "function") {
          throw new JabrError(
            `WASM module does not export jabr_${tag}_${name}; rebuild jabr.wasm with the needed -Dtypes`
          );
        }
        return this.invokeWith(fn, args, ret);
      }
      invokeGlobal(name, args, ret) {
        const fn = this.exports[name];
        if (typeof fn !== "function") throw new JabrError(`WASM module does not export ${name}`);
        return this.invokeWith(fn, args, ret);
      }
      hasType(tag) {
        const res = this.invokeGlobal("jabr_has_type", [{ kind: "cstr", value: tag }], "i32");
        return Number(res.value) !== 0;
      }
      scalarSize(tag) {
        return Number(
          this.invokeGlobal("jabr_scalar_size", [{ kind: "cstr", value: tag }], "usize").value
        );
      }
      scalarAlign(tag) {
        return Number(
          this.invokeGlobal("jabr_scalar_align", [{ kind: "cstr", value: tag }], "usize").value
        );
      }
      destroy() {
      }
    };
    koffiState = null;
    NativeRuntime = class _NativeRuntime {
      target = "backend";
      isWasm = false;
      libraryPath;
      state;
      lib;
      functions = /* @__PURE__ */ new Map();
      constructor(state, lib, libraryPath) {
        this.state = state;
        this.lib = lib;
        this.libraryPath = libraryPath;
      }
      static async load(libraryPath) {
        const state = await getKoffi();
        let lib;
        try {
          lib = state.koffi.load(libraryPath);
        } catch (err) {
          throw new JabrError(`Could not load libjabr at ${libraryPath}: ${err?.message ?? err}`);
        }
        return new _NativeRuntime(state, lib, libraryPath);
      }
      koffiPointerType(tag, real = false) {
        if (real) return realBytes(tag) === 4 ? "float" : "double";
        return componentBytes(tag) === 4 ? "float" : "double";
      }
      argSignature(arg) {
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
            const _exhaustive = arg;
            throw new JabrError(`internal: unknown arg kind ${JSON.stringify(_exhaustive)}`);
          }
        }
      }
      retSignature(ret) {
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
      getFunction(tagPrefix, name, args, ret) {
        const fullName = tagPrefix ? `jabr_${tagPrefix}_${name}` : name;
        const key = fullName;
        const cached = this.functions.get(key);
        if (cached) return cached;
        const params = args.map((arg, i) => `${this.argSignature(arg)} p${i}`).join(", ");
        const proto = `${this.retSignature(ret)} ${fullName}(${params})`;
        let fn;
        try {
          fn = this.lib.func(proto);
        } catch (err) {
          throw new JabrError(`Could not bind ${fullName}: ${err?.message ?? err}`);
        }
        this.functions.set(key, fn);
        return fn;
      }
      invokeWith(tagPrefix, name, args, ret) {
        const fn = this.getFunction(tagPrefix, name, args, ret);
        const callArgs = [];
        const outs = [];
        const outReaders = [];
        const compsOf = (tag) => components(tag);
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
                if (wide) cp[i] = BigInt(v);
                else cp[i] = v >>> 0;
              }
              const rv = wide ? new BigUint64Array(ref.nnz) : new Uint32Array(ref.nnz);
              for (let i = 0; i < ref.nnz; i++) {
                const v = Number(ref.rowval[i]);
                if (wide) rv[i] = BigInt(v);
                else rv[i] = v >>> 0;
              }
              const data = ref.data.length === ref.nnz * comps ? ref.data : ref.data.subarray(0, ref.nnz * comps);
              callArgs.push({
                data,
                colptr: cp,
                rowval: rv,
                rows: ref.rows,
                cols: ref.cols,
                nnz: ref.nnz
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
              const span = rows === 0 || cols === 0 ? 0 : ref.layout === 0 ? (rows - 1) * ld + cols : (cols - 1) * ld + rows;
              checkSpan(ref.data, (offset + span) * compsOf(tag), "matrix");
              const view = ref.data.subarray(offset * compsOf(tag));
              callArgs.push({
                data: view,
                rows: ref.rows,
                cols: ref.cols,
                ld: ref.ld,
                layout: ref.layout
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
              outs.push(void 0);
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
              outs.push(void 0);
              outReaders.push(() => {
                outs[idx] = readScalarAt(buf, 0, arg.tag);
              });
              break;
            }
            case "realOut": {
              const buf = makeRealArray(arg.tag, 1);
              callArgs.push(buf);
              const idx = outs.length;
              outs.push(void 0);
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
              outs.push(void 0);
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
              outs.push(void 0);
              outReaders.push(() => {
                outs[idx] = Number(buf[0]);
              });
              break;
            }
            case "ptrOut": {
              const holder = [null];
              callArgs.push(holder);
              const idx = outs.length;
              outs.push(void 0);
              outReaders.push(() => {
                outs[idx] = holder[0];
              });
              break;
            }
            case "sizeArray": {
              const dir = dirOf(arg.dir);
              const Ctor = pointerSizeClass(this.state.koffi);
              const buf = Ctor === BigUint64Array ? new BigUint64Array(arg.count) : new Uint32Array(arg.count);
              if (joinsIn(dir) && arg.value) {
                for (let i = 0; i < arg.count; i++) buf[i] = BigInt(Number(arg.value[i] ?? 0));
              }
              callArgs.push(buf);
              if (joinsOut(dir)) {
                const idx = outs.length;
                outs.push(void 0);
                outReaders.push(() => {
                  const result = new Array(arg.count);
                  for (let i = 0; i < arg.count; i++) result[i] = Number(buf[i]);
                  outs[idx] = result;
                });
              }
              break;
            }
            case "typedArray": {
              const dir = dirOf(arg.dir);
              const countComps = nonNegInt(arg.count, "array count") * components(arg.tag);
              let buf;
              if (arg.value instanceof typedArrayFor(arg.tag)) {
                buf = arg.value;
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
                outs.push(void 0);
                outReaders.push(() => {
                  outs[idx] = buf;
                });
              }
              break;
            }
            case "realArray": {
              const dir = dirOf(arg.dir);
              let buf;
              const Ctor = realTypedArrayFor(arg.tag);
              if (arg.value instanceof Ctor) {
                buf = arg.value;
                checkSpan(buf, nonNegInt(arg.count, "array count"), "array");
              } else {
                buf = new Ctor(arg.count);
                if (arg.value) {
                  for (let i = 0; i < buf.length && i < arg.value.length; i++)
                    buf[i] = Number(arg.value[i]);
                }
              }
              callArgs.push(buf);
              if (joinsOut(dir)) {
                const idx = outs.length;
                outs.push(void 0);
                outReaders.push(() => {
                  outs[idx] = buf;
                });
              }
              break;
            }
            case "u8Array": {
              const dir = dirOf(arg.dir);
              let buf;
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
                outs.push(void 0);
                outReaders.push(() => {
                  outs[idx] = buf;
                });
              }
              break;
            }
            default: {
              const _exhaustive = arg;
              throw new JabrError(`internal: unknown arg kind ${JSON.stringify(_exhaustive)}`);
            }
          }
        }
        let value;
        try {
          value = fn(...callArgs);
        } catch (err) {
          throw new JabrError(
            `Native call ${tagPrefix ? `jabr_${tagPrefix}_` : ""}${name} failed: ${err?.message ?? err}`
          );
        }
        for (const reader of outReaders) reader();
        if (ret === "void") value = 0;
        return { value, outs };
      }
      invoke(tag, name, args, ret) {
        return this.invokeWith(tag, name, args, ret);
      }
      invokeGlobal(name, args, ret) {
        return this.invokeWith(null, name, args, ret);
      }
      hasType(tag) {
        try {
          return Number(this.invokeGlobal("jabr_has_type", [{ kind: "cstr", value: tag }], "i32").value) !== 0;
        } catch {
          return false;
        }
      }
      scalarSize(tag) {
        return Number(
          this.invokeGlobal("jabr_scalar_size", [{ kind: "cstr", value: tag }], "usize").value
        );
      }
      scalarAlign(tag) {
        return Number(
          this.invokeGlobal("jabr_scalar_align", [{ kind: "cstr", value: tag }], "usize").value
        );
      }
      destroy() {
        try {
          if (this.state.koffi.state_unload) this.state.koffi.unload?.(this.lib);
          else this.lib.unload?.();
        } catch {
        }
      }
    };
    SAME_VIEW_OK = /* @__PURE__ */ new Set(["axpy", "axpby", "copy", "swap", "sparse_factor_solve"]);
    ABI_VERSION = 4;
    ABI = class {
      runtime;
      version;
      constructor(runtime) {
        this.runtime = runtime;
        const res = runtime.invokeGlobal("jabr_version", [], "i32");
        this.version = Number(res.value);
        if (this.version !== ABI_VERSION) {
          const rebuild = runtime.target === "frontend" ? "zig build wasi" : "zig build lib";
          throw new JabrError(
            `${runtime.target} library has ABI version ${this.version}; expected ${ABI_VERSION} (rebuild with \`${rebuild}\`)`
          );
        }
      }
      get target() {
        return this.runtime.target;
      }
      hasType(tag) {
        return this.runtime.hasType(tag);
      }
      scalarSize(tag) {
        return this.runtime.scalarSize(tag);
      }
      scalarAlign(tag) {
        return this.runtime.scalarAlign(tag);
      }
      raw(tag, name, args, ret = "i32") {
        const prepared = args.map((arg) => {
          if (arg.kind === "mat" || arg.kind === "vec" || arg.kind === "sparse") {
            return { ...arg, _tag: arg._tag ?? tag };
          }
          return arg;
        });
        const maxSize = this.runtime.isWasm ? 4294967295 : Number.MAX_SAFE_INTEGER;
        for (const arg of prepared) {
          if (arg.kind === "size" && !(Number.isSafeInteger(arg.value) && arg.value >= 0 && arg.value <= maxSize))
            throw new InvalidArgument(
              `${name}: size argument must be a non-negative integer, got ${String(arg.value)}`
            );
        }
        checkNoAliasing(name, tag, prepared);
        return this.runtime.invoke(tag, name, prepared, ret);
      }
      call(tag, name, args, ret = "i32") {
        const res = this.raw(tag, name, args, ret);
        return res;
      }
      callStatus(tag, name, args, ret = "i32", what = name) {
        const res = this.raw(tag, name, args, ret);
        checkStatus(Number(res.value), what);
        return res;
      }
      workspaceCreate(tag, maxThreads) {
        const res = this.call(tag, "workspace_create", [
          { kind: "size", value: maxThreads },
          { kind: "ptrOut" }
        ]);
        checkStatus(Number(res.value), "workspace_create");
        return res.outs[0];
      }
      workspaceDestroy(tag, ws) {
        this.raw(tag, "workspace_destroy", [{ kind: "ws", value: ws }], "void");
      }
      workspaceMaxThreads(tag, ws) {
        return Number(
          this.call(tag, "workspace_max_threads", [{ kind: "ws", value: ws }], "usize").value
        );
      }
      // Common Level-3 wrappers -------------------------------------------------
      gemm(tag, ws, c, a, opA, b, opB, alpha, beta, threads) {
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
            { kind: "size", value: threads }
          ],
          "i32",
          "gemm"
        );
      }
      gemmt(tag, ws, c, upper, a, opA, b, opB, alpha, beta, threads) {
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
            { kind: "size", value: threads }
          ],
          "i32",
          "gemmt"
        );
      }
      rankk(tag, ws, c, upper, herm, a, opA, b, opB, alpha, beta, threads) {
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
            { kind: "size", value: threads }
          ],
          "i32",
          "rankk"
        );
      }
      symm(tag, ws, c, a, upper, herm, conjA, b, opB, alpha, beta, sideLeft, threads) {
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
            { kind: "size", value: threads }
          ],
          "i32",
          "symm"
        );
      }
      trmm(tag, ws, a, upper, opA, unit, x, alpha, sideLeft, threads) {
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
            { kind: "size", value: threads }
          ],
          "i32",
          "trmm"
        );
      }
      trsm(tag, ws, a, upper, opA, unit, x, alpha, sideLeft, threads) {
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
            { kind: "size", value: threads }
          ],
          "i32",
          "trsm"
        );
      }
    };
  }
});

// typescript/src/index.ts
var index_exports = {};
__export(index_exports, {
  BLAS: () => BLAS,
  CholeskyFactor: () => CholeskyFactor,
  ColMajorMatrix: () => ColMajorMatrix,
  ConvergenceError: () => ConvergenceError,
  DenseFactorization: () => DenseFactorization,
  DimensionMismatch: () => DimensionMismatch,
  EigenFactor: () => EigenFactor,
  InvalidArgument: () => InvalidArgument,
  InvalidThreadCount: () => InvalidThreadCount,
  Jabr: () => Jabr,
  JabrError: () => JabrError,
  JabrMatrix: () => JabrMatrix,
  JabrVector: () => JabrVector,
  LDLTFactor: () => LDLTFactor,
  LQFactor: () => LQFactor,
  LUFactor: () => LUFactor,
  LinAlgError: () => LinAlgError,
  MatrixLike: () => MatrixLike,
  NativeUnavailable: () => NativeUnavailable,
  NumpyAPI: () => NumpyAPI,
  NumpyLinalgAPI: () => NumpyLinalgAPI,
  OpView: () => OpView,
  OutOfMemory: () => OutOfMemory,
  PackedHermitian: () => PackedHermitian,
  PackedMatrix: () => PackedMatrix,
  PackedSymmetric: () => PackedSymmetric,
  PackedTriangular: () => PackedTriangular,
  PosDefError: () => PosDefError,
  QRFactor: () => QRFactor,
  RowMajorMatrix: () => RowMajorMatrix,
  SUPPORTED_DTYPES: () => SUPPORTED_DTYPES,
  SVDFactor: () => SVDFactor,
  SingularError: () => SingularError,
  SparseCSC: () => SparseMatrixCSC,
  SparseCholeskyFactor: () => SparseCholeskyFactor,
  SparseFactorization: () => SparseFactorization,
  SparseLDLTFactor: () => SparseLDLTFactor,
  SparseLUFactor: () => SparseLUFactor,
  SparseMatrixCSC: () => SparseMatrixCSC,
  SparseQRFactor: () => SparseQRFactor,
  SymmetricView: () => SymmetricView,
  TriangularView: () => TriangularView,
  Workspace: () => Workspace,
  allocateMatrix: () => allocateMatrix,
  allocateVector: () => allocateVector,
  componentBytes: () => componentBytes,
  components: () => components,
  createJabr: () => createJabr,
  elementBytes: () => elementBytes,
  initJabr: () => initJabr,
  isComplex: () => isComplex,
  isJabrVector: () => isJabrVector,
  isMatrixLike: () => isMatrixLike,
  isPacked: () => isPacked,
  loadJabr: () => loadJabr,
  makeOpView: () => makeOpView,
  materializeMatrixLike: () => materializeMatrixLike,
  matrixFromFlat: () => matrixFromFlat,
  matrixFromNested: () => matrixFromNested,
  matrixFromRef: () => matrixFromRef,
  ndarray: () => JabrMatrix,
  packedLength: () => packedLength,
  promoteDtype: () => promoteDtype,
  realBytes: () => realBytes,
  realDtype: () => realDtype,
  statusName: () => statusName,
  toComplex: () => toComplex
});
module.exports = __toCommonJS(index_exports);

// typescript/src/jabr.ts
init_abi();
init_errors();
init_types();

// typescript/src/matrix.ts
init_types();
init_errors();
function layoutCode(layout) {
  if (layout === void 0) return 0;
  const v = String(layout).trim().toLowerCase();
  if (v === "col" || v === "column" || v === "c" || v === "colmajor" || v === "1") return 1;
  if (v === "row" || v === "r" || v === "rowmajor" || v === "0") return 0;
  throw new InvalidArgument(`invalid layout ${String(layout)}: use "row" or "col"`);
}
function oppositeLayout(layout) {
  return layout === 0 ? 1 : 0;
}
function checkDtype(dtype) {
  if (dtype !== "f32" && dtype !== "f64" && dtype !== "c32" && dtype !== "c64") {
    throw new InvalidArgument(`unsupported dtype ${String(dtype)} (supported: f32, f64, c32, c64)`);
  }
}
function zeroScalar(dtype) {
  return isComplex(dtype) ? { re: 0, im: 0 } : 0;
}
function oneScalar(dtype) {
  return isComplex(dtype) ? { re: 1, im: 0 } : 1;
}
function typedArrayMatches(dtype, data) {
  const Ctor = typedArrayFor(dtype);
  return data instanceof Ctor;
}
function ensureTypedArray(dtype, source, requiredComponents, what) {
  if (typedArrayMatches(dtype, source)) {
    if (source.length < requiredComponents) {
      throw new DimensionMismatch(
        `${what}: buffer has ${source.length / components(dtype)} scalar elements, need at least ${requiredComponents / components(dtype)}`
      );
    }
    return source;
  }
  if (ArrayBuffer.isView(source)) {
    const Ctor2 = typedArrayFor(dtype);
    const out2 = new Ctor2(source.length);
    for (let i = 0; i < source.length; i++) out2[i] = Number(source[i]);
    if (out2.length < requiredComponents) {
      throw new DimensionMismatch(`${what}: buffer is too small`);
    }
    return out2;
  }
  const Ctor = typedArrayFor(dtype);
  const out = new Ctor(Math.max(requiredComponents, source.length));
  for (let i = 0; i < source.length; i++) out[i] = Number(source[i]);
  return out;
}
function isMatrixLike(value) {
  return value instanceof MatrixLike;
}
function isJabrVector(value) {
  return value instanceof JabrVector;
}
var MatrixLike = class {
  _jabr;
  get shape() {
    return [this.rows, this.cols];
  }
  get length() {
    return this.rows * this.cols;
  }
  /** Tightly packed row-major copy of the logical matrix. */
  toTypedArray() {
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
  storage() {
    return this.toTypedArray();
  }
  // NumPy/ndarray-style conveniences shared by all matrix-like objects.
  get ndim() {
    return 2;
  }
  get size() {
    return this.rows * this.cols;
  }
  get T() {
    return this.transpose();
  }
  get H() {
    return this.adjoint();
  }
  tolist() {
    return this.toArray();
  }
  conjugate() {
    return this.conj();
  }
  astype(dtype) {
    if (dtype === this.dtype) return this.copy();
    return copyAsDtypeMatrix(this, dtype, this._jabr);
  }
  /** Flatten in row-major (C) order to a 1-D vector (copy). */
  ravel() {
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
  flatten() {
    return this.ravel();
  }
  dot(other) {
    if (!this._jabr) throw new InvalidArgument("matrix is not attached to a Jabr instance");
    return this._jabr.numpy.matmul(this, other);
  }
  matmul(other, opts) {
    if (!this._jabr) throw new InvalidArgument("matrix is not attached to a Jabr instance");
    return this._jabr.numpy.matmul(this, other, opts);
  }
  transpose() {
    return makeOpView(this, true, false);
  }
  adjoint() {
    return makeOpView(this, true, true);
  }
  conj() {
    return makeOpView(this, false, true);
  }
  lower() {
    return new TriangularView(this, false, false);
  }
  upper() {
    return new TriangularView(this, true, false);
  }
  unitlower() {
    return new TriangularView(this, false, true);
  }
  unitupper() {
    return new TriangularView(this, true, true);
  }
  symmetric(uplo = "U") {
    const upper = typeof uplo === "boolean" ? uplo : String(uplo).toUpperCase() !== "L";
    return new SymmetricView(this, upper, false);
  }
  hermitian(uplo = "U") {
    const upper = typeof uplo === "boolean" ? uplo : String(uplo).toUpperCase() !== "L";
    return new SymmetricView(this, upper, true);
  }
  mul(other, opts) {
    if (!this._jabr)
      throw new InvalidArgument(
        "matrix is not attached to a Jabr instance; create it with jabr.rowMajor/colMajor or pass it to jabr.mul"
      );
    return this._jabr.mul(this, other, opts);
  }
  ldiv(other, opts) {
    if (!this._jabr) throw new InvalidArgument("matrix is not attached to a Jabr instance");
    return this._jabr.ldiv(this, other, opts);
  }
  rdiv(other, opts) {
    if (!this._jabr) throw new InvalidArgument("matrix is not attached to a Jabr instance");
    return this._jabr.rdiv(this, other, opts);
  }
  solve(rhs, opts) {
    return this.ldiv(rhs, opts);
  }
  [Symbol.iterator]() {
    const rows = this.rows;
    const cols = this.cols;
    let i = 0;
    return {
      next: () => {
        if (i >= rows) return { done: true, value: void 0 };
        const row = [];
        for (let j = 0; j < cols; j++) row.push(this.get(i, j));
        i++;
        return { done: false, value: row };
      }
    };
  }
  toString() {
    return `${this.constructor.name}(${this.rows}\xD7${this.cols}, ${this.dtype}, ${this.layout === 0 ? "row" : "col"})`;
  }
};
var JabrMatrix = class extends MatrixLike {
  rows;
  cols;
  dtype;
  layout;
  ld;
  data;
  offset;
  constructor(...args) {
    super();
    initMatrix(this, 0, args);
  }
  _kind() {
    return "dense";
  }
  _denseInfo() {
    return {
      ref: {
        data: this.data,
        offset: this.offset,
        rows: this.rows,
        cols: this.cols,
        ld: this.ld,
        layout: this.layout
      },
      transpose: false,
      conj: false
    };
  }
  _elementComponentOffset(i, j) {
    if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= this.rows || j >= this.cols) {
      throw new RangeError(
        `matrix index (${i}, ${j}) out of bounds for ${this.rows}\xD7${this.cols}`
      );
    }
    const elem = this.layout === 0 ? this.offset + i * this.ld + j : this.offset + j * this.ld + i;
    return elem * components(this.dtype);
  }
  get(i, j) {
    return readScalarAt(this.data, this._elementComponentOffset(i, j), this.dtype);
  }
  set(i, j, value) {
    writeScalarAt(this.data, this._elementComponentOffset(i, j), this.dtype, value);
    return this;
  }
  copy() {
    const out = allocateMatrix(this.layout, this.rows, this.cols, this.dtype, this._jabr);
    for (let i = 0; i < this.rows; i++) {
      for (let j = 0; j < this.cols; j++) out.set(i, j, this.get(i, j));
    }
    return out;
  }
  toArray() {
    const out = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }
  storage() {
    const comps = components(this.dtype);
    const span = spanElements(this.rows, this.cols, this.ld, this.layout);
    return this.data.subarray(this.offset * comps, (this.offset + span) * comps);
  }
  /** Alias for the underlying typed array view (for plain dense matrices). */
  get typedArray() {
    return this.data;
  }
};
var RowMajorMatrix = class extends JabrMatrix {
  constructor(...args) {
    super(...args);
  }
};
var ColMajorMatrix = class extends JabrMatrix {
  constructor(...args) {
    super(...args);
    initMatrix(this, 1, args);
  }
};
function inferDtypeFromNested(source) {
  if (!source || source.length === 0) return "f64";
  const row = source[0];
  if (row == null) return "f64";
  if (Array.isArray(row) || ArrayBuffer.isView(row)) {
    for (let j = 0; j < row.length; j++) {
      const v = row[j];
      if (v === void 0 || v === null) continue;
      if (isComplexValue(v)) return "c64";
      return "f64";
    }
  }
  if (isComplexValue(row)) return "c64";
  return "f64";
}
function nestedShape(source) {
  if (!Array.isArray(source) && !ArrayBuffer.isView(source)) {
    throw new InvalidArgument("expected a nested array or typed array");
  }
  const rows = source.length;
  if (rows === 0) return [0, 0];
  const first = source[0];
  if (!Array.isArray(first) && !ArrayBuffer.isView(first)) return [rows, 1];
  const cols = first.length;
  return [rows, cols];
}
function getNestedValue(source, i, j) {
  const row = source[i];
  if (row == null) throw new DimensionMismatch(`row ${i} is missing`);
  const v = row[j];
  if (v === void 0) throw new DimensionMismatch(`row ${i} has no column ${j}`);
  return v;
}
function isFlatTypedArray(value) {
  return value instanceof Float32Array || value instanceof Float64Array;
}
function isFlatNumericArray(value) {
  return Array.isArray(value) && (value.length === 0 || typeof value[0] === "number");
}
var DENSE_OPTION_KEYS = ["dtype", "ld", "data", "offset", "layout", "copy"];
function denseOptions(opts, target) {
  checkOptions(opts, DENSE_OPTION_KEYS, target.constructor.name);
  return opts ?? {};
}
function initMatrix(target, forcedLayout, args) {
  const opts = {};
  let rows;
  let cols;
  let layout = forcedLayout;
  let dtype;
  let ld;
  let offset = 0;
  let data;
  const first = args[0];
  if (typeof first === "number") {
    rows = first;
    cols = Number(args[1]);
    Object.assign(opts, denseOptions(args[2], target));
    if (opts.layout !== void 0) layout = layoutCode(opts.layout);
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
    if (opts.data !== void 0) {
      data = ensureTypedArray(dtype, opts.data, required, target.constructor.name);
    } else {
      data = new (typedArrayFor(dtype))(required);
    }
  } else if (isFlatTypedArray(first) && typeof args[1] === "number" && typeof args[2] === "number") {
    const raw = first;
    rows = args[1];
    cols = args[2];
    Object.assign(opts, denseOptions(args[3], target));
    if (opts.layout !== void 0) layout = layoutCode(opts.layout);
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
      if (raw.length < required) {
        throw new DimensionMismatch(
          `${target.constructor.name}: buffer has ${raw.length / components(dtype)} scalar elements, need at least ${required / components(dtype)}`
        );
      }
      data = new (typedArrayFor(dtype))(required);
      for (let i = 0; i < required; i++) data[i] = raw[i];
    } else {
      data = ensureTypedArray(dtype, raw, required, target.constructor.name);
    }
  } else if (isFlatNumericArray(first) && typeof args[1] === "number" && typeof args[2] === "number") {
    rows = args[1];
    cols = args[2];
    Object.assign(opts, denseOptions(args[3], target));
    if (opts.layout !== void 0) layout = layoutCode(opts.layout);
    dtype = opts.dtype ?? "f64";
    checkDtype(dtype);
    ld = opts.ld ?? (layout === 0 ? cols : rows);
    validateShape(rows, cols, ld, layout, target.constructor.name);
    offset = opts.offset ?? 0;
    if (!Number.isInteger(offset) || offset < 0)
      throw new RangeError("offset must be a non-negative integer");
    const span = spanElements(rows, cols, ld, layout);
    const required = (offset + span) * components(dtype);
    if (first.length < required) {
      throw new DimensionMismatch(
        `${target.constructor.name}: array has ${first.length / components(dtype)} scalar elements, need at least ${required / components(dtype)}`
      );
    }
    data = new (typedArrayFor(dtype))(required);
    for (let i = 0; i < required; i++) data[i] = Number(first[i]);
  } else if (Array.isArray(first) || ArrayBuffer.isView(first)) {
    const source = first;
    Object.assign(opts, denseOptions(args[1], target));
    if (opts.layout !== void 0) layout = layoutCode(opts.layout);
    [rows, cols] = nestedShape(source);
    dtype = opts.dtype ?? inferDtypeFromNested(source);
    checkDtype(dtype);
    const flat = isFlatTypedArray(source);
    if (flat && args[1] && typeof args[1] === "object" && typeof args[1].ld === "number") {
    }
    ld = opts.ld ?? (layout === 0 ? cols : rows);
    validateShape(rows, cols, ld, layout, target.constructor.name);
    offset = 0;
    const span = spanElements(rows, cols, ld, layout);
    data = new (typedArrayFor(dtype))(span * components(dtype));
    const comps = components(dtype);
    if (rows === 1 && cols > 0 && isFlatTypedArray(source[0])) {
    }
    for (let i = 0; i < rows; i++) {
      const row = source[i];
      if (!Array.isArray(row) && !ArrayBuffer.isView(row)) {
        throw new DimensionMismatch(`row ${i} is not an array`);
      }
      if (row.length !== cols) {
        throw new DimensionMismatch(`row ${i} has length ${row.length}, expected ${cols}`);
      }
      for (let j = 0; j < cols; j++) {
        const v = getNestedValue(source, i, j);
        const elem = layout === 0 ? i * ld + j : j * ld + i;
        writeScalarAt(data, elem * comps, dtype, v);
      }
    }
  } else if (typeof first === "object" && first !== null && "rows" in first && "cols" in first) {
    const src = first;
    rows = src.rows;
    cols = src.cols;
    Object.assign(opts, denseOptions(args[1], target));
    if (opts.layout !== void 0) layout = layoutCode(opts.layout);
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
          if (isComplex(dtype) && !isComplex(src.dtype)) v = { re: v, im: 0 };
          else if (!isComplex(dtype) && isComplex(src.dtype)) v = v.re;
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
function allocateMatrix(layout, rows, cols, dtype = "f64", owner, ld) {
  checkDtype(dtype);
  const code = typeof layout === "string" ? layoutCode(layout) : layout;
  const useLd = ld ?? (code === 0 ? cols : rows);
  validateShape(rows, cols, useLd, code, "allocateMatrix");
  const span = spanElements(rows, cols, useLd, code);
  const data = new (typedArrayFor(dtype))(span * components(dtype));
  const m = Object.create(
    code === 0 ? RowMajorMatrix.prototype : ColMajorMatrix.prototype
  );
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
function matrixFromRef(owner, ref, dtype) {
  const m = Object.create(
    ref.layout === 0 ? RowMajorMatrix.prototype : ColMajorMatrix.prototype
  );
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
function matrixFromNested(source, layout, options = {}, owner) {
  const code = typeof layout === "string" ? layoutCode(layout) : layout;
  const opts = { ...options, layout: code === 0 ? "row" : "col" };
  const m = code === 0 ? new RowMajorMatrix(source, opts) : new ColMajorMatrix(source, opts);
  m._jabr = owner;
  return m;
}
function matrixFromFlat(data, rows, cols, layout, options = {}, owner) {
  const code = typeof layout === "string" ? layoutCode(layout) : layout;
  const opts = { ...options, layout: code === 0 ? "row" : "col" };
  const m = code === 0 ? new RowMajorMatrix(data, rows, cols, opts) : new ColMajorMatrix(data, rows, cols, opts);
  m._jabr = owner;
  return m;
}
function makeOpView(base, transpose, conj) {
  if (base instanceof OpView) {
    const t = base._transpose !== transpose;
    const c = base._conj !== conj;
    if (!t && !c) return base._base;
    return new OpView(base._base, t, c);
  }
  if (!transpose && !conj) return base;
  return new OpView(base, transpose, conj);
}
var OpView = class extends MatrixLike {
  _base;
  _transpose;
  _conj;
  rows;
  cols;
  dtype;
  layout;
  constructor(base, transpose, conj) {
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
  _kind() {
    return "dense";
  }
  _denseInfo() {
    const info = this._base._denseInfo();
    return {
      ref: info.ref,
      transpose: info.transpose !== this._transpose,
      conj: info.conj !== this._conj
    };
  }
  map(i, j) {
    if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= this.rows || j >= this.cols) {
      throw new RangeError(
        `matrix index (${i}, ${j}) out of bounds for ${this.rows}\xD7${this.cols}`
      );
    }
    return this._transpose ? [j, i] : [i, j];
  }
  get(i, j) {
    const [bi, bj] = this.map(i, j);
    let v = this._base.get(bi, bj);
    if (this._conj && isComplex(this.dtype)) v = conjValue(this.dtype, v);
    return v;
  }
  set(i, j, value) {
    const [bi, bj] = this.map(i, j);
    const stored = this._conj ? conjValue(this.dtype, value) : value;
    this._base.set(bi, bj, stored);
    return this;
  }
  copy() {
    return materializeMatrixLike(this);
  }
  toArray() {
    const out = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }
  transpose() {
    return makeOpView(this._base, !this._transpose, this._conj);
  }
  adjoint() {
    return makeOpView(this._base, !this._transpose, !this._conj);
  }
  conj() {
    return makeOpView(this._base, this._transpose, !this._conj);
  }
  lower() {
    return new TriangularView(this, false, false);
  }
  upper() {
    return new TriangularView(this, true, false);
  }
  unitlower() {
    return new TriangularView(this, false, true);
  }
  unitupper() {
    return new TriangularView(this, true, true);
  }
  symmetric(uplo = "U") {
    const upper = typeof uplo === "boolean" ? uplo : String(uplo).toUpperCase() !== "L";
    return new SymmetricView(this, upper, false);
  }
  hermitian(uplo = "U") {
    const upper = typeof uplo === "boolean" ? uplo : String(uplo).toUpperCase() !== "L";
    return new SymmetricView(this, upper, true);
  }
};
function materializeMatrixLike(src) {
  const layout = src.layout;
  const out = allocateMatrix(layout, src.rows, src.cols, src.dtype, src._jabr);
  for (let i = 0; i < src.rows; i++) {
    for (let j = 0; j < src.cols; j++) out.set(i, j, src.get(i, j));
  }
  return out;
}
function plainDenseRef(src, what, output = false) {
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
      layout: r.layout === 0 ? 1 : 0
    };
  }
  if (output) throw new InvalidArgument(`${what}: cannot write through a conjugated complex view`);
  return materializeMatrixLike(src)._denseInfo().ref;
}
var TriangularView = class _TriangularView extends MatrixLike {
  _base;
  isUpper;
  unit;
  rows;
  cols;
  dtype;
  layout;
  constructor(base, upper, unit) {
    super();
    if (base.rows !== base.cols) {
      throw new DimensionMismatch(
        `triangular view requires a square matrix, got ${base.rows}\xD7${base.cols}`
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
  _kind() {
    return "tri";
  }
  _denseInfo() {
    throw new InvalidArgument("a triangular view has no dense descriptor; use _resolveTri()");
  }
  _resolveTri() {
    const info = this._base._denseInfo();
    return {
      ref: info.ref,
      upper: this.isUpper !== info.transpose,
      unit: this.unit,
      transpose: info.transpose,
      conj: info.conj
    };
  }
  _inTriangle(i, j) {
    return this.isUpper ? i <= j : i >= j;
  }
  get(i, j) {
    if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= this.rows || j >= this.cols) {
      throw new RangeError(
        `matrix index (${i}, ${j}) out of bounds for ${this.rows}\xD7${this.cols}`
      );
    }
    if (!this._inTriangle(i, j)) return zeroScalar(this.dtype);
    if (this.unit && i === j) return oneScalar(this.dtype);
    return this._base.get(i, j);
  }
  set(i, j, value) {
    if (!this._inTriangle(i, j)) {
      throw new InvalidArgument("cannot write outside the stored triangle of a triangular view");
    }
    if (this.unit && i === j) {
      throw new InvalidArgument("cannot write the diagonal of a unit triangular view");
    }
    this._base.set(i, j, value);
    return this;
  }
  copy() {
    return materializeMatrixLike(this);
  }
  toArray() {
    const out = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }
  transpose() {
    return new _TriangularView(this._base.transpose(), !this.isUpper, this.unit);
  }
  adjoint() {
    return new _TriangularView(this._base.adjoint(), !this.isUpper, this.unit);
  }
  conj() {
    return new _TriangularView(this._base.conj(), this.isUpper, this.unit);
  }
};
var SymmetricView = class _SymmetricView extends MatrixLike {
  _base;
  isUpper;
  isHermitian;
  rows;
  cols;
  dtype;
  layout;
  constructor(base, upper, herm) {
    super();
    if (base.rows !== base.cols) {
      throw new DimensionMismatch(
        `symmetric view requires a square matrix, got ${base.rows}\xD7${base.cols}`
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
  _kind() {
    return "sym";
  }
  _denseInfo() {
    throw new InvalidArgument("a symmetric view has no dense descriptor; use _resolveSym()");
  }
  _resolveSym() {
    const info = this._base._denseInfo();
    return {
      ref: info.ref,
      upper: this.isUpper !== info.transpose,
      herm: this.isHermitian,
      // The opposite triangle of the base storage holds the conjugates of a
      // Hermitian matrix's entries, so a transposed base flips conjugation.
      conjA: info.conj !== (this.isHermitian && info.transpose)
    };
  }
  _inTriangle(i, j) {
    return this.isUpper ? i <= j : i >= j;
  }
  get(i, j) {
    if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= this.rows || j >= this.cols) {
      throw new RangeError(
        `matrix index (${i}, ${j}) out of bounds for ${this.rows}\xD7${this.cols}`
      );
    }
    let v;
    if (this._inTriangle(i, j)) {
      v = this._base.get(i, j);
    } else {
      v = this._base.get(j, i);
      if (this.isHermitian && isComplex(this.dtype)) v = conjValue(this.dtype, v);
    }
    if (this.isHermitian && i === j) {
      v = isComplex(this.dtype) ? v.re : v;
    }
    return v;
  }
  set(i, j, value) {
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
  copy() {
    return materializeMatrixLike(this);
  }
  toArray() {
    const out = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }
  transpose() {
    if (this.isHermitian) return new _SymmetricView(this._base.conj(), this.isUpper, true);
    return this;
  }
  adjoint() {
    if (this.isHermitian) return this;
    return new _SymmetricView(this._base.conj(), this.isUpper, false);
  }
  conj() {
    return new _SymmetricView(this._base.conj(), this.isUpper, this.isHermitian);
  }
};
var JabrVector = class _JabrVector {
  length;
  dtype;
  data;
  offset;
  inc;
  _jabr;
  constructor(...args) {
    const first = args[0];
    const opts = typeof args[1] === "object" && args[1] !== null ? args[1] : {};
    let len;
    let dtype;
    let data;
    let offset = opts.offset ?? 0;
    let inc = opts.inc ?? 1;
    if (typeof first === "number") {
      len = first;
      dtype = opts.dtype ?? (typeof args[1] === "string" ? args[1] : args[2]?.dtype ?? "f64");
      if (!Number.isInteger(len) || len < 0)
        throw new RangeError("vector length must be a non-negative integer");
      const span2 = len === 0 ? 0 : (len - 1) * Math.abs(inc) + 1;
      data = new (typedArrayFor(dtype))((offset + span2) * components(dtype));
    } else if (isFlatTypedArray(first)) {
      dtype = opts.dtype ?? (first instanceof Float32Array ? "f32" : "f64");
      checkDtype(dtype);
      data = typedArrayMatches(dtype, first) ? first : typedArrayFor(dtype).from(first);
      len = args[1] && typeof args[1] === "number" ? args[1] : data.length / components(dtype);
      if (typeof args[1] === "number" && typeof args[2] === "object") Object.assign(opts, args[2]);
      offset = opts.offset ?? 0;
      inc = opts.inc ?? 1;
    } else if (Array.isArray(first)) {
      len = first.length;
      dtype = opts.dtype ?? (first.some((v) => isComplexValue(v)) ? "c64" : "f64");
      const comps2 = components(dtype);
      const span2 = len === 0 ? 0 : (len - 1) * Math.abs(inc) + 1;
      data = new (typedArrayFor(dtype))((offset + span2) * comps2);
      for (let i = 0; i < len; i++) {
        const elem = offset + (inc >= 0 ? i * inc : (len - 1 - i) * Math.abs(inc));
        writeScalarAt(data, elem * comps2, dtype, first[i]);
      }
    } else if (typeof first === "object" && first !== null && "length" in first) {
      const src = first;
      len = src.length;
      dtype = opts.dtype ?? "f64";
      data = new (typedArrayFor(dtype))(len * components(dtype));
      const comps2 = components(dtype);
      for (let i = 0; i < len; i++) writeScalarAt(data, i * comps2, dtype, src[i]);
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
    if (span > 0 && data.length < (offset + span) * comps) {
      throw new DimensionMismatch(
        `vector buffer has ${data.length} components, need ${(offset + span) * comps} for length ${len}, offset ${offset} and inc ${inc}`
      );
    }
    this.length = len;
    this.dtype = dtype;
    this.data = data;
    this.offset = offset;
    this.inc = inc;
  }
  get size() {
    return this.length;
  }
  get shape() {
    return [this.length];
  }
  get ndim() {
    return 1;
  }
  get T() {
    return this;
  }
  tolist() {
    return this.toArray();
  }
  astype(dtype) {
    return copyAsDtypeVector(this, dtype, this._jabr);
  }
  conjugate() {
    return this.conj();
  }
  conj() {
    const out = allocateVector(this.length, this.dtype, this._jabr);
    for (let i = 0; i < this.length; i++) {
      out.set(i, conjValue(this.dtype, this.get(i)));
    }
    return out;
  }
  ravel() {
    return this.copy();
  }
  flatten() {
    return this.copy();
  }
  dot(other) {
    if (!this._jabr) throw new InvalidArgument("vector is not attached to a Jabr instance");
    return this._jabr.numpy.matmul(this, other);
  }
  matmul(other, opts) {
    if (!this._jabr) throw new InvalidArgument("vector is not attached to a Jabr instance");
    return this._jabr.numpy.matmul(this, other, opts);
  }
  _vecRef() {
    return {
      data: this.data,
      offset: this.offset,
      len: this.length,
      inc: this.inc
    };
  }
  _componentOffset(i) {
    if (!Number.isInteger(i) || i < 0 || i >= this.length) {
      throw new RangeError(`vector index ${i} out of bounds for length ${this.length}`);
    }
    const elem = this.inc >= 0 ? this.offset + i * this.inc : this.offset + (this.length - 1 - i) * Math.abs(this.inc);
    return elem * components(this.dtype);
  }
  get(i) {
    return readScalarAt(this.data, this._componentOffset(i), this.dtype);
  }
  set(i, value) {
    writeScalarAt(this.data, this._componentOffset(i), this.dtype, value);
    return this;
  }
  copy() {
    const out = new _JabrVector(this.length, { dtype: this.dtype });
    for (let i = 0; i < this.length; i++) out.set(i, this.get(i));
    out._jabr = this._jabr;
    return out;
  }
  toArray() {
    const out = new Array(this.length);
    for (let i = 0; i < this.length; i++) out[i] = this.get(i);
    return out;
  }
  toTypedArray() {
    const comps = components(this.dtype);
    const out = new (typedArrayFor(this.dtype))(this.length * comps);
    for (let i = 0; i < this.length; i++) {
      const v = this.get(i);
      writeScalarAt(out, i * comps, this.dtype, v);
    }
    return out;
  }
  storage() {
    const comps = components(this.dtype);
    const span = this.length === 0 ? 0 : (this.length - 1) * Math.abs(this.inc) + 1;
    return this.data.subarray(this.offset * comps, (this.offset + span) * comps);
  }
  get typedArray() {
    return this.data;
  }
};
function allocateVector(length, dtype = "f64", owner) {
  const v = new JabrVector(length, { dtype });
  v._jabr = owner;
  return v;
}
function copyAsDtypeMatrix(src, dtype, owner) {
  if (src.dtype === dtype && src._kind() === "dense" && src instanceof JabrMatrix) return src;
  const out = allocateMatrix(src.layout, src.rows, src.cols, dtype, owner ?? src._jabr);
  for (let i = 0; i < src.rows; i++) {
    for (let j = 0; j < src.cols; j++) {
      let v = src.get(i, j);
      if (isComplex(dtype) && !isComplex(src.dtype)) v = { re: v, im: 0 };
      else if (!isComplex(dtype) && isComplex(src.dtype)) v = realScalarValue(dtype, v);
      out.set(i, j, v);
    }
  }
  return out;
}
function copyAsDtypeVector(src, dtype, owner) {
  const length = src.length;
  const out = allocateVector(length, dtype, owner);
  for (let i = 0; i < length; i++) {
    let v = src[i] !== void 0 && !(src instanceof JabrVector) ? src[i] : src.get(i);
    if (isComplex(dtype) && !isComplexValue(v)) v = { re: Number(v), im: 0 };
    else if (!isComplex(dtype) && isComplexValue(v)) v = realScalarValue(dtype, v);
    out.set(i, v);
  }
  return out;
}

// typescript/src/blas.ts
init_types();
init_errors();

// typescript/src/packed.ts
init_types();
init_errors();
function packedLength(n) {
  return n * (n + 1) / 2;
}
function packedIndex(n, i, j, upper) {
  if (upper) {
    return i + j * (j + 1) / 2;
  }
  return i + (2 * n - j - 1) * j / 2;
}
function inferPackedDtype(source, opts) {
  if (opts.dtype) return opts.dtype;
  if (source && source.dtype) return source.dtype;
  const fromData = source && typeof source === "object" && !ArrayBuffer.isView(source) && "data" in source;
  const buf = fromData ? source.data : source;
  if (buf instanceof Float32Array) return "f32";
  if (buf instanceof Float64Array) return "f64";
  if (fromData && Array.isArray(buf) && buf.some(isComplexValue)) return "c64";
  if (Array.isArray(buf) && buf.some((v) => !ArrayBuffer.isView(v) && !Array.isArray(v) && isComplexValue(v)))
    return "c64";
  if (source && source.length) {
    for (let i = 0; i < source.length; i++) {
      const row = source[i];
      if (Array.isArray(row) || ArrayBuffer.isView(row)) {
        for (let j = 0; j < row.length; j++) {
          const v = row[j];
          if (isComplexValue(v)) return "c64";
        }
      }
    }
  }
  return "f64";
}
function isNumericComplex(v) {
  if (Array.isArray(v)) return v.length === 2 && v.every((x) => typeof x === "number");
  return isComplexValue(v) && typeof v.re === "number" && typeof v.im === "number";
}
function packedDataFromArray(raw, dtype) {
  const comps = components(dtype);
  const bad = raw.findIndex((v) => typeof v !== "number" && !isNumericComplex(v));
  if (bad >= 0) {
    throw new InvalidArgument(
      `packed matrix data entry ${bad} (${String(raw[bad])}) is not a number or complex value`
    );
  }
  if (raw.some((v) => typeof v !== "number")) {
    if (comps !== 2) {
      throw new InvalidArgument(`packed ${dtype} data must contain only numbers`);
    }
    if (raw.some((v) => typeof v === "number")) {
      throw new InvalidArgument(
        "packed matrix data mixes numbers and complex values; use only interleaved re, im numbers or only complex entries"
      );
    }
    const data = new (typedArrayFor(dtype))(raw.length * 2);
    raw.forEach((v, i) => writeScalarAt(data, i * 2, dtype, v));
    return data;
  }
  return typedArrayFor(dtype).from(raw);
}
var PackedMatrix = class _PackedMatrix extends MatrixLike {
  n;
  dtype;
  isUpper;
  unit;
  _herm;
  _tri;
  data;
  offset;
  layout = 0;
  constructor(kind, source, options = {}) {
    super();
    const what = kind === "sym" ? "packedSymmetric" : kind === "herm" ? "packedHermitian" : "packedTriangular";
    checkOptions(
      options,
      ["dtype", "uplo", "upper", "data", "n", "offset", ...kind === "tri" ? ["unit"] : []],
      what
    );
    options = options ?? {};
    this._herm = kind === "herm";
    this._tri = kind === "tri";
    const packedSource = source instanceof _PackedMatrix ? source : null;
    const upperOpt = boolOpt(options.upper, void 0, `${what}: upper`);
    const uploOpt = options.uplo === void 0 ? void 0 : normalizeUplo(options.uplo) === "U";
    if (upperOpt !== void 0 && uploOpt !== void 0 && upperOpt !== uploOpt)
      throw new InvalidArgument(
        `${what}: contradictory uplo=${String(options.uplo)} and upper=${String(upperOpt)}`
      );
    const upper = upperOpt ?? uploOpt ?? packedSource?.isUpper ?? true;
    this.isUpper = upper;
    this.unit = boolOpt(
      options.unit,
      this._tri && packedSource?._tri ? packedSource.unit : false,
      `${what}: unit`
    );
    const dtype = options.dtype ?? inferPackedDtype(source, options);
    if (dtype !== "f32" && dtype !== "f64" && dtype !== "c32" && dtype !== "c64") {
      throw new InvalidArgument(`unsupported dtype ${String(dtype)}`);
    }
    this.dtype = dtype;
    const comps = components(dtype);
    let n;
    let data;
    let offset = options.offset ?? 0;
    if (packedSource && packedSource.isUpper === upper && packedSource.dtype === dtype && packedSource._kind() === this._kind() && packedSource.unit === this.unit) {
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
        data = source;
      } else {
        const count = source.length / comps;
        n = Math.round((Math.sqrt(8 * count + 1) - 1) / 2);
        if (packedLength(n) !== count)
          throw new DimensionMismatch("packed matrix buffer length does not match n(n+1)/2");
        data = source;
      }
    } else if (source && typeof source === "object" && !(source instanceof _PackedMatrix) && "data" in source && "n" in source) {
      n = Number(source.n);
      const raw = source.data;
      if (raw instanceof Float32Array || raw instanceof Float64Array) {
        data = raw;
      } else if (Array.isArray(raw)) {
        data = packedDataFromArray(raw, dtype);
      } else {
        throw new InvalidArgument(
          "packed matrix data must be a Float32Array, Float64Array or array"
        );
      }
    } else if (source && typeof source === "object" && typeof source.get === "function" && typeof source.rows === "number" && typeof source.cols === "number") {
      if (source.rows !== source.cols) {
        throw new DimensionMismatch(
          `packed matrix source must be square, got ${source.rows}\xD7${source.cols}`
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
    } else if (Array.isArray(source) || source instanceof Float32Array || source instanceof Float64Array) {
      if (Array.isArray(source) && source.length > 0 && (Array.isArray(source[0]) || ArrayBuffer.isView(source[0]))) {
        n = source.length;
        for (let i = 0; i < n; i++) {
          if (source[i].length !== n)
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
        `packed matrix offset must be a non-negative integer, got ${offset}`
      );
    }
    if (data.BYTES_PER_ELEMENT !== typedArrayFor(dtype).BYTES_PER_ELEMENT) {
      throw new InvalidArgument(
        `packed matrix dtype ${dtype} does not match a ${data.constructor.name} buffer`
      );
    }
    const needed = (offset + packedLength(n)) * comps;
    if (data.length < needed) {
      throw new DimensionMismatch(
        `packed matrix buffer has ${data.length} values; order ${n} needs ${needed}`
      );
    }
    this.n = n;
    this.data = data;
    this.offset = offset;
  }
  get rows() {
    return this.n;
  }
  get cols() {
    return this.n;
  }
  _kind() {
    if (this._tri) return "packed-tri";
    return this._herm ? "packed-herm" : "packed-sym";
  }
  _denseInfo() {
    throw new InvalidArgument(
      "packed matrices have no dense descriptor; materialize with toMatrix()"
    );
  }
  _inStoredTriangle(i, j) {
    return this.isUpper ? i <= j : i >= j;
  }
  _checkIndex(i, j) {
    if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= this.n || j >= this.n) {
      throw new RangeError(
        `packed matrix index (${i}, ${j}) out of bounds for ${this.n}\xD7${this.n}`
      );
    }
  }
  get(i, j) {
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
    if (mirrored && this._herm && isComplex(this.dtype)) v = conjValue(this.dtype, v);
    if (this._herm && i === j) v = isComplex(this.dtype) ? v.re : v;
    return v;
  }
  set(i, j, value) {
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
  storage() {
    const comps = components(this.dtype);
    return this.data.subarray(this.offset * comps, (this.offset + packedLength(this.n)) * comps);
  }
  toMatrix() {
    const out = allocateMatrix(1, this.n, this.n, this.dtype, this._jabr);
    for (let i = 0; i < this.n; i++) {
      for (let j = 0; j < this.n; j++) out.set(i, j, this.get(i, j));
    }
    return out;
  }
  copy() {
    return this.toMatrix();
  }
  toArray() {
    const out = new Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const row = new Array(this.n);
      for (let j = 0; j < this.n; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }
  transpose() {
    const M = this.toMatrix().transpose();
    return M;
  }
  adjoint() {
    const M = this.toMatrix().adjoint();
    return M;
  }
  conj() {
    return this.toMatrix().conj();
  }
};
var PackedSymmetric = class extends PackedMatrix {
  constructor(source, options = {}) {
    super("sym", source, options);
  }
};
var PackedHermitian = class extends PackedMatrix {
  constructor(source, options = {}) {
    super("herm", source, options);
  }
};
var PackedTriangular = class extends PackedMatrix {
  constructor(source, options = {}) {
    super("tri", source, options);
  }
};
function isPacked(value) {
  return value instanceof PackedMatrix;
}
function rankUpdate(owner, P, x, yOrOptions, maybeOptions) {
  if (!isPacked(P)) throw new InvalidArgument("rankUpdate expects a packed matrix");
  let y = null;
  let opts = {};
  const isScalarArg = (v) => typeof v === "number" || v && typeof v === "object" && !Array.isArray(v) && !ArrayBuffer.isView(v) && !("get" in v) && "re" in v && "im" in v;
  if (yOrOptions === void 0 || yOrOptions === null) {
    opts = maybeOptions ?? {};
  } else if (isScalarArg(yOrOptions)) {
    opts = { ...maybeOptions ?? {}, alpha: yOrOptions };
  } else if (yOrOptions && typeof yOrOptions === "object" && !Array.isArray(yOrOptions) && !ArrayBuffer.isView(yOrOptions) && !("get" in yOrOptions)) {
    opts = yOrOptions;
  } else {
    y = yOrOptions;
    opts = isScalarArg(maybeOptions) ? { alpha: maybeOptions } : maybeOptions ?? {};
  }
  checkOptions(opts, ["alpha"], "rankUpdate");
  opts = opts ?? {};
  if (P._kind() === "packed-tri")
    throw new InvalidArgument(
      "rankUpdate needs a packed symmetric or Hermitian matrix; a triangular matrix plus a symmetric update is not triangular"
    );
  const dtype = P.dtype;
  const tag = dtype;
  for (const v of y === null || y === void 0 ? [x] : [x, y]) {
    const vdt = isJabrVector(v) ? v.dtype : v instanceof Float64Array ? "f64" : v instanceof Float32Array ? "f32" : void 0;
    if (vdt !== void 0 && promoteDtype(dtype, vdt) !== dtype)
      throw new InvalidArgument(
        `rankUpdate: P has dtype ${dtype} but the vector has dtype ${vdt}; P is updated in place and Jabr never narrows. Use P of dtype ${promoteDtype(dtype, vdt)} (or convert the vector explicitly)`
      );
  }
  const xv = owner._toVector(x, dtype);
  if (xv.length !== P.n)
    throw new DimensionMismatch(
      `rankUpdate: vector length ${xv.length} != packed matrix size ${P.n}`
    );
  let yv = null;
  if (y !== null && y !== void 0) {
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
        { kind: "scalar", value: alpha, tag }
      ],
      "i32",
      "spr2"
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
        { kind: "scalar", value: alpha, tag }
      ],
      "i32",
      "spr"
    );
  }
  return P;
}

// typescript/src/blas.ts
function parseOp(value, fallback = "N") {
  if (value === void 0) return fallback;
  if (typeof value === "boolean") return value ? "T" : "N";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "N" || v === "NONE" || v === "NO") return "N";
    if (v === "T" || v === "TRANSPOSE") return "T";
    if (v === "C" || v === "ADJOINT" || v === "CONJTRANSPOSE") return "C";
  }
  throw new InvalidArgument(`invalid BLAS option ${String(value)}`);
}
function parseUplo(value, fallback = "U") {
  if (value === void 0) return fallback;
  if (typeof value === "boolean") return value ? "U" : "L";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "U" || v === "UPPER") return "U";
    if (v === "L" || v === "LOWER") return "L";
  }
  throw new InvalidArgument(`invalid uplo ${String(value)}`);
}
function uploOf(opts, what, fallback = "U") {
  const upper = boolOpt(opts.upper, void 0, `${what}: upper`);
  if (upper === void 0) return parseUplo(opts.uplo, fallback);
  const fromUpper = upper ? "U" : "L";
  if (opts.uplo !== void 0 && parseUplo(opts.uplo) !== fromUpper)
    throw new InvalidArgument(
      `${what}: contradictory uplo=${String(opts.uplo)} and upper=${String(upper)}`
    );
  return fromUpper;
}
function parseSide(value) {
  if (value === void 0) return "L";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "L" || v === "LEFT") return "L";
    if (v === "R" || v === "RIGHT") return "R";
  }
  throw new InvalidArgument(`invalid side ${String(value)}: use "L" or "R"`);
}
var UPLO_KEYS = ["uplo", "upper"];
var TRI_V_KEYS = [...UPLO_KEYS, "transa", "trans", "diag"];
var PACKED_KEYS = ["dtype", "n", "size", ...UPLO_KEYS, "herm", "unit"];
var SPMM_KEYS = [...PACKED_KEYS, "side", "beta", "conj_a"];
function parseDiag(value, fallback = "N") {
  if (value === void 0) return fallback;
  if (typeof value === "boolean") return value ? "U" : "N";
  if (typeof value === "string") {
    const v = value.trim().toUpperCase();
    if (v === "N" || v === "NONUNIT") return "N";
    if (v === "U" || v === "UNIT") return "U";
  }
  throw new InvalidArgument(`invalid diag ${String(value)}`);
}
function opCodeFrom(v) {
  if (v === "N") return 0;
  if (v === "T") return 1;
  return 3;
}
function applyOp(M, op) {
  return op === "N" ? M : op === "T" ? M.transpose() : M.adjoint();
}
function opRows(M, trans) {
  return parseOp(trans, "N") === "N" ? M.rows : M.cols;
}
function inplaceDtypeError(name, what, have, tag) {
  return new InvalidArgument(
    `${name}: ${what} has dtype ${have} but the mixed-dtype operation needs ${tag}; ${what} is updated in place, so it cannot be promoted without losing the update. Convert it first (e.g. ${what}.astype("${tag}")) and use that array`
  );
}
function promotePackedStorage(storage, from, to, count) {
  const cf = components(from);
  const ct = components(to);
  const out = new (typedArrayFor(to))(count * ct);
  for (let i = 0; i < count; i++) {
    out[i * ct] = storage[i * cf];
    if (ct === 2) out[i * ct + 1] = cf === 2 ? storage[i * cf + 1] : 0;
  }
  return out;
}
var BLAS = class {
  owner;
  constructor(owner) {
    this.owner = owner;
  }
  get_num_threads() {
    return this.owner.get_num_threads();
  }
  set_num_threads(n) {
    this.owner.set_num_threads(n);
  }
  ws(tag, threads, ws) {
    return this.owner._workspaceHandle(tag, threads, ws);
  }
  vec(x, dtype) {
    return this.owner._toVector(x, dtype);
  }
  mat(A, dtype) {
    return this.owner._toMatrix(A, dtype);
  }
  /** The dtype an operand has on its own (before any promotion). */
  vdt(x) {
    return isJabrVector(x) ? x.dtype : this.vec(x).dtype;
  }
  mdt(A) {
    return isMatrixLike(A) ? A.dtype : this.mat(A).dtype;
  }
  /**
   * A vector operand BLAS updates in place. Its storage must already hold
   * `tag` data: a converted copy would leave the caller's vector unchanged, so
   * a mismatch is an error instead of a silent promotion. (A plain JS array
   * always gets fresh storage, returned as the result, so it may convert.)
   */
  inplaceVec(x, tag, name, what) {
    if (isJabrVector(x)) {
      if (x.dtype !== tag) throw inplaceDtypeError(name, what, x.dtype, tag);
      return x;
    }
    if (x instanceof Float32Array || x instanceof Float64Array) {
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
  inplaceMat(A, tag, name, what) {
    if (!isMatrixLike(A)) return this.mat(A, tag);
    if (A.dtype !== tag) throw inplaceDtypeError(name, what, A.dtype, tag);
    if (A._kind() !== "dense")
      throw new InvalidArgument(
        `${name}: ${what} is updated in place, but a ${A._kind()} view has no dense storage to write and Jabr never updates a hidden copy; pass the underlying dense matrix`
      );
    return A;
  }
  checkVec(v, what) {
    if (v.inc === 0 && v.length > 0)
      throw new InvalidArgument(`${what}: vector stride must be nonzero`);
  }
  // Level 1 ---------------------------------------------------------------
  dotu(x, y) {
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
        { kind: "scalarOut", tag }
      ],
      "i32",
      "dotu"
    );
    return res.outs[0];
  }
  dotc(x, y) {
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
        { kind: "scalarOut", tag }
      ],
      "i32",
      "dotc"
    );
    return res.outs[0];
  }
  dot(x, y) {
    const xv = this.vec(x);
    if (isComplex(xv.dtype)) return this.dotc(x, y);
    return this.dotu(x, y);
  }
  nrm2(x) {
    const xv = this.vec(x);
    this.checkVec(xv, "nrm2");
    const res = this.owner._abi.callStatus(
      xv.dtype,
      "nrm2",
      [
        { kind: "vec", value: xv._vecRef() },
        { kind: "realOut", tag: xv.dtype }
      ],
      "i32",
      "nrm2"
    );
    return Number(res.outs[0]);
  }
  asum(x) {
    const xv = this.vec(x);
    this.checkVec(xv, "asum");
    const res = this.owner._abi.callStatus(
      xv.dtype,
      "asum",
      [
        { kind: "vec", value: xv._vecRef() },
        { kind: "realOut", tag: xv.dtype }
      ],
      "i32",
      "asum"
    );
    return Number(res.outs[0]);
  }
  iamax(x) {
    const xv = this.vec(x);
    this.checkVec(xv, "iamax");
    const res = this.owner._abi.callStatus(
      xv.dtype,
      "iamax",
      [{ kind: "vec", value: xv._vecRef() }, { kind: "sizeOut" }],
      "i32",
      "iamax"
    );
    return Number(res.outs[0]);
  }
  axpy(alpha, x, y) {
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
        { kind: "vec", value: yv._vecRef(), dir: "inout" }
      ],
      "i32",
      "axpy"
    );
    return yv;
  }
  axpby(alpha, x, beta, y) {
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
        { kind: "vec", value: yv._vecRef(), dir: "inout" }
      ],
      "i32",
      "axpby"
    );
    return yv;
  }
  scal(alpha, x) {
    const xv = this.vec(x);
    this.owner._abi.callStatus(
      xv.dtype,
      "scal",
      [
        { kind: "scalar", value: alpha, tag: xv.dtype },
        { kind: "vec", value: xv._vecRef(), dir: "inout" }
      ],
      "i32",
      "scal"
    );
    return xv;
  }
  copy(x, y) {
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
        { kind: "vec", value: yv._vecRef(), dir: "inout" }
      ],
      "i32",
      "copy"
    );
    return yv;
  }
  swap(x, y) {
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
        { kind: "vec", value: yv0._vecRef(), dir: "inout" }
      ],
      "i32",
      "swap"
    );
    return [xv0, yv0];
  }
  rot(x, y, c, s) {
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
        { kind: "scalar", value: s, tag: xv.dtype }
      ],
      "i32",
      "rot"
    );
    return [xv, yv];
  }
  rotg(a, b) {
    const tag = isComplexValue(a) || isComplexValue(b) ? "c64" : "f64";
    const res = this.owner._abi.callStatus(
      tag,
      "rotg",
      [
        { kind: "scalarInout", value: a, tag },
        { kind: "scalar", value: b, tag },
        { kind: "realOut", tag },
        { kind: "scalarOut", tag }
      ],
      "i32",
      "rotg"
    );
    return { r: res.outs[0], c: Number(res.outs[1]), s: res.outs[2] };
  }
  rotm(x, y, param) {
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
        { kind: "realArray", tag, count: 5, value: param }
      ],
      "i32",
      "rotm"
    );
    return [xv, yv];
  }
  rotmg(d1, d2, x1, y1) {
    const tag = "f64";
    const res = this.owner._abi.callStatus(
      tag,
      "rotmg",
      [
        { kind: "realInout", value: d1, tag },
        { kind: "realInout", value: d2, tag },
        { kind: "realInout", value: x1, tag },
        { kind: "realInout", value: y1, tag },
        { kind: "realArray", tag, count: 5, dir: "out" }
      ],
      "i32",
      "rotmg"
    );
    return { d1: res.outs[0], d2: res.outs[1], x1: res.outs[2], param: res.outs[4] };
  }
  // Level 2 ---------------------------------------------------------------
  gemv(op, alpha, A, x, beta = 0, y) {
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
    let yv;
    if (y === void 0) {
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
        { kind: "vec", value: yv._vecRef(), dir: y !== void 0 ? "inout" : "out" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag }
      ],
      "i32",
      "gemv"
    );
    return yv;
  }
  ger(alpha, x, y, A) {
    return this._ger(alpha, x, y, A, false);
  }
  geru(alpha, x, y, A) {
    return this._ger(alpha, x, y, A, false);
  }
  gerc(alpha, x, y, A) {
    return this._ger(alpha, x, y, A, true);
  }
  _ger(alpha, x, y, A, conjY) {
    let tag = promoteDtype(this.vdt(x), this.vdt(y));
    if (A !== void 0) tag = promoteDtype(tag, this.mdt(A));
    const xv = this.vec(x, tag);
    const yv = this.vec(y, tag);
    const m = xv.length;
    const n = yv.length;
    const M = A === void 0 ? this.owner.zeros(m, n, { dtype: tag }) : this.inplaceMat(A, tag, "ger", "A");
    if (M.rows !== m || M.cols !== n)
      throw new DimensionMismatch(`ger: A is ${M.rows}\xD7${M.cols}, expected ${m}\xD7${n}`);
    this.owner._abi.callStatus(
      tag,
      "ger",
      [
        { kind: "mat", value: plainDenseRef(M, "blas", true), dir: "inout" },
        { kind: "vec", value: xv._vecRef() },
        { kind: "vec", value: yv._vecRef() },
        { kind: "scalar", value: alpha, tag },
        { kind: "int", value: conjY ? 1 : 0 }
      ],
      "i32",
      "ger"
    );
    return M;
  }
  symv(A, x, opts = {}) {
    checkOptions(opts, [...UPLO_KEYS, "herm", "alpha", "beta", "y"], "symv");
    opts = opts ?? {};
    const upper = uploOf(opts, "symv") === "U";
    const herm = boolOpt(opts.herm, void 0, "symv: herm");
    const alpha = opts.alpha ?? 1;
    const beta = opts.beta ?? 0;
    return this._symv(A, x, upper, herm, false, alpha, beta, opts.y);
  }
  hemv(A, x, opts = {}) {
    checkOptions(opts, [...UPLO_KEYS, "alpha", "beta", "y"], "hemv");
    opts = opts ?? {};
    const upper = uploOf(opts, "hemv") === "U";
    const alpha = opts.alpha ?? 1;
    const beta = opts.beta ?? 0;
    return this._symv(A, x, upper, true, false, alpha, beta, opts.y);
  }
  _symv(A, x, upper, hermOpt, conjA, alpha, beta, y) {
    let tag = promoteDtype(this.mdt(A), this.vdt(x));
    if (y !== void 0) tag = promoteDtype(tag, this.vdt(y));
    let herm = hermOpt ?? false;
    if (isMatrixLike(A) && A._kind() === "sym") {
      const viewHerm = Boolean(A.isHermitian);
      if (isComplex(tag) && hermOpt !== void 0 && hermOpt !== viewHerm)
        throw new InvalidArgument(
          `${hermOpt ? "hemv" : "symv"}: herm=${hermOpt} contradicts the ${viewHerm ? "Hermitian" : "complex symmetric"} view`
        );
      herm = viewHerm;
    }
    const M = this.mat(A, tag);
    const xv = this.vec(x, tag);
    if (M.rows !== M.cols)
      throw new DimensionMismatch(`symv: A must be square, got ${M.rows}\xD7${M.cols}`);
    if (xv.length !== M.rows)
      throw new DimensionMismatch(`symv: x length ${xv.length} != ${M.rows}`);
    const yv = y === void 0 ? allocateVector(M.rows, tag, this.owner) : this.inplaceVec(y, tag, "symv", "y");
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
        { kind: "vec", value: yv._vecRef(), dir: y !== void 0 ? "inout" : "out" },
        { kind: "scalar", value: alpha, tag: M.dtype },
        { kind: "scalar", value: beta, tag: M.dtype }
      ],
      "i32",
      "symv"
    );
    return yv;
  }
  trmv(A, x, opts = {}) {
    return this._trv("trmv", A, x, opts);
  }
  trsv(A, x, opts = {}) {
    return this._trv("trsv", A, x, opts);
  }
  _trv(name, A, x, opts) {
    checkOptions(opts, TRI_V_KEYS, name);
    opts = opts ?? {};
    let upper = uploOf(opts, name) === "U";
    const op = parseOp(opts.transa ?? opts.trans, "N");
    let unit = parseDiag(opts.diag, "N") === "U";
    if (isMatrixLike(A) && A._kind() === "tri") {
      const view = A;
      const viewUpper = Boolean(view.isUpper);
      if ((opts.uplo !== void 0 || opts.upper !== void 0) && upper !== viewUpper)
        throw new InvalidArgument(
          `${name}: uplo contradicts the ${viewUpper ? "upper" : "lower"} triangular view`
        );
      if (opts.diag !== void 0 && !unit && view.unit)
        throw new InvalidArgument(`${name}: diag="N" contradicts the unit-diagonal view`);
      upper = viewUpper;
      unit = unit || Boolean(view.unit);
    }
    const tag = promoteDtype(this.mdt(A), this.vdt(x));
    const M = this.mat(A, tag);
    const xv = this.inplaceVec(x, tag, name, "x");
    if (M.rows !== M.cols || xv.length !== M.rows)
      throw new DimensionMismatch(`${name}: dimension mismatch`);
    const opCode2 = opCodeFrom(op);
    this.owner._abi.callStatus(
      M.dtype,
      name,
      [
        { kind: "mat", value: plainDenseRef(M, "blas") },
        { kind: "int", value: upper ? 1 : 0 },
        { kind: "int", value: opCode2 },
        { kind: "int", value: unit ? 1 : 0 },
        { kind: "vec", value: xv._vecRef(), dir: "inout" }
      ],
      "i32",
      name
    );
    return xv;
  }
  syr(A, alpha, x, opts = {}) {
    return this._syr(A, alpha, x, opts, false);
  }
  her(A, alpha, x, opts = {}) {
    return this._syr(A, alpha, x, opts, true);
  }
  _syr(A, alpha, x, opts, herm) {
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
        { kind: "scalar", value: alpha, tag: M.dtype }
      ],
      "i32",
      "syr"
    );
    return M;
  }
  syr2(A, alpha, x, y, opts = {}) {
    return this._syr2(A, alpha, x, y, opts, false);
  }
  her2(A, alpha, x, y, opts = {}) {
    return this._syr2(A, alpha, x, y, opts, true);
  }
  _syr2(A, alpha, x, y, opts, herm) {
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
        { kind: "scalar", value: alpha, tag: M.dtype }
      ],
      "i32",
      "syr2"
    );
    return M;
  }
  gbmv(op, alpha, ab, m, kl, ku, x, beta = 0, y) {
    const opChar = parseOp(op, "N");
    const AB = this.mat(ab);
    const xv0 = this.vec(x);
    const tag = promoteDtype(AB.dtype, xv0.dtype);
    const ABm = AB.dtype === tag ? AB : this.mat(ab, tag);
    const xv = xv0.dtype === tag ? xv0 : this.vec(x, tag);
    const n = ABm.cols;
    const ylen = opChar === "N" ? m : n;
    const yv = y === void 0 ? allocateVector(ylen, tag, this.owner) : this.inplaceVec(y, tag, "gbmv", "y");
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
        { kind: "vec", value: yv._vecRef(), dir: y === void 0 ? "out" : "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag }
      ],
      "i32",
      "gbmv"
    );
    return yv;
  }
  sbmv(alpha, ab, k, x, opts = {}) {
    checkOptions(opts, [...UPLO_KEYS, "herm", "beta", "y", "conj_a"], "sbmv");
    opts = opts ?? {};
    const upper = uploOf(opts, "sbmv") === "U";
    const herm = boolOpt(opts.herm, false, "sbmv: herm");
    const conjA = boolOpt(opts.conj_a, false, "sbmv: conj_a");
    const beta = opts.beta ?? 0;
    let tag = promoteDtype(this.mdt(ab), this.vdt(x));
    if (opts.y !== void 0) tag = promoteDtype(tag, this.vdt(opts.y));
    const AB = this.mat(ab, tag);
    const xv = this.vec(x, tag);
    const n = AB.cols;
    if (xv.length !== n) throw new DimensionMismatch(`sbmv: x length ${xv.length} != ${n}`);
    const yv = opts.y === void 0 ? allocateVector(n, tag, this.owner) : this.inplaceVec(opts.y, tag, "sbmv", "y");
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
        { kind: "vec", value: yv._vecRef(), dir: opts.y === void 0 ? "out" : "inout" },
        { kind: "scalar", value: alpha, tag: AB.dtype },
        { kind: "scalar", value: beta, tag: AB.dtype }
      ],
      "i32",
      "sbmv"
    );
    return yv;
  }
  spmv(alpha, P, x, opts = {}) {
    checkOptions(opts, [...PACKED_KEYS, "beta", "y", "conj_a"], "spmv");
    opts = opts ?? {};
    const info = packedStorageInfo(P, opts, "spmv");
    const conjA = boolOpt(opts.conj_a, false, "spmv: conj_a");
    let tag = promoteDtype(info.tag, this.vdt(x));
    if (opts.y !== void 0) tag = promoteDtype(tag, this.vdt(opts.y));
    const storage = tag === info.tag ? info.storage : promotePackedStorage(info.storage, info.tag, tag, info.count);
    const xv = this.vec(x, tag);
    if (xv.length !== info.n)
      throw new DimensionMismatch(`spmv: x length ${xv.length} != ${info.n}`);
    const beta = opts.beta ?? 0;
    const yv = opts.y === void 0 ? allocateVector(info.n, tag, this.owner) : this.inplaceVec(opts.y, tag, "spmv", "y");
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
        { kind: "vec", value: yv._vecRef(), dir: opts.y === void 0 ? "out" : "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: beta, tag }
      ],
      "i32",
      "spmv"
    );
    return yv;
  }
  tbmv(alpha, ab, k, x, opts = {}) {
    return this._scaleResult(alpha, this._tbm("tbmv", ab, k, x, opts));
  }
  tbsv(alpha, ab, k, x, opts = {}) {
    return this._scaleResult(alpha, this._tbm("tbsv", ab, k, x, opts));
  }
  /** x = alpha*x after a triangular product/solve (op(A)^{-1}(alpha x) = alpha op(A)^{-1} x). */
  _scaleResult(alpha, xv) {
    const z = toComplex(alpha);
    const one = z.re === 1 && z.im === 0;
    if (!one) this.scal(alpha, xv);
    return xv;
  }
  _tbm(name, ab, k, x, opts) {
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
        { kind: "vec", value: xv._vecRef(), dir: "inout" }
      ],
      "i32",
      name
    );
    return xv;
  }
  tpmv(alpha, P, x, opts = {}) {
    return this._scaleResult(alpha, this._tpm("tpmv", P, x, opts));
  }
  tpsv(alpha, P, x, opts = {}) {
    return this._scaleResult(alpha, this._tpm("tpsv", P, x, opts));
  }
  _tpm(name, P, x, opts) {
    checkOptions(opts, [...PACKED_KEYS, "transa", "trans", "diag"], name);
    opts = opts ?? {};
    const info = packedStorageInfo(P, opts, name);
    const tag = promoteDtype(info.tag, this.vdt(x));
    const storage = tag === info.tag ? info.storage : promotePackedStorage(info.storage, info.tag, tag, info.count);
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
        { kind: "vec", value: xv._vecRef(), dir: "inout" }
      ],
      "i32",
      name
    );
    return xv;
  }
  spmm(alpha, P, B, opts = {}) {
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
  spmmInto(C, alpha, P, B, opts = {}) {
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
        { kind: "int", value: left ? 1 : 0 }
      ],
      "i32",
      "spmm"
    );
    return C;
  }
  tpmm(alpha, P, X, opts = {}) {
    return this._tpmm("tpmm", alpha, P, X, opts);
  }
  tpsm(alpha, P, X, opts = {}) {
    return this._tpmm("tpsm", alpha, P, X, opts);
  }
  _tpmm(name, alpha, P, X, opts) {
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
        { kind: "int", value: left ? 1 : 0 }
      ],
      "i32",
      name
    );
    return Xm;
  }
  gemmt(opA, opB, alpha, A, B, beta = 0, opts = {}) {
    checkOptions(opts, UPLO_KEYS, "gemmt");
    opts = opts ?? {};
    const Am = applyOp(this.mat(A), parseOp(opA, "N"));
    const Bm = applyOp(this.mat(B), parseOp(opB, "N"));
    const C = this.owner.zeros(Am.rows, Am.rows, { dtype: promoteDtype(Am.dtype, Bm.dtype) });
    this.owner.gemmtInto(C, Am, Bm, {
      alpha,
      beta,
      uplo: uploOf(opts, "gemmt")
    });
    return C;
  }
  // Level 3 convenience wrappers (delegate to the high-level kernel sugar) --
  gemm(opA, opB, A, B, alpha = 1, beta = 0) {
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const opa = parseOp(opA, "N");
    const opb = parseOp(opB, "N");
    const Aview = applyOp(Am, opa);
    const Bview = applyOp(Bm, opb);
    const C = this.owner.mul(Aview, Bview, { alpha });
    return C;
  }
  gemvRaw(op, alpha, A, x, beta = 0, y) {
    return this.gemv(op, alpha, A, x, beta, y);
  }
  symm(side, uplo, alpha, A, B, beta = 0) {
    const S = parseUplo(uplo, "U") === "U" ? "U" : "L";
    const left = String(side).toUpperCase() !== "R";
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const C = left ? this.owner.zeros(Am.rows, Bm.cols, {
      dtype: promoteDtype(Am.dtype, Bm.dtype),
      layout: Bm.layout === 0 ? "row" : "col"
    }) : this.owner.zeros(Bm.rows, Am.cols, {
      dtype: promoteDtype(Am.dtype, Bm.dtype),
      layout: Bm.layout === 0 ? "row" : "col"
    });
    this.owner.symmInto(C, isSymView(A) ? A : Am.symmetric(S), Bm, {
      side: left ? "L" : "R",
      uplo: S,
      alpha,
      beta
    });
    return C;
  }
  hemm(side, uplo, alpha, A, B, beta = 0) {
    const S = parseUplo(uplo, "U") === "U" ? "U" : "L";
    const left = String(side).toUpperCase() !== "R";
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const C = left ? this.owner.zeros(Am.rows, Bm.cols, {
      dtype: promoteDtype(Am.dtype, Bm.dtype),
      layout: Bm.layout === 0 ? "row" : "col"
    }) : this.owner.zeros(Bm.rows, Am.cols, {
      dtype: promoteDtype(Am.dtype, Bm.dtype),
      layout: Bm.layout === 0 ? "row" : "col"
    });
    this.owner.hemmInto(C, isSymView(A) ? A : Am.hermitian(S), Bm, {
      side: left ? "L" : "R",
      uplo: S,
      alpha,
      beta
    });
    return C;
  }
  syrk(uplo, trans, alpha, A, beta = 0) {
    const Am = this.mat(A);
    const n = opRows(Am, trans);
    const C = this.owner.zeros(n, n, { dtype: Am.dtype, layout: "row" });
    this.owner.syrkInto(C, Am, {
      uplo: parseUplo(uplo, "U") === "U" ? "U" : "L",
      trans: parseOp(trans, "N"),
      alpha,
      beta
    });
    return C;
  }
  herk(uplo, trans, alpha, A, beta = 0) {
    const Am = this.mat(A);
    const n = opRows(Am, trans);
    const C = this.owner.zeros(n, n, { dtype: Am.dtype, layout: "row" });
    this.owner.herkInto(C, Am, {
      uplo: parseUplo(uplo, "U") === "U" ? "U" : "L",
      trans: parseOp(trans, "N"),
      alpha,
      beta
    });
    return C;
  }
  syr2k(uplo, trans, alpha, A, B, beta = 0) {
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const n = opRows(Am, trans);
    const C = this.owner.zeros(n, n, {
      dtype: promoteDtype(Am.dtype, Bm.dtype),
      layout: "row"
    });
    this.owner.syr2kInto(C, Am, Bm, {
      uplo: parseUplo(uplo, "U") === "U" ? "U" : "L",
      trans: parseOp(trans, "N"),
      alpha,
      beta
    });
    return C;
  }
  her2k(uplo, trans, alpha, A, B, beta = 0) {
    const Am = this.mat(A);
    const Bm = this.mat(B);
    const n = opRows(Am, trans);
    const C = this.owner.zeros(n, n, {
      dtype: promoteDtype(Am.dtype, Bm.dtype),
      layout: "row"
    });
    this.owner.her2kInto(C, Am, Bm, {
      uplo: parseUplo(uplo, "U") === "U" ? "U" : "L",
      trans: parseOp(trans, "N"),
      alpha,
      beta
    });
    return C;
  }
  trmm(side, uplo, transa, diag, alpha, A, B) {
    const left = String(side).toUpperCase() !== "R";
    const Aview = isMatrixLike(A) && A._kind() === "tri" ? A : parseUplo(uplo, "U") === "U" ? this.mat(A).upper() : this.mat(A).lower();
    return left ? this.owner.trmm(Aview, this.mat(B), {
      side: "L",
      uplo: parseUplo(uplo, "U"),
      transa: parseOp(transa, "N"),
      diag: parseDiag(diag, "N"),
      alpha
    }) : this.owner.trmm(Aview, this.mat(B), {
      side: "R",
      uplo: parseUplo(uplo, "U"),
      transa: parseOp(transa, "N"),
      diag: parseDiag(diag, "N"),
      alpha
    });
  }
  trsm(side, uplo, transa, diag, alpha, A, B) {
    const left = String(side).toUpperCase() !== "R";
    const Aview = isMatrixLike(A) && A._kind() === "tri" ? A : parseUplo(uplo, "U") === "U" ? this.mat(A).upper() : this.mat(A).lower();
    return left ? this.owner.trsm(Aview, this.mat(B), {
      side: "L",
      uplo: parseUplo(uplo, "U"),
      transa: parseOp(transa, "N"),
      diag: parseDiag(diag, "N"),
      alpha
    }) : this.owner.trsm(Aview, this.mat(B), {
      side: "R",
      uplo: parseUplo(uplo, "U"),
      transa: parseOp(transa, "N"),
      diag: parseDiag(diag, "N"),
      alpha
    });
  }
};
function isSymView(A) {
  return isMatrixLike(A) && A._kind() === "sym";
}
function packedStorageInfo(P, opts, what) {
  if (P && P._kind && String(P._kind()).startsWith("packed") && typeof P.storage === "function") {
    const n = P.n ?? P.rows;
    const own = {
      n,
      size: n,
      dtype: P.dtype,
      herm: P._herm ?? String(P._kind()) === "packed-herm",
      unit: P.unit ?? false
    };
    for (const key of Object.keys(own)) {
      if (opts[key] !== void 0 && opts[key] !== own[key])
        throw new InvalidArgument(
          `${what}: option ${key}=${String(opts[key])} contradicts the packed matrix (${key}=${String(own[key])})`
        );
    }
    if (opts.uplo !== void 0 || opts.upper !== void 0) {
      const isUpper = P.isUpper ?? true;
      if (uploOf(opts, what) === "U" !== isUpper)
        throw new InvalidArgument(
          `${what}: option uplo contradicts the packed matrix's ${isUpper ? "upper" : "lower"} triangle`
        );
    }
    const count = packedLength(n);
    const storage = P.storage();
    const needed = count * components(P.dtype);
    if (storage.length < needed)
      throw new JabrError(
        `packed matrix buffer has ${storage.length} components, need ${needed} (was it resized or transferred?)`
      );
    return {
      tag: P.dtype,
      storage,
      n,
      count,
      upper: P.isUpper ?? true,
      herm: P._herm ?? String(P._kind()) === "packed-herm",
      unit: P.unit ?? false
    };
  }
  if (P instanceof Float32Array || P instanceof Float64Array || Array.isArray(P)) {
    const tag = opts.dtype ?? (P instanceof Float32Array ? "f32" : Array.isArray(P) && P.some((v) => typeof v !== "number") ? "c64" : "f64");
    if (Array.isArray(P)) P = packedDataFromArray(P, tag);
    if (opts.n !== void 0 && opts.size !== void 0 && opts.n !== opts.size)
      throw new InvalidArgument(`${what}: contradictory n=${opts.n} and size=${opts.size}`);
    const n = opts.n ?? opts.size;
    if (!Number.isInteger(n) || n < 0)
      throw new InvalidArgument("packed BLAS call requires { n } with a flat buffer");
    const count = n * (n + 1) / 2;
    if ((P instanceof Float32Array || P instanceof Float64Array) && P.BYTES_PER_ELEMENT !== typedArrayFor(tag).BYTES_PER_ELEMENT) {
      throw new InvalidArgument(
        `packed buffer is a ${P.constructor.name}, which does not match dtype ${tag}`
      );
    }
    const needed = count * components(tag);
    if (P.length < needed) {
      throw new DimensionMismatch(
        `packed buffer has ${P.length} values; order ${n} (${tag}) needs ${needed}`
      );
    }
    return {
      tag,
      storage: P,
      n,
      count,
      upper: uploOf(opts, what) === "U",
      herm: boolOpt(opts.herm, false, `${what}: herm`),
      unit: boolOpt(opts.unit, false, `${what}: unit`)
    };
  }
  throw new InvalidArgument("expected a packed matrix or flat packed buffer");
}
function createBLAS(owner) {
  const blas = new BLAS(owner);
  for (const key of Object.getOwnPropertyNames(BLAS.prototype)) {
    if (key === "constructor") continue;
    const desc = Object.getOwnPropertyDescriptor(BLAS.prototype, key);
    if (desc && typeof desc.value === "function")
      blas[key] = desc.value.bind(blas);
  }
  return blas;
}

// typescript/src/numpy.ts
init_types();
init_errors();
var WS_KEYS = ["threads", "ws", "workspace"];
var withWs = (...keys) => [...keys, ...WS_KEYS];
var isTyped = (x) => x instanceof Float32Array || x instanceof Float64Array || x instanceof Int32Array || x instanceof Uint32Array || x instanceof Int8Array || x instanceof Uint8Array || x instanceof Uint16Array || x instanceof BigInt64Array || x instanceof BigUint64Array;
function isScalar(x) {
  if (typeof x === "number") return true;
  if (x && typeof x === "object" && !Array.isArray(x) && !isTyped(x)) {
    return "re" in x && "im" in x;
  }
  return false;
}
function scalarValue(x) {
  if (typeof x === "number") return x;
  if (x && typeof x === "object" && "re" in x && "im" in x) return x;
  if (Array.isArray(x) && x.length === 2 && typeof x[0] === "number" && typeof x[1] === "number") {
    return { re: x[0], im: x[1] };
  }
  throw new InvalidArgument(`expected a number or complex scalar, got ${String(x)}`);
}
function isVectorLike(owner, x) {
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
function isMatrixLikeInput(x) {
  if (isMatrixLike(x)) return true;
  if (isJabrVector(x) || isTyped(x) || isScalar(x)) return false;
  if (Array.isArray(x)) {
    if (x.length === 0) return false;
    const first = x[0];
    if (Array.isArray(first) || isTyped(first)) return true;
  }
  return false;
}
function dtypeOfScalar(x) {
  if (x && typeof x === "object" && !Array.isArray(x) && "re" in x && "im" in x) return "c64";
  if (Array.isArray(x) && x.length === 2 && typeof x[0] === "number" && typeof x[1] === "number")
    return "c64";
  return null;
}
function convertValue(value, from, to) {
  if (isComplex(to) && !isComplex(from)) {
    const v = typeof value === "number" ? value : toComplex(value).re;
    return { re: v, im: 0 };
  }
  if (!isComplex(to) && isComplex(from)) {
    const c = toComplex(value);
    return c.re;
  }
  return value;
}
function convertScalar(tag, value) {
  if (isComplex(tag)) {
    const c = toComplex(value);
    return { re: c.re, im: c.im };
  }
  return typeof value === "number" ? value : toComplex(value).re;
}
function rowMajorCopy(owner, m) {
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
var NumpyLinalgAPI = class {
  owner;
  constructor(owner) {
    this.owner = owner;
  }
  norm(x, ord = null, axis = null, keepdims = false) {
    if (ord && typeof ord === "object" && !Array.isArray(ord)) {
      const o = ord;
      checkOptions(o, ["ord", "axis", "keepdims"], "norm");
      const kd = boolOpt(o.keepdims, false, "norm: keepdims");
      return computeNorm(this.owner, x, o.ord ?? null, o.axis ?? null, kd);
    }
    return computeNorm(this.owner, x, ord, axis, boolOpt(keepdims, false, "norm: keepdims"));
  }
  solve(a, b, opts = {}) {
    checkOptions(opts, withWs("trans", "assume_a", "assumeA", "lower", "check"), "solve");
    opts = opts ?? {};
    const owner = this.owner;
    const op = solveTrans(opts.trans ?? "N");
    const Araw = this._matrixOperand(a);
    const Am = op === "T" ? Araw.transpose() : op === "C" ? Araw.adjoint() : op === "J" ? Araw.conj() : Araw;
    const flip = op === "T" || op === "C";
    const bIsVector = isVectorLike(owner, b) || isJabrVector(b);
    let B;
    if (bIsVector) B = owner._toVector(b, void 0);
    else B = this._matrixOperand(b);
    const tag = promoteDtype(Am.dtype, B.dtype);
    const A = Am.dtype === tag ? Am : copyAsDtypeMatrix(Am, tag, owner);
    const Bc = B.dtype === tag ? B : isJabrVector(B) ? copyAsDtypeVector(B, tag, owner) : copyAsDtypeMatrix(B, tag, owner);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`solve requires a square matrix, got ${A.rows}\xD7${A.cols}`);
    const assume = opts.assume_a ?? opts.assumeA ?? null;
    const check = boolOpt(opts.check, true, "solve: check");
    const lowerOpt = boolOpt(opts.lower, false, "solve: lower");
    const threads = opts.threads;
    const ws = opts.ws ?? opts.workspace;
    let F;
    if (assume === null || assume === void 0 || ["gen", "general", "lu"].includes(String(assume))) {
      F = owner.lu(A, { check, threads, ws });
    } else if (["pos", "spd", "positive", "positive definite", "cholesky"].includes(
      String(assume).toLowerCase()
    )) {
      const lower = lowerOpt !== flip;
      F = owner.cholesky(A, { uplo: lower ? "L" : "U", check, threads, ws });
    } else if (["sym", "symmetric", "her", "hermitian"].includes(String(assume).toLowerCase())) {
      const uplo = lowerOpt !== flip ? "L" : "U";
      const her = String(assume).toLowerCase().startsWith("her");
      const S = her ? A.hermitian(uplo) : A.symmetric(uplo);
      F = owner.ldlt(S, { uplo, check, threads, ws });
    } else {
      throw new InvalidArgument(
        `unsupported assume_a=${String(assume)}; use general, pos/spd, or sym/her`
      );
    }
    const sol = F.solve(Bc, { threads, ws });
    if (bIsVector) return sol;
    return rowMajorCopy(owner, sol);
  }
  inv(a, opts = {}) {
    checkOptions(opts, withWs("check", "dtype"), "inv");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`inv requires a square matrix, got ${A.rows}\xD7${A.cols}`);
    const tag = opts.dtype ?? A.dtype;
    const M = A.dtype === tag ? A : copyAsDtypeMatrix(A, tag, owner);
    const I = owner.eye(M.rows, { dtype: tag });
    const F = owner.lu(M, {
      check: boolOpt(opts.check, true, "inv: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    const sol = F.solve(I, { threads: opts.threads, ws: opts.ws ?? opts.workspace });
    return rowMajorCopy(owner, sol);
  }
  det(a, opts = {}) {
    checkOptions(opts, withWs("check"), "det");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`det requires a square matrix, got ${A.rows}\xD7${A.cols}`);
    return owner.lu(A, {
      check: boolOpt(opts.check, false, "det: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    }).det();
  }
  slogdet(a, opts = {}) {
    checkOptions(opts, withWs("check"), "slogdet");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`slogdet requires a square matrix, got ${A.rows}\xD7${A.cols}`);
    const F = owner.lu(A, {
      check: boolOpt(opts.check, false, "slogdet: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    const n = A.rows;
    const tag = A.dtype;
    let logabs = 0;
    let zero = false;
    let nan = false;
    let sign = isComplex(tag) ? { re: 1, im: 0 } : 1;
    for (let i = 0; i < n; i++) {
      const v = F.factors.get(i, i);
      const c = toComplex(v);
      if (Number.isNaN(c.re) || Number.isNaN(c.im)) nan = true;
      const aVal = absScalar(tag, v);
      if (aVal === 0) {
        zero = true;
      } else {
        logabs += Math.log(aVal);
        const z = toComplex(v);
        sign = mulScalar(tag, sign, unitComplex(z));
      }
    }
    const p = F.p;
    let parity = 0;
    for (let i = 0; i < p.length; i++) {
      for (let j = i + 1; j < p.length; j++) if (p[i] > p[j]) parity ^= 1;
    }
    if (parity) sign = negScalar(tag, sign);
    if (nan || Number.isNaN(logabs) || zero && logabs === Infinity)
      return [isComplex(tag) ? { re: NaN, im: NaN } : NaN, NaN];
    if (zero) return [isComplex(tag) ? { re: 0, im: 0 } : 0, -Infinity];
    return [isComplex(tag) ? sign : Number(sign.re ?? sign), logabs];
  }
  cholesky(a, opts = {}) {
    checkOptions(opts, withWs("upper", "lower", "uplo", "check"), "cholesky");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(
        `cholesky requires a square matrix, got ${A.rows}\xD7${A.cols}`
      );
    const upperOpt = boolOption(opts.upper, void 0, "cholesky: upper");
    const lowerOpt = boolOption(opts.lower, void 0, "cholesky: lower");
    if (upperOpt !== void 0 && lowerOpt !== void 0 && upperOpt === lowerOpt)
      throw new InvalidArgument(`cholesky: contradictory lower=${lowerOpt} and upper=${upperOpt}`);
    const lower = upperOpt !== void 0 ? !upperOpt : lowerOpt ?? true;
    const uplo = opts.uplo ?? "U";
    const F = owner.cholesky(A, {
      uplo,
      check: boolOpt(opts.check, true, "cholesky: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    const out = lower ? F.L.copy() : F.U.copy();
    return rowMajorCopy(owner, out);
  }
  qr(a, opts = {}) {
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
      let R2 = rowMajorCopy(owner, F.R);
      if (full && m > n) {
        const pad = allocateMatrix(0, m, n, A.dtype, owner);
        for (let i = 0; i < n; i++)
          for (let j = 0; j < n; j++) pad.set(i, j, R2.get(i, j));
        R2 = pad;
      }
      return pivot ? [R2, F.p] : R2;
    }
    const Q = rowMajorCopy(owner, F.Q);
    let R = rowMajorCopy(owner, F.R);
    if (full && m > n) {
      const pad = allocateMatrix(0, m, n, A.dtype, owner);
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) pad.set(i, j, R.get(i, j));
      R = pad;
    }
    return pivot ? [Q, R, F.p] : [Q, R];
  }
  lu(a, opts = {}) {
    checkOptions(opts, withWs("check"), "lu");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.lu(A, {
      check: boolOpt(opts.check, true, "lu: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    const m = A.rows;
    const n = A.cols;
    const P = allocateMatrix(0, m, m, A.dtype, owner);
    for (let j = 0; j < m; j++) P.set(F.p[j], j, isComplex(A.dtype) ? { re: 1, im: 0 } : 1);
    const L = rowMajorCopy(owner, F.L.copy());
    const U = rowMajorCopy(owner, F.U.copy());
    return [P, L, U];
  }
  lq(a, opts = {}) {
    checkOptions(opts, WS_KEYS, "lq");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.lq(A, { threads: opts.threads, ws: opts.ws ?? opts.workspace });
    return [rowMajorCopy(owner, F.L.copy()), rowMajorCopy(owner, F.Q.copy())];
  }
  ldlt(a, opts = {}) {
    checkOptions(opts, withWs("uplo", "lower", "pivot", "check"), "ldlt");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const lowerOpt = boolOpt(opts.lower, void 0, "ldlt: lower");
    if (opts.uplo !== void 0 && lowerOpt !== void 0) {
      const fromUplo = normalizeUplo(opts.uplo) === "L";
      if (fromUplo !== lowerOpt)
        throw new InvalidArgument(
          `ldlt: contradictory uplo=${String(opts.uplo)} and lower=${String(lowerOpt)}`
        );
    }
    const uplo = opts.uplo ?? (lowerOpt ? "L" : "U");
    const F = owner.ldlt(A, {
      uplo,
      pivot: opts.pivot ?? true,
      check: boolOpt(opts.check, true, "ldlt: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    const L = rowMajorCopy(owner, F.L.copy());
    const D = rowMajorCopy(owner, F.D.copy());
    return [L, D, F.p];
  }
  ldl(a, opts = {}) {
    return this.ldlt(a, opts);
  }
  solve_triangular(a, b, opts = {}) {
    checkOptions(
      opts,
      withWs("lower", "trans", "transa", "unit_diagonal", "unitDiagonal", "diag"),
      "solve_triangular"
    );
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(
        `solve_triangular requires a square matrix, got ${A.rows}\xD7${A.cols}`
      );
    const lowerOpt = boolOpt(opts.lower, void 0, "solve_triangular: lower");
    const lower = lowerOpt ?? false;
    const isTriView = A._kind() === "tri";
    const trans = triangularTrans(opts.trans ?? opts.transa ?? "N");
    const unitFlag = opts.unit_diagonal ?? opts.unitDiagonal;
    const unitOpt = boolOpt(unitFlag, void 0, "solve_triangular: unit_diagonal");
    const diagOpt = opts.diag === void 0 ? void 0 : normalizeDiag(opts.diag) === "U";
    if (unitOpt !== void 0 && diagOpt !== void 0 && unitOpt !== diagOpt)
      throw new InvalidArgument(
        `solve_triangular: contradictory unit_diagonal=${unitOpt} and diag=${String(opts.diag)}`
      );
    const unit = unitOpt ?? diagOpt ?? false;
    const bIsVector = isVectorLike(owner, b) || isJabrVector(b);
    let Bm;
    if (bIsVector) {
      const bv = owner._toVector(b, void 0);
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
      uplo: isTriView && lowerOpt === void 0 ? void 0 : lower ? "L" : "U",
      transa: trans,
      diag: isTriView && unitOpt === void 0 && diagOpt === void 0 ? void 0 : unit ? "U" : "N",
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    if (bIsVector) {
      const v = allocateVector(A.rows, tag, owner);
      for (let i = 0; i < v.length; i++) v.set(i, result.get(i, 0));
      return v;
    }
    return rowMajorCopy(owner, result);
  }
  lu_factor(a, opts = {}) {
    checkOptions(opts, withWs("check"), "lu_factor");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.lu(A, {
      check: boolOpt(opts.check, true, "lu_factor: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    return [rowMajorCopy(owner, F.factors.copy()), F.ipiv.slice()];
  }
  lu_solve(luAndPiv, b, opts = {}) {
    checkOptions(opts, withWs("trans", "transa"), "lu_solve");
    opts = opts ?? {};
    const owner = this.owner;
    const luArr = Array.isArray(luAndPiv) ? luAndPiv[0] : luAndPiv.lu ?? luAndPiv.factors;
    const piv = Array.isArray(luAndPiv) ? luAndPiv[1] : luAndPiv.piv ?? luAndPiv.ipiv;
    const LU = this._matrixOperand(luArr);
    if (LU.rows !== LU.cols)
      throw new DimensionMismatch("lu_solve requires a square compact LU matrix");
    const n = LU.rows;
    const k = Math.min(n, LU.cols);
    const bIsVector = isVectorLike(owner, b) || isJabrVector(b);
    const tag = LU.dtype;
    let X;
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
      opts.ws ?? opts.workspace
    );
    const threads = owner._resolveThreads(opts.threads);
    const xref = X._denseInfo ? X._denseInfo().ref : X._denseInfo().ref;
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
  cho_factor(a, opts = {}) {
    checkOptions(opts, withWs("lower", "check"), "cho_factor");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const lower = boolOpt(opts.lower, false, "cho_factor: lower");
    const uplo = lower ? "L" : "U";
    const F = owner.cholesky(A, {
      uplo,
      check: boolOpt(opts.check, true, "cho_factor: check"),
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    const c = lower ? F.L.copy() : F.U.copy();
    return [rowMajorCopy(owner, c), lower];
  }
  cho_solve(choAndLower, b, opts = {}) {
    checkOptions(opts, WS_KEYS, "cho_solve");
    opts = opts ?? {};
    const owner = this.owner;
    const cArr = Array.isArray(choAndLower) ? choAndLower[0] : choAndLower.c ?? choAndLower.factor;
    const lower = Array.isArray(choAndLower) ? Boolean(choAndLower[1]) : Boolean(choAndLower.lower);
    const C = this._matrixOperand(cArr);
    if (C.rows !== C.cols) throw new DimensionMismatch("cho_solve requires a square factor matrix");
    const tag = C.dtype;
    const n = C.rows;
    const bIsVector = isVectorLike(owner, b) || isJabrVector(b);
    let X;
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
  matrix_rank(a, opts = {}) {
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
  eig(a, opts = {}) {
    checkOptions(opts, WS_KEYS, "eig");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.eigen(A, {
      hermitian: false,
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    return [valuesVector(owner, F.values, F.vectors.dtype), rowMajorCopy(owner, F.vectors)];
  }
  /** General eigenvalues (complex), like `numpy.linalg.eigvals`. */
  eigvals(a, opts = {}) {
    checkOptions(opts, WS_KEYS, "eigvals");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const vals = owner.eigvals(A, {
      hermitian: false,
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    return valuesVector(owner, vals, complexOf(A.dtype));
  }
  /** Symmetric/Hermitian eigenpairs `[w, v]` from the `UPLO` triangle (default `"L"`). */
  eigh(a, opts = {}) {
    if (typeof opts === "string") opts = { UPLO: opts };
    checkOptions(opts, withWs("UPLO", "uplo"), "eigh");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.eigen(A, {
      hermitian: true,
      uplo: opts.UPLO ?? opts.uplo ?? "L",
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    return [valuesVector(owner, F.values, realDtype(A.dtype)), rowMajorCopy(owner, F.vectors)];
  }
  /** Real ascending eigenvalues of a symmetric/Hermitian matrix. */
  eigvalsh(a, opts = {}) {
    if (typeof opts === "string") opts = { UPLO: opts };
    checkOptions(opts, withWs("UPLO", "uplo"), "eigvalsh");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const vals = owner.eigvals(A, {
      hermitian: true,
      uplo: opts.UPLO ?? opts.uplo ?? "L",
      threads: opts.threads,
      ws: opts.ws ?? opts.workspace
    });
    return valuesVector(owner, vals, realDtype(A.dtype));
  }
  /**
   * Singular value decomposition like `numpy.linalg.svd`: `[U, S, Vh]`
   * (`full_matrices: false` for thin factors), or `S` with `compute_uv: false`.
   */
  svd(a, opts = {}) {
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
      rowMajorCopy(owner, F.Vt)
    ];
  }
  /** Singular values, descending. */
  svdvals(a, opts = {}) {
    checkOptions(opts, WS_KEYS, "svdvals");
    opts = opts ?? {};
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const s = owner.svdvals(A, { threads: opts.threads, ws: opts.ws ?? opts.workspace });
    return valuesVector(owner, s, realDtype(A.dtype));
  }
  /** Condition number: singular value ratio for `p` 2/-2 (default), else `norm(a) * norm(inv(a))`. */
  cond(a, p = null) {
    if (p !== null && typeof p === "object" && !Array.isArray(p)) {
      checkOptions(p, ["p"], "cond");
      p = p.p ?? null;
    }
    const owner = this.owner;
    const A = this._matrixOperand(a);
    if (A.rows === 0 || A.cols === 0) throw new InvalidArgument("cond of an empty matrix");
    if (p === null || p === void 0 || p === 2 || p === -2) {
      const s = owner.svdvals(A);
      if (s.length === 0) throw new InvalidArgument("cond of an empty matrix");
      const r = p === -2 ? s[s.length - 1] / s[0] : s[0] / s[s.length - 1];
      return Number.isNaN(r) && !s.some(Number.isNaN) ? Infinity : r;
    }
    let inv;
    try {
      inv = this.inv(A);
    } catch (err) {
      if (err instanceof SingularError) return Infinity;
      throw err;
    }
    return Number(owner.norm(A, p)) * Number(owner.norm(inv, p));
  }
  /** Moore-Penrose pseudo-inverse from Jabr's SVD (NumPy's default `rcond` = 1e-15). */
  pinv(a, opts = {}) {
    opts = numberOrOptions(opts, "rcond", "pinv");
    checkOptions(opts, withWs("rcond"), "pinv");
    if (Number.isNaN(opts.rcond)) throw new InvalidArgument("pinv: rcond is NaN");
    const owner = this.owner;
    const A = this._matrixOperand(a);
    const F = owner.svd(A, { full: false, threads: opts.threads, ws: opts.ws ?? opts.workspace });
    const s = F.S;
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
  _matrixOperand(x) {
    const owner = this.owner;
    if (isJabrVector(x)) throw new InvalidArgument("expected a 2-D matrix, got a vector");
    if (isMatrixLike(x)) return x;
    if (isVectorLike(owner, x) || isScalar(x)) throw new InvalidArgument("expected a 2-D matrix");
    return owner._toMatrix(x, void 0);
  }
};
var NumpyAPI = class _NumpyAPI {
  linalg;
  owner;
  constructor(owner) {
    this.owner = owner;
    this.linalg = new NumpyLinalgAPI(owner);
    bindAll(this, _NumpyAPI);
    bindAll(this.linalg, NumpyLinalgAPI);
  }
  // Array creation ---------------------------------------------------------
  array(obj, opts = {}) {
    return this._makeArray(obj, arrayOptions(opts, ARRAY_KEYS, "array"), true);
  }
  asarray(obj, opts = {}) {
    return this._makeArray(obj, arrayOptions(opts, ARRAY_KEYS, "asarray"), false);
  }
  zeros(shape, optionsOrCols, maybeOptions) {
    const { shape: dims, opts } = parseShapeAndOptions(shape, optionsOrCols, maybeOptions, "zeros");
    return this._allocShape(dims, opts.dtype ?? "f64", opts.order ?? opts.layout, 0);
  }
  ones(shape, optionsOrCols, maybeOptions) {
    const { shape: dims, opts } = parseShapeAndOptions(shape, optionsOrCols, maybeOptions, "ones");
    return this._allocShape(dims, opts.dtype ?? "f64", opts.order ?? opts.layout, 1);
  }
  empty(shape, optionsOrCols, maybeOptions) {
    const { shape: dims, opts } = parseShapeAndOptions(shape, optionsOrCols, maybeOptions, "empty");
    return this._allocShape(dims, opts.dtype ?? "f64", opts.order ?? opts.layout, 0);
  }
  full(shape, fillValue, opts = {}) {
    opts = arrayOptions(opts, SHAPE_KEYS, "full");
    const dims = normalizeShapeArg(shape);
    return this._allocShape(
      dims,
      opts.dtype ?? inferScalarDtype(fillValue) ?? "f64",
      opts.order ?? opts.layout,
      fillValue
    );
  }
  zeros_like(a, opts = {}) {
    opts = arrayOptions(opts, LIKE_KEYS, "zeros_like");
    const shape = this._shapeOf(a);
    return this.zeros(shape, { dtype: opts.dtype ?? this._dtypeOf(a), order: opts.order });
  }
  ones_like(a, opts = {}) {
    opts = arrayOptions(opts, LIKE_KEYS, "ones_like");
    const shape = this._shapeOf(a);
    return this.ones(shape, { dtype: opts.dtype ?? this._dtypeOf(a), order: opts.order });
  }
  empty_like(a, opts = {}) {
    opts = arrayOptions(opts, LIKE_KEYS, "empty_like");
    const shape = this._shapeOf(a);
    return this.empty(shape, { dtype: opts.dtype ?? this._dtypeOf(a), order: opts.order });
  }
  full_like(a, fillValue, opts = {}) {
    opts = arrayOptions(opts, LIKE_KEYS, "full_like");
    const shape = this._shapeOf(a);
    return this.full(shape, fillValue, {
      dtype: opts.dtype ?? this._dtypeOf(a),
      order: opts.order
    });
  }
  eye(n, mOrOpts, kOrOpts, maybeOpts) {
    let m = n;
    let k = 0;
    let opts = {};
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
    } else if (mOrOpts !== void 0 && mOrOpts !== null) {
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
  identity(n, opts = {}) {
    return this.eye(n, opts);
  }
  arange(start, stopOrOpts, stepOrOpts = 1, maybeOpts) {
    let stop;
    let step;
    let opts = {};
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
    const values = [];
    if (step > 0) for (let x = start; x < stop; x += step) values.push(x);
    else for (let x = start; x > stop; x += step) values.push(x);
    return this.owner.vector(values, { dtype: opts.dtype ?? "f64" });
  }
  linspace(start, stop, num = 50, opts = {}) {
    if (!Number.isInteger(num) || num < 0)
      throw new InvalidArgument("linspace num must be a non-negative integer");
    checkOptions(opts, ["dtype"], "linspace");
    const values = [];
    if (num === 1) values.push(start);
    else if (num > 1) {
      const step = (stop - start) / (num - 1);
      for (let i = 0; i < num; i++) values.push(start + i * step);
    }
    return this.owner.vector(values, { dtype: opts.dtype ?? "f64" });
  }
  // Linear algebra / array operations --------------------------------------
  matmul(a, b, outOrOpts) {
    const owner = this.owner;
    let out = void 0;
    let opts = {};
    if (isJabrVector(outOrOpts) || isMatrixLike(outOrOpts)) {
      out = outOrOpts;
    } else if (outOrOpts && typeof outOrOpts === "object") {
      checkOptions(outOrOpts, withWs("out", "alpha", "beta"), "matmul");
      opts = outOrOpts;
      out = opts.out;
    } else if (outOrOpts !== void 0 && outOrOpts !== null) {
      throw new InvalidArgument(
        `matmul: expected an out array or options, got ${String(outOrOpts)}`
      );
    }
    const alphaIn = opts.alpha ?? 1;
    const betaIn = opts.beta ?? 0;
    const aVec = isVectorLike(owner, a);
    const bVec = isVectorLike(owner, b);
    const aa = aVec ? owner._toVector(a, void 0) : this._asMatrix(a);
    const bb = bVec ? owner._toVector(b, void 0) : this._asMatrix(b);
    let tag = promoteDtype(aa.dtype, bb.dtype);
    if ((dtypeOfScalar(alphaIn) === "c64" || dtypeOfScalar(betaIn) === "c64") && !isComplex(tag)) {
      tag = tag === "f32" ? "c32" : "c64";
    }
    const alpha = convertScalar(tag, alphaIn);
    const beta = convertScalar(tag, betaIn);
    const A = aa.dtype === tag ? aa : isJabrVector(aa) ? copyAsDtypeVector(aa, tag, owner) : copyAsDtypeMatrix(aa, tag, owner);
    const B = bb.dtype === tag ? bb : isJabrVector(bb) ? copyAsDtypeVector(bb, tag, owner) : copyAsDtypeMatrix(bb, tag, owner);
    const threads = opts.threads;
    const ws = opts.ws ?? opts.workspace;
    let result;
    if (isJabrVector(A) && isJabrVector(B)) {
      if (A.length !== B.length) {
        throw new DimensionMismatch(`matmul dimension mismatch: (${A.length},) @ (${B.length},)`);
      }
      let value = owner.BLAS.dotu(A, B);
      value = mulScalar(tag, value, alpha);
      if (out !== void 0) {
        if (out && typeof out === "object" && "value" in out) {
          out.value = value;
          return out;
        }
        throw new InvalidArgument(
          "matmul of two 1-D arrays returns a scalar; scalar out is not supported"
        );
      }
      return value;
    }
    if (isJabrVector(A) && isMatrixLike(B)) {
      if (A.length !== B.rows) {
        throw new DimensionMismatch(
          `matmul dimension mismatch: (${A.length},) @ (${B.rows},${B.cols})`
        );
      }
      if (out !== void 0)
        return owner.BLAS.gemv("T", alpha, B, A, beta, this._vecOut(out, tag, B.cols));
      return owner.BLAS.gemv("T", alpha, B, A);
    }
    if (isMatrixLike(A) && isJabrVector(B)) {
      if (A.cols !== B.length) {
        throw new DimensionMismatch(
          `matmul dimension mismatch: (${A.rows},${A.cols}) @ (${B.length},)`
        );
      }
      if (out !== void 0)
        return owner.BLAS.gemv("N", alpha, A, B, beta, this._vecOut(out, tag, A.rows));
      return owner.BLAS.gemv("N", alpha, A, B);
    }
    if (isMatrixLike(A) && isMatrixLike(B)) {
      if (A.cols !== B.rows) {
        throw new DimensionMismatch(
          `matmul dimension mismatch: (${A.rows},${A.cols}) @ (${B.rows},${B.cols})`
        );
      }
      if (out !== void 0) {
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
  dot(a, b, out) {
    const owner = this.owner;
    const av = isVectorLike(owner, a);
    const bv = isVectorLike(owner, b);
    if (av && bv) {
      const A = owner._toVector(a, void 0);
      const B = owner._toVector(b, void 0);
      const tag = promoteDtype(A.dtype, B.dtype);
      const Ax = A.dtype === tag ? A : copyAsDtypeVector(A, tag, owner);
      const Bx = B.dtype === tag ? B : copyAsDtypeVector(B, tag, owner);
      if (Ax.length !== Bx.length)
        throw new DimensionMismatch(`dot dimension mismatch: ${Ax.length} vs ${Bx.length}`);
      const value = owner.BLAS.dotu(Ax, Bx);
      if (out !== void 0)
        throw new InvalidArgument(
          "dot of two vectors returns a scalar; scalar out is not supported"
        );
      return value;
    }
    return this.matmul(a, b, out);
  }
  vdot(a, b, out) {
    const owner = this.owner;
    const A = this._flattenVector(a);
    const B = this._flattenVector(b);
    if (A.length !== B.length)
      throw new DimensionMismatch(`vdot dimension mismatch: ${A.length} vs ${B.length}`);
    const tag = promoteDtype(A.dtype, B.dtype);
    const Ax = A.dtype === tag ? A : copyAsDtypeVector(A, tag, owner);
    const Bx = B.dtype === tag ? B : copyAsDtypeVector(B, tag, owner);
    const value = owner.BLAS.dotc(Ax, Bx);
    if (out !== void 0)
      throw new InvalidArgument("vdot returns a scalar; scalar out is not supported");
    return value;
  }
  inner(a, b) {
    const owner = this.owner;
    const av = isVectorLike(owner, a);
    const bv = isVectorLike(owner, b);
    if (av && bv) return this.dot(a, b);
    if (av) {
      const B2 = this._asMatrix(b);
      const v = owner._toVector(a, void 0);
      if (v.length !== B2.cols)
        throw new DimensionMismatch(`inner dimension mismatch: ${v.length} vs ${B2.cols}`);
      return this.matmul(B2, v);
    }
    const A = this._asMatrix(a);
    if (bv) {
      const v = owner._toVector(b, void 0);
      if (A.cols !== v.length)
        throw new DimensionMismatch(`inner dimension mismatch: ${A.cols} vs ${v.length}`);
      return this.matmul(A, v);
    }
    const B = this._asMatrix(b);
    if (A.cols !== B.cols)
      throw new DimensionMismatch(`inner dimension mismatch: ${A.cols} vs ${B.cols}`);
    return this.matmul(A, B.transpose());
  }
  outer(a, b, out) {
    const owner = this.owner;
    const A = this._flattenVector(a);
    const B = this._flattenVector(b);
    const tag = promoteDtype(A.dtype, B.dtype);
    const Ax = A.dtype === tag ? A : copyAsDtypeVector(A, tag, owner);
    const Bx = B.dtype === tag ? B : copyAsDtypeVector(B, tag, owner);
    const C = allocateMatrix(0, Ax.length, Bx.length, tag, owner);
    owner.BLAS.ger(1, Ax, Bx, C);
    if (out !== void 0) return this._writeOut(out, C);
    return rowMajorCopy(owner, C);
  }
  norm(x, ord = null, axis = null, keepdims = false) {
    if (ord && typeof ord === "object" && !Array.isArray(ord)) {
      const o = ord;
      checkOptions(o, ["ord", "axis", "keepdims"], "norm");
      const kd = boolOpt(o.keepdims, false, "norm: keepdims");
      return computeNorm(this.owner, x, o.ord ?? null, o.axis ?? null, kd);
    }
    return computeNorm(this.owner, x, ord, axis, boolOpt(keepdims, false, "norm: keepdims"));
  }
  trace(a, offset = 0) {
    return this.owner.tr(a, offset);
  }
  diag(a, k = 0) {
    return this.owner.diag(a, k);
  }
  triu(a, k = 0) {
    return rowMajorCopy(this.owner, this.owner.triu(a, k));
  }
  tril(a, k = 0) {
    return rowMajorCopy(this.owner, this.owner.tril(a, k));
  }
  transpose(a, axes) {
    const owner = this.owner;
    if (isJabrVector(a)) return a;
    if (isVectorLike(owner, a)) return owner._toVector(a, void 0);
    const M = this._asMatrix(a);
    const doTranspose = () => {
      if (M instanceof JabrMatrix) {
        return matrixFromRef(
          owner,
          {
            data: M.data,
            offset: M.offset,
            rows: M.cols,
            cols: M.rows,
            ld: M.ld,
            layout: M.layout === 0 ? 1 : 0
          },
          M.dtype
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
  conj(a) {
    const owner = this.owner;
    if (isScalar(a)) {
      if (a && typeof a === "object" && "re" in a && "im" in a)
        return { re: Number(a.re), im: -Number(a.im) };
      return a;
    }
    if (isJabrVector(a)) return a.conj();
    if (isMatrixLike(a)) {
      const out = materializeMatrixLike(a.conj());
      out._jabr = owner;
      return out;
    }
    if (isVectorLike(owner, a)) return owner._toVector(a, void 0).conj();
    return this._asMatrix(a).conj().copy();
  }
  conjugate(a) {
    return this.conj(a);
  }
  reshape(a, ...shapeArgs) {
    let dims;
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
        `cannot reshape array of size ${total} into shape (${dims.join(",")})`
      );
    }
    const out = allocateMatrix(0, rows, cols, flat.dtype, this.owner);
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) out.set(i, j, flat.get(i * cols + j));
    return out;
  }
  ravel(a) {
    return this._flattenVector(a, true);
  }
  flatten(a) {
    return this._flattenVector(a, true);
  }
  astype(a, dtype) {
    if (isJabrVector(a)) return copyAsDtypeVector(a, dtype, this.owner);
    if (isMatrixLike(a)) {
      if (a.dtype === dtype) return a.copy();
      return copyAsDtypeMatrix(a, dtype, this.owner);
    }
    const arr = this.asarray(a);
    return isJabrVector(arr) ? copyAsDtypeVector(arr, dtype, this.owner) : copyAsDtypeMatrix(arr, dtype, this.owner);
  }
  // Helpers ----------------------------------------------------------------
  _makeArray(obj, opts, defaultCopy) {
    const owner = this.owner;
    if (obj === null || obj === void 0)
      throw new InvalidArgument("cannot convert null/undefined to a Jabr array");
    if (isScalar(obj))
      throw new InvalidArgument(
        "Jabr TS arrays are 1-D or 2-D; 0-D scalar arrays are not supported"
      );
    const wantCopy = opts.copy ?? defaultCopy;
    const forceNoCopy = opts.copy === false;
    if (isJabrVector(obj)) {
      let out = obj;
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
      let out = obj;
      if (opts.dtype && opts.dtype !== obj.dtype) {
        if (forceNoCopy)
          throw new InvalidArgument("asarray(copy=false): dtype conversion requires a copy");
        out = copyAsDtypeMatrix(obj, opts.dtype, owner);
      } else if (wantCopy) {
        out = obj.copy();
      }
      if (!(out instanceof JabrMatrix)) {
        if (out._kind() !== "dense" || out._conj || out._transpose) {
          if (forceNoCopy)
            throw new InvalidArgument(
              "asarray(copy=false): a copy is required to materialize a view or structured matrix"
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
      let v;
      if (opts.dtype) v = owner._toVector(obj, opts.dtype);
      else v = owner._toVector(obj, void 0);
      const converted = ArrayBuffer.isView(obj) && v.data !== obj;
      if (converted && forceNoCopy)
        throw new InvalidArgument("asarray(copy=false): dtype conversion requires a copy");
      if (wantCopy && !Array.isArray(obj) && !converted) v = v.copy();
      else if (wantCopy && Array.isArray(obj)) {
      }
      v._jabr = owner;
      return v;
    }
    const layout = isColOrder(opts.order ?? opts.layout) ? 1 : 0;
    let m;
    if (layout === 1) m = owner.colMajor(obj, { dtype: opts.dtype });
    else m = owner.rowMajor(obj, { dtype: opts.dtype });
    m._jabr = owner;
    return m;
  }
  _allocShape(dims, dtype, order, fill) {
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
  _asMatrix(a) {
    const owner = this.owner;
    if (isMatrixLike(a)) return a;
    if (isJabrVector(a) || isVectorLike(owner, a) || isScalar(a)) {
      throw new InvalidArgument("expected a 2-D matrix");
    }
    return owner._toMatrix(a, void 0);
  }
  _flattenVector(a, copy = false) {
    const owner = this.owner;
    if (isJabrVector(a)) return copy ? a.copy() : a;
    if (isMatrixLike(a)) return a.ravel();
    if (isVectorLike(owner, a)) {
      const v = owner._toVector(a, void 0);
      return copy ? v.copy() : v;
    }
    const m = this._asMatrix(a);
    return m.ravel();
  }
  _shapeOf(a) {
    const owner = this.owner;
    if (isJabrVector(a)) return [a.length];
    if (isMatrixLike(a)) return [a.rows, a.cols];
    if (isVectorLike(owner, a)) return [owner._toVector(a, void 0).length];
    if (isMatrixLikeInput(a)) {
      const m = owner._toMatrix(a, void 0);
      return [m.rows, m.cols];
    }
    throw new InvalidArgument("expected an array");
  }
  _dtypeOf(a) {
    const owner = this.owner;
    if (isJabrVector(a) || isMatrixLike(a)) return a.dtype;
    if (isVectorLike(owner, a)) return owner._toVector(a, void 0).dtype;
    return owner._toMatrix(a, void 0).dtype;
  }
  // A vector out= written directly by GEMV: a JabrVector (or a Float64Array /
  // Float32Array wrapped without copying) of exactly the result dtype.
  _vecOut(out, tag, length) {
    let v = out;
    if (out instanceof Float64Array || out instanceof Float32Array) {
      requireOutDtype(out instanceof Float64Array ? "f64" : "f32", tag);
      v = this.owner._toVector(out, void 0);
    }
    if (!isJabrVector(v)) throw new InvalidArgument(`out must be a vector of shape (${length},)`);
    requireOutDtype(v.dtype, tag);
    if (v.length !== length) throw new DimensionMismatch(`out must have shape (${length},)`);
    return v;
  }
  _writeOut(out, result, beta = 0, tag = result.dtype) {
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
        let val = convertValue(result.get(i, j), tag, outTag);
        if (!isZeroScalarSafe(beta)) {
          const old = convertValue(out.get(i, j), outTag, tag);
          const combined = addScalar(
            tag,
            convertValue(val, outTag, tag),
            mulScalar(tag, beta, old)
          );
          val = convertValue(combined, tag, outTag);
        }
        out.set(i, j, val);
      }
    }
    return out;
  }
};
function requireOutDtype(have, want) {
  if (have !== want)
    throw new InvalidArgument(
      `out has dtype ${have} but the result has dtype ${want}; Jabr never casts results. Pass an out of dtype ${want} and convert explicitly afterwards if needed`
    );
}
function isZeroScalarSafe(v) {
  if (typeof v === "number") return v === 0;
  if (!v || typeof v !== "object") return false;
  return Number(v.re ?? 0) === 0 && Number(v.im ?? 0) === 0;
}
function inferScalarDtype(value) {
  if (value && typeof value === "object" && ("re" in value || Array.isArray(value))) return "c64";
  return null;
}
function isColOrder(order) {
  if (order === void 0 || order === null) return false;
  const v = String(order).toLowerCase();
  return v === "f" || v === "col" || v === "column" || v === "1" || v === "fortran";
}
function isRowOrder(order) {
  if (order === void 0 || order === null) return false;
  const v = String(order).toLowerCase();
  return v === "c" || v === "row" || v === "0" || v === "contiguous";
}
function copyMatrixLayout(owner, m, layout) {
  const out = allocateMatrix(layout, m.rows, m.cols, m.dtype, owner);
  for (let i = 0; i < m.rows; i++) for (let j = 0; j < m.cols; j++) out.set(i, j, m.get(i, j));
  return out;
}
function normalizeShapeArg(shape) {
  if (typeof shape === "number") return [shape];
  if (Array.isArray(shape) || isTyped(shape))
    return Array.from(shape, (x) => Number(x));
  if (shape && typeof shape === "object" && "length" in shape)
    return Array.from(shape, (x) => Number(x));
  throw new InvalidArgument(`invalid shape ${String(shape)}`);
}
function parseShapeAndOptions(shape, optionsOrCols, maybeOptions, what) {
  if (typeof optionsOrCols === "number") {
    return {
      shape: [Number(shape), optionsOrCols],
      opts: arrayOptions(maybeOptions, SHAPE_KEYS, what)
    };
  }
  if (maybeOptions !== void 0)
    throw new InvalidArgument(`${what}: unexpected third argument ${String(maybeOptions)}`);
  return { shape: normalizeShapeArg(shape), opts: arrayOptions(optionsOrCols, SHAPE_KEYS, what) };
}
var ARRAY_KEYS = ["dtype", "order", "layout", "copy"];
var SHAPE_KEYS = ["dtype", "order", "layout"];
var LIKE_KEYS = ["dtype", "order"];
function arrayOptions(opts, allowed, what) {
  checkOptions(opts, allowed, what);
  const o = opts ?? {};
  boolOpt(o.copy, void 0, `${what}: copy`);
  for (const key of ["order", "layout"]) {
    const v = o[key];
    if (v === void 0 || v === null) continue;
    const lv = String(v).toLowerCase();
    if (!isColOrder(v) && !isRowOrder(v) && lv !== "k" && lv !== "a")
      throw new InvalidArgument(
        `${what}: ${key} must be "C"/"row", "F"/"col", "A" or "K", got ${String(v)}`
      );
  }
  const explicit = (v) => isColOrder(v) || isRowOrder(v);
  if (explicit(o.order) && explicit(o.layout) && isColOrder(o.order) !== isColOrder(o.layout))
    throw new InvalidArgument(
      `${what}: contradictory order=${String(o.order)} and layout=${String(o.layout)}`
    );
  return o;
}
function bindAll(target, cls) {
  for (const key of Object.getOwnPropertyNames(cls.prototype)) {
    if (key === "constructor") continue;
    const desc = Object.getOwnPropertyDescriptor(cls.prototype, key);
    if (desc && typeof desc.value === "function") target[key] = desc.value.bind(target);
  }
}
function computeNorm(owner, x, ord = null, axis = null, keepdims = false) {
  const isVec = isVectorLike(owner, x);
  const isMat = isMatrixLike(x) || isMatrixLikeInput(x);
  if (isScalar(x)) return absScalar(isComplexValue(x) ? "c64" : "f64", scalarValue(x));
  if (isVec) {
    const v = owner._toVector(x, void 0);
    if (axis !== null && axis !== void 0 && axis !== 0 && axis !== -1) {
      throw new InvalidArgument("axis is out of bounds for a 1-D array");
    }
    if (keepdims) {
      const out = allocateVector(1, realDtype(v.dtype), owner);
      out.set(0, vectorNorm(owner, v, ord));
      return out;
    }
    return vectorNorm(owner, v, ord);
  }
  if (!isMat) throw new InvalidArgument("norm expects a vector or 2-D matrix");
  const m = isMatrixLike(x) ? x : owner._toMatrix(x, void 0);
  if (axis !== null && axis !== void 0) {
    if (axis !== 0 && axis !== 1 && axis !== -1 && axis !== -2)
      throw new InvalidArgument("axis must be 0, 1, -1 or -2 for a 2-D array");
    if (axis < 0) axis += 2;
    const len = axis === 0 ? m.cols : m.rows;
    if (len === 0 && (axis === 0 ? m.rows : m.cols) === 0)
      vectorNorm(owner, allocateVector(0, m.dtype, owner), ord);
    const vals = new Array(len);
    if (axis === 0) {
      for (let j = 0; j < m.cols; j++) {
        let acc = 0;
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
        owner
      );
      for (let k = 0; k < vals.length; k++) {
        if (axis === 0) out.set(0, k, vals[k]);
        else out.set(k, 0, vals[k]);
      }
      return out;
    }
    const v = allocateVector(vals.length, outDtype, owner);
    for (let k = 0; k < vals.length; k++) v.set(k, vals[k]);
    return v;
  }
  if (keepdims) {
    const out = allocateMatrix(0, 1, 1, realDtype(m.dtype), owner);
    out.set(0, 0, computeNorm(owner, m, ord, null, false));
    return out;
  }
  const order = typeof ord === "string" ? ord.toLowerCase() : ord;
  if (order === null || order === void 0 || order === "fro" || order === "f") {
    return frobeniusNorm(owner, m);
  }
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
      if (order === -2)
        throw new InvalidArgument("norm ord -2 of an empty matrix (no singular values)");
      return 0;
    }
    const s = owner.svdvals(m);
    if (order === 2) return s[0];
    if (order === -2) return s[s.length - 1];
    return s.reduce((acc, x2) => acc + x2, 0);
  }
  throw new InvalidArgument(`invalid matrix norm order ${String(ord)}`);
}
function factorTrsm(owner, tag, ws, F, upper, op, unit, xref, threads) {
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
    threads
  );
}
function solveTrans(trans) {
  const t = typeof trans === "string" ? trans.toUpperCase() : trans;
  if (t === "N" || t === 0) return "N";
  if (t === "T" || t === 1) return "T";
  if (t === "C" || t === "H" || t === 2) return "C";
  if (t === "J") return "J";
  throw new InvalidArgument(`solve: trans must be "N", "T", "C" or "J", got ${String(trans)}`);
}
function triangularTrans(trans) {
  if (trans === 0) return "N";
  if (trans === 1) return "T";
  if (trans === 2) return "C";
  const t = typeof trans === "string" ? trans.trim().toUpperCase() : trans;
  if (t === "N" || t === "T" || t === "C") return t;
  if (t === "H") return "C";
  throw new InvalidArgument(
    `solve_triangular: trans must be "N", "T" or "C" (or 0, 1, 2), got ${String(trans)}`
  );
}
function luSolveTrans(trans) {
  if (trans === 0 || trans === "N" || trans === "n") return 0;
  if (trans === 1 || trans === "T" || trans === "t") return 1;
  if (trans === 2 || trans === "C" || trans === "c" || trans === "H" || trans === "h") return 3;
  throw new InvalidArgument(
    `lu_solve: trans must be "N", "T" or "C" (or 0, 1, 2), got ${String(trans)}`
  );
}
function luSolvePivots(piv, k, n) {
  if (piv === null || piv === void 0 || typeof piv.length !== "number" || typeof piv === "string")
    throw new InvalidArgument("lu_solve: piv must be a 1-D array of pivot indices");
  if (piv.length !== k)
    throw new DimensionMismatch(`lu_solve: piv has ${piv.length} entries, need ${k}`);
  const out = new Array(k);
  for (let i = 0; i < k; i++) {
    const raw = piv[i];
    const p = typeof raw === "bigint" ? Number(raw) : raw;
    if (typeof p !== "number" || !Number.isInteger(p) || p < i || p >= n)
      throw new InvalidArgument(
        `lu_solve: piv[${i}] = ${String(raw)} is not a valid pivot (need an integer in [${i}, ${n}))`
      );
    out[i] = p;
  }
  return out;
}
function boolOption(value, fallback, what) {
  if (value === void 0) return fallback;
  if (typeof value !== "boolean")
    throw new InvalidArgument(`${what} must be true or false, got ${String(value)}`);
  return value;
}
function complexOf(tag) {
  return tag === "f32" ? "c32" : tag === "f64" ? "c64" : tag;
}
function numberOrOptions(opts, key, fn) {
  if (typeof opts === "number") return { [key]: opts };
  if (opts === null || opts === void 0) return {};
  if (typeof opts !== "object")
    throw new InvalidArgument(`${fn}: expected a number or an options object, got ${typeof opts}`);
  return opts;
}
function epsOf(tag) {
  return tag === "f32" || tag === "c32" ? 2 ** -23 : Number.EPSILON;
}
function valuesVector(owner, values, dtype) {
  const v = allocateVector(values.length, dtype, owner);
  for (let i = 0; i < values.length; i++) v.set(i, values[i]);
  return v;
}
function frobeniusNorm(owner, m) {
  const v = m.ravel();
  if (v.length === 0) return 0;
  return owner.BLAS.nrm2(v);
}
function emptyReduction(op) {
  return new InvalidArgument(
    `norm: zero-size array to reduction operation ${op} which has no identity`
  );
}
function vectorNorm(owner, v, ord) {
  const n = v.length;
  const order = typeof ord === "string" ? ord.toLowerCase() : ord;
  if (order === null || order === void 0 || order === 2 || order === "2") {
    if (n === 0) return 0;
    return owner.BLAS.nrm2(v);
  }
  if (order === 1 || order === "1") {
    let s = 0;
    for (let i = 0; i < n; i++) s += absScalar(v.dtype, v.get(i));
    return s;
  }
  if (order === Infinity || order === "inf") {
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
    let s = 0;
    for (let i = 0; i < n; i++) s += Math.pow(absScalar(v.dtype, v.get(i)), order);
    return Math.pow(s, 1 / order);
  }
  throw new InvalidArgument(`unsupported vector norm order ${String(ord)}`);
}
function createNumpy(owner) {
  return new NumpyAPI(owner);
}

// typescript/src/sparse.ts
init_types();
init_errors();
function checkDtype2(dtype) {
  if (dtype !== "f32" && dtype !== "f64" && dtype !== "c32" && dtype !== "c64") {
    throw new InvalidArgument(
      `unsupported sparse dtype ${String(dtype)} (supported: f32, f64, c32, c64)`
    );
  }
}
function inferSparseDtype(values) {
  if (values instanceof Float32Array) return "f32";
  if (values instanceof Float64Array) return "f64";
  if (Array.isArray(values) && values.some((v) => isComplexValue(v))) return "c64";
  return "f64";
}
function zeroScalarOf(dtype) {
  return isComplex(dtype) ? { re: 0, im: 0 } : 0;
}
function isCscObject(value) {
  return value !== null && typeof value === "object" && "colptr" in value && "rowval" in value && "rows" in value && "cols" in value;
}
var SPARSE_MATRIX_KEYS = ["dtype", "oneBased", "indexBase"];
var CSC_DESCRIPTOR_KEYS = [
  "rows",
  "cols",
  "colptr",
  "rowval",
  "values",
  "data",
  "nzval",
  ...SPARSE_MATRIX_KEYS
];
function indexBaseOf(options, what) {
  if (options.indexBase !== void 0) {
    if (options.indexBase !== 0 && options.indexBase !== 1) {
      throw new InvalidArgument(`${what}: invalid indexBase ${String(options.indexBase)}`);
    }
    if (options.oneBased !== void 0 && options.oneBased !== (options.indexBase === 1))
      throw new InvalidArgument(
        `${what}: contradictory indexBase=${options.indexBase} and oneBased=${String(options.oneBased)}`
      );
    return options.indexBase;
  }
  if (options.oneBased !== void 0) {
    if (typeof options.oneBased !== "boolean") {
      throw new InvalidArgument(`${what}: oneBased must be true or false`);
    }
    return options.oneBased ? 1 : 0;
  }
  return 0;
}
var SparseMatrixCSC = class _SparseMatrixCSC {
  rows;
  cols;
  dtype;
  colptr;
  rowval;
  values;
  data;
  nnz;
  _jabr;
  constructor(...args) {
    let rows;
    let cols;
    let colptr;
    let rowval;
    let values;
    let options = {};
    let descriptor = null;
    if (args.length === 1 && isCscObject(args[0])) {
      const o = args[0];
      rows = o.rows;
      cols = o.cols;
      colptr = o.colptr;
      rowval = o.rowval;
      values = o.values ?? o.data ?? o.nzval;
      options = o;
      descriptor = o;
    } else if (typeof args[0] === "number") {
      rows = args[0];
      cols = args[1];
      colptr = args[2];
      rowval = args[3];
      values = args[4];
      options = args[5] ?? {};
    } else if (args[0] !== null && typeof args[0] === "object" && typeof args[3] === "number" && typeof args[4] === "number") {
      colptr = args[0];
      rowval = args[1];
      values = args[2];
      rows = args[3];
      cols = args[4];
      options = args[5] ?? {};
    } else if (isCscObject(args[0])) {
      const o = args[0];
      rows = o.rows;
      cols = o.cols;
      colptr = o.colptr;
      rowval = o.rowval;
      values = o.values ?? o.data ?? o.nzval;
      options = args[1] ?? o;
      descriptor = o;
    } else {
      throw new InvalidArgument("unsupported SparseMatrixCSC constructor arguments");
    }
    if (!options || typeof options !== "object") {
      throw new InvalidArgument("SparseMatrixCSC options must be an object");
    }
    if (descriptor !== null) {
      checkOptions(descriptor, CSC_DESCRIPTOR_KEYS, "SparseMatrixCSC");
      const given = ["values", "data", "nzval"].filter((k) => descriptor[k] !== void 0);
      if (given.length > 1)
        throw new InvalidArgument(
          `SparseMatrixCSC: give the nonzeros once, not as ${given.join(" and ")}`
        );
    }
    if (options !== descriptor) checkOptions(options, SPARSE_MATRIX_KEYS, "SparseMatrixCSC");
    if (!Number.isInteger(rows) || rows < 0 || !Number.isInteger(cols) || cols < 0) {
      throw new InvalidArgument("SparseMatrixCSC: rows and cols must be non-negative integers");
    }
    if (rows > 4294967295 || cols > 4294967295) {
      throw new InvalidArgument("SparseMatrixCSC: dimensions exceed 32-bit index range");
    }
    const base = indexBaseOf(options, "SparseMatrixCSC");
    if (colptr === null || colptr === void 0 || typeof colptr.length !== "number") {
      throw new InvalidArgument("SparseMatrixCSC: colptr must be an array-like of indices");
    }
    if (rowval === null || rowval === void 0 || typeof rowval.length !== "number") {
      throw new InvalidArgument("SparseMatrixCSC: rowval must be an array-like of indices");
    }
    if (colptr.length !== cols + 1) {
      throw new DimensionMismatch(
        `SparseMatrixCSC: colptr length ${colptr.length} != cols + 1 (${cols + 1})`
      );
    }
    if (values === null || values === void 0) {
      throw new InvalidArgument("SparseMatrixCSC: values are required");
    }
    const nnz = rowval.length;
    if (!Number.isInteger(nnz) || nnz < 0 || nnz > 4294967295) {
      throw new InvalidArgument("SparseMatrixCSC: invalid rowval length");
    }
    const dtype = options.dtype ?? inferSparseDtype(values);
    checkDtype2(dtype);
    const comps = components(dtype);
    const typedValues = values instanceof Float32Array || values instanceof Float64Array;
    let sourceValueAt;
    if (typedValues) {
      if (values.length !== nnz * comps) {
        throw new DimensionMismatch(
          `SparseMatrixCSC: values length ${values.length} != nnz * components (${nnz * comps})`
        );
      }
      const source = values;
      sourceValueAt = (p) => readScalarAt(source, p * comps, dtype);
    } else {
      if (typeof values.length !== "number") {
        throw new InvalidArgument("SparseMatrixCSC: values must be array-like");
      }
      if (values.length !== nnz) {
        throw new DimensionMismatch(
          `SparseMatrixCSC: values length ${values.length} != nnz (${nnz})`
        );
      }
      sourceValueAt = (p) => {
        const v = values[p];
        if (v === void 0 || v === null) {
          throw new InvalidArgument(`SparseMatrixCSC: missing value at index ${p}`);
        }
        return v;
      };
    }
    const cp = new Uint32Array(cols + 1);
    let prev = -1;
    for (let i = 0; i <= cols; i++) {
      const raw = Number(colptr[i]);
      if (!Number.isInteger(raw)) {
        throw new InvalidArgument(`SparseMatrixCSC: colptr[${i}] is not an integer`);
      }
      const v = raw - base;
      if (v < 0 || v > nnz) {
        throw new InvalidArgument(
          `SparseMatrixCSC: colptr[${i}] = ${raw} is out of range for nnz ${nnz}`
        );
      }
      if (i === 0 && v !== 0) {
        throw new InvalidArgument(`SparseMatrixCSC: colptr[0] must be ${base} (got ${raw})`);
      }
      if (i > 0 && v < prev) {
        throw new InvalidArgument("SparseMatrixCSC: colptr must be nondecreasing");
      }
      if (v > 4294967295) {
        throw new InvalidArgument("SparseMatrixCSC: colptr exceeds 32-bit index range");
      }
      cp[i] = v;
      prev = v;
    }
    if (cp[cols] !== nnz) {
      throw new InvalidArgument(
        `SparseMatrixCSC: colptr[cols] (${cp[cols] + base}) must equal nnz (${nnz})`
      );
    }
    const rawRows = new Uint32Array(nnz);
    for (let p = 0; p < nnz; p++) {
      const raw = Number(rowval[p]);
      if (!Number.isInteger(raw)) {
        throw new InvalidArgument(`SparseMatrixCSC: rowval[${p}] is not an integer`);
      }
      const r = raw - base;
      if (r < 0 || r >= rows) {
        throw new InvalidArgument(
          `SparseMatrixCSC: rowval[${p}] = ${raw} is out of range for ${rows} rows`
        );
      }
      rawRows[p] = r;
    }
    for (let j = 0; j < cols; j++) {
      for (let p = cp[j] + 1; p < cp[j + 1]; p++) {
        if (rawRows[p] <= rawRows[p - 1]) {
          throw new InvalidArgument(
            `SparseMatrixCSC: row indices in column ${j + base} are not strictly ascending (unsorted or duplicate); convert the input with jabr.canonicalizeCSC(...) (sorts rows and sums duplicates into new arrays)`
          );
        }
      }
    }
    const Ctor = typedArrayFor(dtype);
    const exact = base === 0 && colptr instanceof Uint32Array && rowval instanceof Uint32Array && values instanceof Ctor;
    let valuesOut;
    if (exact) {
      valuesOut = values;
    } else {
      valuesOut = new Ctor(nnz * comps);
      for (let p = 0; p < nnz; p++) writeScalarAt(valuesOut, p * comps, dtype, sourceValueAt(p));
    }
    const cpOut = exact ? colptr : cp;
    const rowvalOut = exact ? rowval : rawRows;
    this.rows = rows;
    this.cols = cols;
    this.dtype = dtype;
    this.colptr = cpOut;
    this.rowval = rowvalOut;
    this.values = valuesOut;
    this.data = valuesOut;
    this.nnz = nnz;
  }
  get shape() {
    return [this.rows, this.cols];
  }
  get length() {
    return this.rows * this.cols;
  }
  get nzval() {
    return this.values;
  }
  /**
   * Build a canonical matrix from possibly non-canonical 0-based CSC arrays:
   * each column's row indices are sorted (values permuted along) and
   * duplicate row indices are summed. The inputs are not modified; the result
   * owns new arrays.
   */
  static canonicalize(rows, cols, colptr, rowval, values, options = {}) {
    checkOptions(options, SPARSE_MATRIX_KEYS, "canonicalizeCSC");
    options = options ?? {};
    const dtype = options.dtype ?? inferSparseDtype(values);
    checkDtype2(dtype);
    const base = indexBaseOf(options, "canonicalizeCSC");
    const comps = components(dtype);
    const typed = values instanceof Float32Array || values instanceof Float64Array;
    const nnz = rowval.length;
    if (!Number.isInteger(cols) || cols < 0 || colptr.length !== cols + 1) {
      throw new DimensionMismatch("canonicalizeCSC: colptr must have cols + 1 entries");
    }
    if ((typed ? values.length / comps : values.length) !== nnz) {
      throw new DimensionMismatch("canonicalizeCSC: values length must match rowval");
    }
    if (Number(colptr[0]) - base !== 0 || Number(colptr[cols]) - base !== nnz) {
      throw new InvalidArgument(
        `canonicalizeCSC: colptr must start at ${base} and end at nnz + ${base}`
      );
    }
    const at = (p) => typed ? readScalarAt(values, p * comps, dtype) : values[p];
    const row = (p) => Number(rowval[p]) - base;
    const cp = [0];
    const rv = [];
    const vx = [];
    for (let j = 0; j < cols; j++) {
      const start = Number(colptr[j]) - base;
      const end = Number(colptr[j + 1]) - base;
      if (!Number.isInteger(start) || !Number.isInteger(end) || end < start || end > nnz) {
        throw new InvalidArgument("canonicalizeCSC: colptr must be non-decreasing and <= nnz");
      }
      const order = [];
      for (let p = start; p < end; p++) order.push(p);
      order.sort((a, b) => row(a) - row(b) || a - b);
      for (let k = 0; k < order.length; k++) {
        const r = row(order[k]);
        if (k > 0 && r === rv[rv.length - 1]) {
          vx[vx.length - 1] = addScalar(dtype, vx[vx.length - 1], at(order[k]));
        } else {
          rv.push(r);
          vx.push(at(order[k]));
        }
      }
      cp.push(rv.length);
    }
    return new _SparseMatrixCSC(rows, cols, cp, rv, vx, { dtype });
  }
  /** Build a canonical CSC matrix from a dense matrix (or nested array). */
  static fromDense(source, options = {}) {
    checkOptions(options, ["dtype"], "SparseMatrixCSC.fromDense");
    options = options ?? {};
    let m;
    if (isMatrixLike(source)) {
      m = source;
    } else if (Array.isArray(source) || ArrayBuffer.isView(source)) {
      m = matrixFromNested(source, "col", { dtype: options.dtype });
    } else {
      throw new InvalidArgument("SparseMatrixCSC.fromDense: expected a matrix or nested array");
    }
    const dtype = options.dtype ?? m.dtype;
    checkDtype2(dtype);
    const rows = m.rows;
    const cols = m.cols;
    const colptr = new Uint32Array(cols + 1);
    const rowList = [];
    const valList = [];
    for (let j = 0; j < cols; j++) {
      colptr[j] = rowList.length;
      for (let i = 0; i < rows; i++) {
        const v = m.get(i, j);
        if (!isZeroScalar(m.dtype, v)) {
          rowList.push(i);
          valList.push(v);
        }
      }
    }
    colptr[cols] = rowList.length;
    return new _SparseMatrixCSC(rows, cols, colptr, rowList, valList, { dtype });
  }
  /** Sparse element lookup; missing entries are zero. */
  get(i, j) {
    if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= this.rows || j >= this.cols) {
      throw new RangeError(
        `sparse matrix index (${i}, ${j}) out of bounds for ${this.rows}\xD7${this.cols}`
      );
    }
    let lo = this.colptr[j];
    let hi = this.colptr[j + 1] - 1;
    while (lo <= hi) {
      const mid = lo + hi >>> 1;
      const r = this.rowval[mid];
      if (r === i) return readScalarAt(this.values, mid * components(this.dtype), this.dtype);
      if (r < i) lo = mid + 1;
      else hi = mid - 1;
    }
    return zeroScalarOf(this.dtype);
  }
  /** Nested row-major array copy of the matrix. */
  toArray() {
    const out = new Array(this.rows);
    for (let i = 0; i < this.rows; i++) {
      const row = new Array(this.cols);
      for (let j = 0; j < this.cols; j++) row[j] = this.get(i, j);
      out[i] = row;
    }
    return out;
  }
  /** Dense matrix copy (attached to `owner` or this matrix's owner, if any). */
  toDense(owner) {
    const out = allocateMatrix("col", this.rows, this.cols, this.dtype, owner ?? this._jabr);
    const comps = components(this.dtype);
    for (let j = 0; j < this.cols; j++) {
      for (let p = this.colptr[j]; p < this.colptr[j + 1]; p++) {
        out.set(this.rowval[p], j, readScalarAt(this.values, p * comps, this.dtype));
      }
    }
    return out;
  }
  copy() {
    const out = new _SparseMatrixCSC(this.rows, this.cols, this.colptr, this.rowval, this.values, {
      dtype: this.dtype
    });
    out._jabr = this._jabr;
    return out;
  }
  toString() {
    return `SparseMatrixCSC(${this.rows}\xD7${this.cols}, ${this.dtype}, nnz=${this.nnz})`;
  }
};
function isSparseOwner(value) {
  return value !== null && typeof value === "object" && value._abi !== void 0 && typeof value._looksLikeVector === "function" && typeof value._toVector === "function" && typeof value._toMatrix === "function" && typeof value._requireType === "function";
}
function resolveFactorArgs(first, second, third, allowed, what) {
  let owner;
  let input;
  let options;
  if (isSparseOwner(first)) {
    owner = first;
    input = second;
    options = third ?? {};
  } else {
    input = first;
    if (isSparseOwner(second)) {
      owner = second;
      options = third ?? {};
    } else {
      options = second ?? {};
      owner = input && typeof input === "object" ? input._jabr : void 0;
    }
  }
  if (!isSparseOwner(owner)) {
    throw new InvalidArgument(
      "sparse factorization requires a Jabr instance (use jabr.sparseCholesky(A), jabr.sparseLU(A), ...)"
    );
  }
  if (options === null || typeof options !== "object") {
    throw new InvalidArgument("sparse factorization options must be an object");
  }
  checkOptions(options, allowed, what);
  return { owner, input, options };
}
function asSparseMatrix(input) {
  if (input instanceof SparseMatrixCSC) return input;
  if (input && typeof input === "object" && "colptr" in input && "rowval" in input) {
    return new SparseMatrixCSC(input);
  }
  if (isMatrixLike(input) || Array.isArray(input) || ArrayBuffer.isView(input)) {
    return SparseMatrixCSC.fromDense(input);
  }
  throw new InvalidArgument(
    "expected a SparseMatrixCSC, sparse CSC object, dense matrix or nested array"
  );
}
var SparseFactorization = class {
  dtype;
  rows;
  cols;
  info;
  kind;
  owner;
  handle;
  _freed = false;
  constructor(owner, dtype, rows, cols, info, kind, handle) {
    this.owner = owner;
    this.dtype = dtype;
    this.rows = rows;
    this.cols = cols;
    this.info = info;
    this.kind = kind;
    this.handle = handle;
    owner._registerSparseFactor?.(this);
  }
  get issuccess() {
    return this.info === 0;
  }
  get freed() {
    return this._freed;
  }
  get closed() {
    return this._freed;
  }
  get uplo() {
    return void 0;
  }
  _ensureOpen() {
    if (this._freed) {
      throw new InvalidArgument(`sparse ${this.kind} factor has been freed`);
    }
  }
  _solveRaw(b, x) {
    this._ensureOpen();
    if (this.rows === 0 || this.cols === 0) return;
    const res = this.owner._abi.raw(this.dtype, "sparse_factor_solve", [
      { kind: "ptr", value: this.handle },
      { kind: "typedArray", tag: this.dtype, count: this.rows, value: b, dir: "in" },
      { kind: "typedArray", tag: this.dtype, count: this.cols, value: x, dir: "out" }
    ]);
    const st = Number(res.value);
    if (st !== 0) throw errorFromStatus(st, `sparse_${this.kind}_solve`, 0);
  }
  solve(rhs) {
    this._ensureOpen();
    const owner = this.owner;
    const tag = this.dtype;
    const inLen = this.rows;
    const outLen = this.cols;
    const comps = components(tag);
    if (owner._looksLikeVector(rhs)) {
      const v = owner._toVector(rhs, tag);
      if (v.length !== inLen) {
        throw new DimensionMismatch(
          `sparse ${this.kind} solve: rhs length ${v.length} != ${inLen}`
        );
      }
      const b2 = makeScalarArray(tag, inLen);
      for (let i = 0; i < inLen; i++) writeScalarAt(b2, i * comps, tag, v.get(i));
      const x2 = makeScalarArray(tag, outLen);
      this._solveRaw(b2, x2);
      const out2 = allocateVector(outLen, tag, owner);
      for (let i = 0; i < outLen; i++) {
        out2.set(i, readScalarAt(x2, i * comps, tag));
      }
      return out2;
    }
    const M = owner._toMatrix(rhs, tag);
    if (M.rows !== inLen) {
      throw new DimensionMismatch(`sparse ${this.kind} solve: rhs rows ${M.rows} != ${inLen}`);
    }
    const out = allocateMatrix("col", outLen, M.cols, tag, owner);
    if (outLen === 0 || M.cols === 0) return out;
    const b = makeScalarArray(tag, inLen);
    const x = makeScalarArray(tag, outLen);
    for (let j = 0; j < M.cols; j++) {
      for (let i = 0; i < inLen; i++) writeScalarAt(b, i * comps, tag, M.get(i, j));
      this._solveRaw(b, x);
      for (let i = 0; i < outLen; i++) {
        out.set(i, j, readScalarAt(x, i * comps, tag));
      }
    }
    return out;
  }
  ldiv(rhs) {
    return this.solve(rhs);
  }
  solveInto(rhs) {
    return this.ldivInto(rhs);
  }
  ldivInto(rhs) {
    if (!isMatrixLike(rhs) && !isJabrVector(rhs))
      throw new InvalidArgument(
        "ldivInto solves in place and needs a JabrVector/JabrMatrix right-hand side; use solve() for a new result"
      );
    if (rhs.dtype !== this.dtype)
      throw new InvalidArgument(
        `ldivInto: the right-hand side has dtype ${rhs.dtype} but the solution has dtype ${this.dtype}; it is updated in place and Jabr never narrows or converts results. Pass rhs.astype("${this.dtype}") (or matching dtypes) and use it`
      );
    if (isMatrixLike(rhs) && rhs._kind() !== "dense")
      throw new InvalidArgument(
        `ldivInto: the right-hand side is a ${rhs._kind()} view, which cannot hold the full solution; pass a dense matrix`
      );
    const sol = this.solve(rhs);
    if (isMatrixLike(rhs)) {
      if (!isMatrixLike(sol)) throw new InvalidArgument("expected a matrix solution");
      if (rhs.rows < sol.rows || rhs.cols !== sol.cols) {
        throw new DimensionMismatch(
          `ldivInto: solution is ${sol.rows}\xD7${sol.cols}, rhs is ${rhs.rows}\xD7${rhs.cols}`
        );
      }
      for (let i = 0; i < sol.rows; i++) {
        for (let j = 0; j < sol.cols; j++) rhs.set(i, j, sol.get(i, j));
      }
      return rhs;
    }
    const n = Math.min(rhs.length, sol.length);
    for (let i = 0; i < n; i++) rhs.set(i, sol.get(i));
    return rhs;
  }
  free() {
    if (this._freed) return;
    this._freed = true;
    const handle = this.handle;
    this.handle = null;
    this.owner._unregisterSparseFactor?.(this);
    if (handle !== null && handle !== void 0 && handle !== 0) {
      this.owner._abi.call(
        this.dtype,
        "sparse_factor_free",
        [{ kind: "ptr", value: handle }],
        "void"
      );
    }
  }
  delete() {
    this.free();
  }
  dispose() {
    this.free();
  }
  [Symbol.dispose]() {
    this.free();
  }
};
function createSparseFactor(owner, input, name, kind, extraArgs = []) {
  const matrix = asSparseMatrix(input);
  if (kind === "qr" && matrix.rows < matrix.cols) {
    throw new DimensionMismatch(
      `sparse QR requires rows >= cols, got ${matrix.rows}\xD7${matrix.cols}`
    );
  }
  owner._requireType(matrix.dtype);
  const res = owner._abi.raw(matrix.dtype, name, [
    { kind: "sparse", value: matrix },
    ...extraArgs,
    { kind: "ptrOut" },
    { kind: "sizeOut" }
  ]);
  const info = Number(res.outs[1] ?? 0);
  const handle = res.outs[0];
  const st = Number(res.value);
  if (st !== 0) {
    if (handle !== null && handle !== void 0 && handle !== 0) {
      try {
        owner._abi.call(
          matrix.dtype,
          "sparse_factor_free",
          [{ kind: "ptr", value: handle }],
          "void"
        );
      } catch {
      }
    }
    if (st === 4) {
      throw new InvalidArgument(
        `${name}: invalid argument (the values contain NaN or Infinity, or a Cholesky/LDLT input stores only its strict upper triangle)`
      );
    }
    throw errorFromStatus(st, name, info);
  }
  if (handle === null || handle === void 0 || handle === 0) {
    throw new JabrError(`${name} returned a null factor handle`);
  }
  return { matrix, handle, info };
}
var SparseCholeskyFactor = class extends SparseFactorization {
  constructor(first, second, third) {
    const { owner, input, options } = resolveFactorArgs(
      first,
      second,
      third,
      ["check"],
      "sparseCholesky"
    );
    const check = boolOpt(options.check, true, "sparseCholesky: check");
    const { matrix, handle, info } = createSparseFactor(
      owner,
      input,
      "sparse_cholesky_factor",
      "cholesky",
      [{ kind: "int", value: check ? 1 : 0 }]
    );
    super(owner, matrix.dtype, matrix.rows, matrix.cols, info, "cholesky", handle);
  }
};
var SparseLDLTFactor = class extends SparseFactorization {
  constructor(first, second, third) {
    const { owner, input } = resolveFactorArgs(first, second, third, [], "sparseLdlt");
    const { matrix, handle, info } = createSparseFactor(owner, input, "sparse_ldlt_factor", "ldlt");
    super(owner, matrix.dtype, matrix.rows, matrix.cols, info, "ldlt", handle);
  }
};
var SparseLUFactor = class extends SparseFactorization {
  constructor(first, second, third) {
    const { owner, input } = resolveFactorArgs(first, second, third, [], "sparseLU");
    const { matrix, handle, info } = createSparseFactor(owner, input, "sparse_lu_factor", "lu");
    super(owner, matrix.dtype, matrix.rows, matrix.cols, info, "lu", handle);
  }
};
var SparseQRFactor = class extends SparseFactorization {
  constructor(first, second, third) {
    const { owner, input } = resolveFactorArgs(first, second, third, [], "sparseQR");
    const { matrix, handle, info } = createSparseFactor(owner, input, "sparse_qr_factor", "qr");
    super(owner, matrix.dtype, matrix.rows, matrix.cols, info, "qr", handle);
  }
};

// typescript/src/jabr.ts
var import_meta = {};
function moduleBaseUrl() {
  try {
    const meta = import_meta;
    if (meta && typeof meta.url === "string" && meta.url) return new URL(".", meta.url);
  } catch {
  }
  if (typeof __dirname === "string") {
    let p = __dirname.replace(/\\/g, "/");
    if (/^[A-Za-z]:\//.test(p)) p = "/" + p;
    else if (!p.startsWith("/")) p = "/" + p;
    const encoded = p.split("/").map((seg, i) => i === 0 ? "" : encodeURIComponent(seg)).join("/");
    try {
      return new URL("file://" + encoded + "/");
    } catch {
      return void 0;
    }
  }
  return void 0;
}
async function fileUrlToPath(url) {
  const u = typeof url === "string" ? new URL(url) : url;
  if (u.protocol === "file:") {
    try {
      const spec = "node:url";
      const urlMod = await import(
        /* @vite-ignore */
        spec
      );
      if (urlMod && typeof urlMod.fileURLToPath === "function") return urlMod.fileURLToPath(u);
    } catch {
    }
  }
  let p = decodeURIComponent(u.pathname);
  if (/^\/[A-Za-z]:\//.test(p)) p = p.slice(1);
  return p;
}
var Workspace = class {
  dtype;
  maxThreads;
  handle;
  _closed = false;
  owner;
  constructor(owner, dtype, maxThreads = 1) {
    if (!Number.isInteger(maxThreads) || maxThreads < 1) {
      throw new RangeError("maxThreads must be a positive integer");
    }
    if (!owner._abi.hasType(dtype)) {
      throw new InvalidArgument(`libjabr was not compiled with scalar type ${dtype}`);
    }
    this.owner = owner;
    this.dtype = dtype;
    this.maxThreads = maxThreads;
    this.handle = owner._abi.workspaceCreate(dtype, maxThreads);
  }
  get closed() {
    return this._closed;
  }
  _handle() {
    if (this._closed) throw new InvalidArgument("workspace is closed");
    return this.handle;
  }
  close() {
    if (this._closed) return;
    this._closed = true;
    this.owner._abi.workspaceDestroy(this.dtype, this.handle);
    this.handle = null;
  }
  dispose() {
    this.close();
  }
};
function opCode(transpose, conj) {
  return (transpose ? 1 : 0) | (conj ? 2 : 0);
}
function descriptorLayout(v) {
  if (v === 0 || v === 1) return v;
  if (typeof v === "string") {
    const s = v.toLowerCase();
    if (s === "row" || s === "rowmajor" || s === "r") return 0;
    if (s === "col" || s === "column" || s === "colmajor" || s === "c") return 1;
  }
  throw new InvalidArgument(
    `matrix: descriptor layout must be 0/"row" or 1/"col", got ${String(v)}`
  );
}
var FACTOR_SOLVE_KEYS = ["threads", "ws"];
var EIGEN_KEYS = ["threads", "ws", "hermitian", "uplo", "upper"];
var LDLT_KEYS = ["threads", "ws", "check", "uplo", "upper", "pivot"];
var GEMM_KEYS = ["alpha", "beta", "transa", "transb", "threads", "ws"];
var RANKK_KEYS = ["alpha", "beta", "uplo", "trans", "transa", "threads", "ws"];
var RANK2K_KEYS = [...RANKK_KEYS, "transb"];
var SYMM_KEYS = ["alpha", "beta", "side", "uplo", "transa", "transb", "threads", "ws"];
var TRI_KEYS = ["alpha", "side", "uplo", "trans", "transa", "diag", "threads", "ws"];
function uploOption(opts, what) {
  const upper = boolOpt(opts.upper, void 0, `${what}: upper`);
  if (upper === void 0) return opts.uplo;
  if (opts.uplo !== void 0 && normalizeUplo(opts.uplo) === "U" !== upper)
    throw new InvalidArgument(
      `${what}: contradictory uplo=${String(opts.uplo)} and upper=${String(upper)}`
    );
  return upper ? "U" : "L";
}
function denseOpCode(info) {
  return opCode(info.transpose, info.conj);
}
function transCode(op) {
  return op === "N" ? 0 : op === "T" ? 1 : 3;
}
function triOpCode(tri) {
  return opCode(tri.transpose, tri.conj);
}
function scalarOne(dtype) {
  return isComplex(dtype) ? { re: 1, im: 0 } : 1;
}
function signedLogabs(dtype, logabs, sign) {
  const sc = toComplex(sign);
  if (Number.isNaN(logabs) || Number.isNaN(sc.re) || Number.isNaN(sc.im)) {
    return [NaN, isComplex(dtype) ? { re: NaN, im: NaN } : NaN];
  }
  if (logabs === -Infinity) return [-Infinity, isComplex(dtype) ? { re: 0, im: 0 } : 0];
  if (!isComplex(dtype)) return [logabs, sign];
  const m = Math.hypot(sc.re, sc.im);
  return [logabs, m > 0 && Number.isFinite(m) ? { re: sc.re / m, im: sc.im / m } : sc];
}
function logdetFromParts(la, s) {
  if (typeof s === "number") {
    if (s === 0) return -Infinity;
    if (s < 0) {
      throw new InvalidArgument(
        "logdet: the determinant is negative, so its logarithm is not real; use logabsdet"
      );
    }
    return la;
  }
  if (s.re === 0 && s.im === 0) return { re: -Infinity, im: 0 };
  return { re: la, im: Math.atan2(s.im, s.re) };
}
function scalarZero(dtype) {
  return isComplex(dtype) ? { re: 0, im: 0 } : 0;
}
function permParity(p, n) {
  const seen = new Uint8Array(n);
  let parity = 0;
  for (let i = 0; i < n; i++) {
    if (seen[i]) continue;
    let len = 0;
    let j = i;
    while (!seen[j]) {
      seen[j] = 1;
      j = p[j];
      len++;
    }
    parity += len - 1;
  }
  return parity;
}
function requireInplaceDtype(have, want, name) {
  if (have !== want)
    throw new InvalidArgument(
      `${name}: the right-hand side has dtype ${have} but the solution has dtype ${want}; it is updated in place and Jabr never narrows or converts results. Pass rhs.astype("${want}") (or matching dtypes) and use it`
    );
}
function requireDenseInplace(rhs, name) {
  if (isMatrixLike(rhs) && rhs._kind() !== "dense")
    throw new InvalidArgument(
      `${name}: the right-hand side is a ${rhs._kind()} view, which cannot hold the full solution; pass a dense matrix`
    );
}
function copyLogicalInto(src, dst) {
  if (isJabrVector(src)) {
    if (dst.cols !== 1 || dst.rows !== src.length) {
      throw new DimensionMismatch(
        `vector copy: destination is ${dst.rows}\xD7${dst.cols}, vector length ${src.length}`
      );
    }
    for (let i = 0; i < src.length; i++) dst.set(i, 0, src.get(i));
    return;
  }
  if (dst.rows !== src.rows || dst.cols !== src.cols) {
    throw new DimensionMismatch(
      `copy: destination ${dst.rows}\xD7${dst.cols} != source ${src.rows}\xD7${src.cols}`
    );
  }
  for (let i = 0; i < src.rows; i++) {
    for (let j = 0; j < src.cols; j++) dst.set(i, j, src.get(i, j));
  }
}
function vectorAsColumnMatrix(v, owner, dtype) {
  const tag = dtype ?? v.dtype;
  const m = allocateMatrix(1, v.length, 1, tag, owner);
  for (let i = 0; i < v.length; i++) {
    let value = v.get(i);
    if (isComplex(tag) && !isComplex(v.dtype)) value = { re: value, im: 0 };
    else if (!isComplex(tag) && isComplex(v.dtype)) value = value.re;
    m.set(i, 0, value);
  }
  return m;
}
function matrixAsVector(m, owner) {
  if (m.cols !== 1)
    throw new DimensionMismatch(
      `expected a column matrix for vector result, got ${m.rows}\xD7${m.cols}`
    );
  const v = allocateVector(m.rows, m.dtype, owner);
  for (let i = 0; i < m.rows; i++) v.set(i, m.get(i, 0));
  return v;
}
function factorDenseInput(A, owner) {
  if (A instanceof JabrMatrix) return A;
  if (A instanceof OpView) {
    return materializeMatrixLike(A);
  }
  if (A instanceof TriangularView || A instanceof SymmetricView) {
    return materializeMatrixLike(A);
  }
  return materializeMatrixLike(A);
}
function symmetrySource(A, uploOption2) {
  let upper;
  let herm;
  if (A instanceof SymmetricView) {
    upper = A.isUpper;
    herm = A.isHermitian;
  } else if (A._kind() === "sym") {
    const s = A._resolveSym();
    upper = s.upper;
    herm = s.herm;
  } else if (A._kind() === "packed-sym" || A._kind() === "packed-herm") {
    upper = A.isUpper;
    herm = A._kind() === "packed-herm";
  } else {
    upper = normalizeUplo(uploOption2 ?? "U") === "U";
    herm = true;
  }
  const input = A instanceof JabrMatrix ? A : materializeMatrixLike(A);
  return { input, upper, herm, dtype: A.dtype };
}
var DenseFactorization = class {
  dtype;
  info;
  owner;
  threads;
  constructor(owner, dtype, info, threads) {
    this.owner = owner;
    this.dtype = dtype;
    this.info = info;
    this.threads = threads;
  }
  get issuccess() {
    return this.info === 0;
  }
  ldiv(rhs, opts) {
    return this.solve(rhs, opts);
  }
  ldivInto(rhs, opts) {
    if (!isJabrVector(rhs) && !isMatrixLike(rhs))
      throw new InvalidArgument(
        "ldivInto solves in place and needs a JabrVector/JabrMatrix right-hand side; use solve() for a new result"
      );
    requireInplaceDtype(rhs.dtype, this.dtype, "ldivInto");
    requireDenseInplace(rhs, "ldivInto");
    const sol = this.solve(rhs, opts);
    if (isJabrVector(rhs)) {
      if (!isJabrVector(sol)) throw new InvalidArgument("internal: expected vector solution");
      for (let i = 0; i < rhs.length; i++) rhs.set(i, sol.get(i));
      return rhs;
    }
    if (!isMatrixLike(sol) || !isMatrixLike(rhs))
      throw new InvalidArgument("expected a matrix right-hand side");
    for (let i = 0; i < rhs.rows; i++) {
      for (let j = 0; j < rhs.cols; j++) rhs.set(i, j, sol.get(i, j));
    }
    return rhs;
  }
  solveInto(rhs, opts) {
    return this.ldivInto(rhs, opts);
  }
};
var CholeskyFactor = class extends DenseFactorization {
  _data;
  _uplo;
  _n;
  constructor(owner, data, uplo, info, threads) {
    super(owner, data.dtype, info, threads);
    this._data = data;
    this._uplo = uplo;
    this._n = data.rows;
  }
  get rows() {
    return this._n;
  }
  get cols() {
    return this._n;
  }
  get uplo() {
    return this._uplo;
  }
  get factors() {
    return this._data;
  }
  get L() {
    return new TriangularView(this._data, false, false);
  }
  get U() {
    return new TriangularView(this._data, false, false).adjoint();
  }
  reconstruct() {
    const n = this._n;
    const L = this._data;
    const out = allocateMatrix("col", n, n, this.dtype, this.owner);
    const herm = isComplex(this.dtype);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        let s = scalarZero(this.dtype);
        const kMax = Math.min(i, j);
        for (let k = 0; k <= kMax; k++) {
          const lik = i >= k ? L.get(i, k) : scalarZero(this.dtype);
          let ljk = j >= k ? L.get(j, k) : scalarZero(this.dtype);
          if (herm) ljk = conjValue(this.dtype, ljk);
          s = addScalar(this.dtype, s, mulScalar(this.dtype, lik, ljk));
        }
        out.set(i, j, s);
      }
    }
    return out;
  }
  solve(rhs, opts = {}) {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    let X;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs, this.dtype);
      if (v.length !== this._n)
        throw new DimensionMismatch(`Cholesky solve: rhs length ${v.length} != ${this._n}`);
      X = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs, this.dtype);
      if (M.rows !== this._n)
        throw new DimensionMismatch(`Cholesky solve: rhs rows ${M.rows} != ${this._n}`);
      X = allocateMatrix(M.layout, M.rows, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, X);
    }
    const xref = X._denseInfo().ref;
    this.owner._abi.trsm(
      this.dtype,
      ws,
      this._data._denseInfo().ref,
      false,
      0,
      false,
      xref,
      scalarOne(this.dtype),
      true,
      threads
    );
    this.owner._abi.trsm(
      this.dtype,
      ws,
      this._data._denseInfo().ref,
      false,
      3,
      false,
      xref,
      scalarOne(this.dtype),
      true,
      threads
    );
    if (rhsIsVector) return matrixAsVector(X, this.owner);
    return X;
  }
  det() {
    const vals = [];
    for (let i = 0; i < this._n; i++) {
      const v = this._data.get(i, i);
      vals.push(v, v);
    }
    let d = scalarOne(this.dtype);
    for (const v of vals) d = mulScalar(this.dtype, d, v);
    return d;
  }
  logabsdet() {
    const vals = [];
    for (let i = 0; i < this._n; i++) {
      const v = this._data.get(i, i);
      vals.push(v, v);
    }
    let logabs = 0;
    let sign = scalarOne(this.dtype);
    for (const v of vals) {
      const a = absScalar(this.dtype, v);
      logabs += Math.log(a);
      const z = toComplex(v);
      if (a !== 0) {
        sign = mulScalar(this.dtype, sign, unitComplex(z));
      }
    }
    return signedLogabs(this.dtype, logabs, sign);
  }
  logdet() {
    return this.logabsdet()[0];
  }
};
var LDLTFactor = class extends DenseFactorization {
  _Lmat;
  _Ddiag;
  _Dsub;
  _p;
  _block2;
  _uplo;
  _herm;
  _n;
  constructor(owner, Lmat, Ddiag, Dsub, p, block2, uplo, herm, info, threads) {
    super(owner, Lmat.dtype, info, threads);
    this._Lmat = Lmat;
    this._Ddiag = Ddiag;
    this._Dsub = Dsub;
    this._p = p;
    this._block2 = block2;
    this._uplo = uplo;
    this._herm = herm;
    this._n = Lmat.rows;
  }
  get rows() {
    return this._n;
  }
  get cols() {
    return this._n;
  }
  get uplo() {
    return this._uplo;
  }
  get herm() {
    return this._herm;
  }
  get p() {
    return this._p.slice();
  }
  get perm() {
    return this.p;
  }
  get block2() {
    return this._block2.slice();
  }
  get Lmat() {
    return this._Lmat;
  }
  get L() {
    return new TriangularView(this._Lmat, false, true);
  }
  get D() {
    const n = this._n;
    const D = allocateMatrix("col", n, n, this.dtype, this.owner);
    let i = 0;
    while (i < n) {
      if (i + 1 < n && this._block2[i]) {
        D.set(i, i, this._Ddiag[i]);
        D.set(i + 1, i + 1, this._Ddiag[i + 1]);
        D.set(i + 1, i, this._Dsub[i]);
        const upper = this._herm ? conjValue(this.dtype, this._Dsub[i]) : this._Dsub[i];
        D.set(i, i + 1, upper);
        i += 2;
      } else {
        D.set(i, i, this._Ddiag[i]);
        i += 1;
      }
    }
    return D;
  }
  get Dmat() {
    return this.D;
  }
  reconstruct() {
    const n = this._n;
    const D = this.D;
    const L = this._Lmat;
    const LD = allocateMatrix("col", n, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        let s = scalarZero(this.dtype);
        for (let l = 0; l < n; l++) {
          const v = i === l ? scalarOne(this.dtype) : i > l ? L.get(i, l) : scalarZero(this.dtype);
          s = addScalar(this.dtype, s, mulScalar(this.dtype, v, D.get(l, j)));
        }
        LD.set(i, j, s);
      }
    }
    const B = allocateMatrix("col", n, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        let s = scalarZero(this.dtype);
        for (let l = 0; l < n; l++) {
          const v = j === l ? scalarOne(this.dtype) : j > l ? L.get(j, l) : scalarZero(this.dtype);
          const adj = this._herm ? conjValue(this.dtype, v) : v;
          s = addScalar(this.dtype, s, mulScalar(this.dtype, LD.get(i, l), adj));
        }
        B.set(i, j, s);
      }
    }
    const out = allocateMatrix("col", n, n, this.dtype, this.owner);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        out.set(this._p[i], this._p[j], B.get(i, j));
      }
    }
    return out;
  }
  solve(rhs, opts = {}) {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    const n = this._n;
    let X;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs, this.dtype);
      if (v.length !== n) throw new DimensionMismatch(`LDLT solve: rhs length ${v.length} != ${n}`);
      X = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs, this.dtype);
      if (M.rows !== n) throw new DimensionMismatch(`LDLT solve: rhs rows ${M.rows} != ${n}`);
      X = allocateMatrix("col", n, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, X);
    }
    const permuted = allocateMatrix("col", n, X.cols, this.dtype, this.owner);
    for (let j = 0; j < X.cols; j++) {
      for (let i = 0; i < n; i++) permuted.set(i, j, X.get(this._p[i], j));
    }
    X = permuted;
    const xref = X._denseInfo().ref;
    const lref = this._Lmat._denseInfo().ref;
    this.owner._abi.trsm(
      this.dtype,
      ws,
      lref,
      false,
      0,
      true,
      xref,
      scalarOne(this.dtype),
      true,
      threads
    );
    const comps = components(this.dtype);
    for (let j = 0; j < X.cols; j++) {
      let k = 0;
      while (k < n) {
        if (k + 1 < n && this._block2[k]) {
          const a = this._Ddiag[k];
          const c = this._Ddiag[k + 1];
          const b = this._Dsub[k];
          const bbar = this._herm ? conjValue(this.dtype, b) : b;
          const y1 = X.get(k, j);
          const y2 = X.get(k + 1, j);
          if (isZeroScalar(this.dtype, b)) {
            if (isZeroScalar(this.dtype, a) || isZeroScalar(this.dtype, c)) {
              throw new SingularError("LDLT solve: singular 2x2 block", k + 1);
            }
            X.set(k, j, divScalar(this.dtype, y1, a));
            X.set(k + 1, j, divScalar(this.dtype, y2, c));
          } else {
            const pp = divScalar(this.dtype, a, b);
            const qq = divScalar(this.dtype, c, bbar);
            const tden = subScalar(
              this.dtype,
              mulScalar(this.dtype, pp, qq),
              scalarOne(this.dtype)
            );
            if (isZeroScalar(this.dtype, tden)) {
              throw new SingularError("LDLT solve: singular 2x2 block", k + 1);
            }
            const t = divScalar(this.dtype, scalarOne(this.dtype), tden);
            const y1b = divScalar(this.dtype, y1, b);
            const y2b = divScalar(this.dtype, y2, b);
            const y1bb = divScalar(this.dtype, y1, bbar);
            const y2bb = divScalar(this.dtype, y2, bbar);
            X.set(
              k,
              j,
              mulScalar(this.dtype, t, subScalar(this.dtype, mulScalar(this.dtype, qq, y1b), y2b))
            );
            X.set(
              k + 1,
              j,
              mulScalar(
                this.dtype,
                t,
                subScalar(this.dtype, mulScalar(this.dtype, pp, y2bb), y1bb)
              )
            );
          }
          k += 2;
        } else {
          const d = this._Ddiag[k];
          if (isZeroScalar(this.dtype, d))
            throw new SingularError("LDLT solve: singular pivot", k + 1);
          X.set(k, j, divScalar(this.dtype, X.get(k, j), d));
          k += 1;
        }
      }
    }
    this.owner._abi.trsm(
      this.dtype,
      ws,
      lref,
      false,
      this._herm ? 3 : 1,
      true,
      xref,
      scalarOne(this.dtype),
      true,
      threads
    );
    const out = allocateMatrix("col", n, X.cols, this.dtype, this.owner);
    for (let j = 0; j < X.cols; j++) {
      for (let i = 0; i < n; i++) out.set(this._p[i], j, X.get(i, j));
    }
    if (rhsIsVector) return matrixAsVector(out, this.owner);
    return out;
  }
  det() {
    const vals = this.detParts();
    let d = scalarOne(this.dtype);
    for (const v of vals) d = mulScalar(this.dtype, d, v);
    return d;
  }
  logabsdet() {
    const vals = this.detParts();
    let logabs = 0;
    let sign = scalarOne(this.dtype);
    for (const v of vals) {
      const a = absScalar(this.dtype, v);
      logabs += Math.log(a);
      if (a !== 0) {
        const z = toComplex(v);
        sign = mulScalar(this.dtype, sign, unitComplex(z));
      }
    }
    return signedLogabs(this.dtype, logabs, sign);
  }
  detParts() {
    const n = this._n;
    const vals = [];
    let k = 0;
    while (k < n) {
      if (k + 1 < n && this._block2[k]) {
        const a = this._Ddiag[k];
        const c = this._Ddiag[k + 1];
        const b = this._Dsub[k];
        const bbar = this._herm ? conjValue(this.dtype, b) : b;
        if (isZeroScalar(this.dtype, b)) {
          vals.push(a, c);
        } else {
          const pq1 = subScalar(
            this.dtype,
            mulScalar(this.dtype, divScalar(this.dtype, a, b), divScalar(this.dtype, c, bbar)),
            scalarOne(this.dtype)
          );
          if (this._herm) {
            const ab = absScalar(this.dtype, b);
            vals.push(ab, ab, isComplex(this.dtype) ? { re: toComplex(pq1).re, im: 0 } : pq1);
          } else {
            vals.push(b, bbar, pq1);
          }
        }
        k += 2;
      } else {
        vals.push(this._Ddiag[k]);
        k += 1;
      }
    }
    return vals;
  }
};
var LUFactor = class extends DenseFactorization {
  _data;
  _p;
  _ipiv;
  _m;
  _n;
  constructor(owner, data, p, ipiv, info, threads) {
    super(owner, data.dtype, info, threads);
    this._data = data;
    this._p = p;
    this._ipiv = ipiv;
    this._m = data.rows;
    this._n = data.cols;
  }
  get rows() {
    return this._m;
  }
  get cols() {
    return this._n;
  }
  get uplo() {
    return void 0;
  }
  get p() {
    return this._p.slice();
  }
  get ipiv() {
    return this._ipiv.slice();
  }
  get factors() {
    return this._data;
  }
  get L() {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    if (m === n) return new TriangularView(this._data, false, true);
    const L = allocateMatrix("col", m, k, this.dtype, this.owner);
    for (let j = 0; j < k; j++) {
      L.set(j, j, scalarOne(this.dtype));
      for (let i = j + 1; i < m; i++) L.set(i, j, this._data.get(i, j));
    }
    return L;
  }
  get U() {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    if (m === n) return new TriangularView(this._data, true, false);
    const U = allocateMatrix("col", k, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < Math.min(j + 1, k); i++) U.set(i, j, this._data.get(i, j));
    }
    return U;
  }
  reconstruct() {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    const X = allocateMatrix("col", m, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < m; i++) {
        let s = scalarZero(this.dtype);
        for (let l = 0; l < k; l++) {
          const lik = i === l ? scalarOne(this.dtype) : i > l ? this._data.get(i, l) : scalarZero(this.dtype);
          const ulj = l <= j ? this._data.get(l, j) : scalarZero(this.dtype);
          s = addScalar(this.dtype, s, mulScalar(this.dtype, lik, ulj));
        }
        X.set(i, j, s);
      }
    }
    const out = allocateMatrix("col", m, n, this.dtype, this.owner);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) out.set(this._p[i], j, X.get(i, j));
    }
    return out;
  }
  solve(rhs, opts = {}) {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const m = this._m;
    const n = this._n;
    if (m !== n)
      throw new DimensionMismatch(`LU solve requires a square factor, got ${m}\xD7${n}`);
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    let X;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs, this.dtype);
      if (v.length !== n) throw new DimensionMismatch(`LU solve: rhs length ${v.length} != ${n}`);
      X = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs, this.dtype);
      if (M.rows !== n) throw new DimensionMismatch(`LU solve: rhs rows ${M.rows} != ${n}`);
      X = allocateMatrix("col", n, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, X);
    }
    for (let k = 0; k < Math.min(m, n); k++) {
      const p = this._ipiv[k];
      if (p !== k) {
        for (let j = 0; j < X.cols; j++) {
          const a = X.get(k, j);
          X.set(k, j, X.get(p, j));
          X.set(p, j, a);
        }
      }
    }
    const xref = X._denseInfo().ref;
    const dref = this._data._denseInfo().ref;
    this.owner._abi.trsm(
      this.dtype,
      ws,
      dref,
      false,
      0,
      true,
      xref,
      scalarOne(this.dtype),
      true,
      threads
    );
    this.owner._abi.trsm(
      this.dtype,
      ws,
      dref,
      true,
      0,
      false,
      xref,
      scalarOne(this.dtype),
      true,
      threads
    );
    if (rhsIsVector) return matrixAsVector(X, this.owner);
    return X;
  }
  det() {
    const m = this._m;
    const n = this._n;
    if (m !== n) throw new DimensionMismatch("det requires a square LU factor");
    let d = scalarOne(this.dtype);
    for (let i = 0; i < n; i++) d = mulScalar(this.dtype, d, this._data.get(i, i));
    if (permParity(this._p, n) % 2 !== 0) d = negScalar(this.dtype, d);
    return d;
  }
  logabsdet() {
    const m = this._m;
    const n = this._n;
    if (m !== n) throw new DimensionMismatch("logabsdet requires a square LU factor");
    let logabs = 0;
    let sign = permParity(this._p, n) % 2 !== 0 ? negScalar(this.dtype, scalarOne(this.dtype)) : scalarOne(this.dtype);
    for (let i = 0; i < n; i++) {
      const v = this._data.get(i, i);
      const a = absScalar(this.dtype, v);
      logabs += Math.log(a);
      if (a !== 0) {
        const z = toComplex(v);
        sign = mulScalar(this.dtype, sign, unitComplex(z));
      }
    }
    return signedLogabs(this.dtype, logabs, sign);
  }
};
var QRFactor = class extends DenseFactorization {
  _data;
  _tauArr;
  _p;
  _m;
  _n;
  _full;
  _pivoted;
  constructor(owner, data, tau, p, full, pivoted, info, threads) {
    super(owner, data.dtype, info, threads);
    this._data = data;
    this._tauArr = tau;
    this._p = p;
    this._m = data.rows;
    this._n = data.cols;
    this._full = full;
    this._pivoted = pivoted;
  }
  get rows() {
    return this._m;
  }
  get cols() {
    return this._n;
  }
  get uplo() {
    return void 0;
  }
  get full() {
    return this._full;
  }
  get pivoted() {
    return this._pivoted;
  }
  get p() {
    return this._p.slice();
  }
  get perm() {
    return this.p;
  }
  get tau() {
    const out = [];
    const comps = components(this.dtype);
    for (let i = 0; i < Math.min(this._m, this._n); i++) {
      out.push(readScalarAt(this._tauArr, i * comps, this.dtype));
    }
    return out;
  }
  get factors() {
    return this._data;
  }
  tauAt(i) {
    return readScalarAt(this._tauArr, i * components(this.dtype), this.dtype);
  }
  qMatrix(full) {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    const rows = full ? m : k;
    const Q = allocateMatrix("col", m, full ? m : k, this.dtype, this.owner);
    for (let j = 0; j < Q.cols; j++) Q.set(j, j, scalarOne(this.dtype));
    const data = this._data;
    const dtype = this.dtype;
    for (let idx = k - 1; idx >= 0; idx--) {
      const tau = this.tauAt(idx);
      if (isZeroScalar(dtype, tau)) continue;
      for (let col = 0; col < Q.cols; col++) {
        let s = Q.get(idx, col);
        for (let r = idx + 1; r < m; r++) {
          const v = conjValue(dtype, data.get(r, idx));
          s = addScalar(dtype, s, mulScalar(dtype, v, Q.get(r, col)));
        }
        const w = mulScalar(dtype, tau, s);
        Q.set(idx, col, subScalar(dtype, Q.get(idx, col), w));
        for (let r = idx + 1; r < m; r++) {
          Q.set(r, col, subScalar(dtype, Q.get(r, col), mulScalar(dtype, w, data.get(r, idx))));
        }
      }
    }
    return Q;
  }
  rMatrix() {
    const m = this._m;
    const n = this._n;
    const k = Math.min(m, n);
    const rows = this._full ? m : k;
    const R = allocateMatrix("col", rows, n, this.dtype, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < rows; i++) {
        if (i <= j && i < k) R.set(i, j, this._data.get(i, j));
      }
    }
    return R;
  }
  get Q() {
    return this.qMatrix(this._full);
  }
  get R() {
    return this.rMatrix();
  }
  reconstruct() {
    const m = this._m;
    const n = this._n;
    const Q = this.qMatrix(this._full);
    const R = this.rMatrix();
    const X = this.owner.mul(Q, R);
    const out = allocateMatrix("col", m, n, this.dtype, this.owner);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        if (this._pivoted) out.set(i, this._p[j], X.get(i, j));
        else out.set(i, j, X.get(i, j));
      }
    }
    return out;
  }
  solve(rhs, opts = {}) {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const m = this._m;
    const n = this._n;
    if (m < n) throw new DimensionMismatch(`QR solve requires rows >= columns, got ${m}\xD7${n}`);
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    let X;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs, this.dtype);
      if (v.length !== m) throw new DimensionMismatch(`QR solve: rhs length ${v.length} != ${m}`);
      X = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs, this.dtype);
      if (M.rows !== m) throw new DimensionMismatch(`QR solve: rhs rows ${M.rows} != ${m}`);
      X = allocateMatrix("col", m, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, X);
    }
    const k = Math.min(m, n);
    const dtype = this.dtype;
    const data = this._data;
    for (let idx = 0; idx < k; idx++) {
      const tau = this.tauAt(idx);
      if (isZeroScalar(dtype, tau)) continue;
      for (let col = 0; col < X.cols; col++) {
        let s = X.get(idx, col);
        for (let r = idx + 1; r < m; r++) {
          s = addScalar(
            dtype,
            s,
            mulScalar(dtype, conjValue(dtype, data.get(r, idx)), X.get(r, col))
          );
        }
        const w = mulScalar(dtype, tau, s);
        X.set(idx, col, subScalar(dtype, X.get(idx, col), w));
        for (let r = idx + 1; r < m; r++) {
          X.set(r, col, subScalar(dtype, X.get(r, col), mulScalar(dtype, w, data.get(r, idx))));
        }
      }
    }
    const Y = allocateMatrix("col", n, X.cols, dtype, this.owner);
    for (let j = 0; j < X.cols; j++) {
      for (let i = 0; i < n; i++) Y.set(i, j, X.get(i, j));
    }
    const yref = Y._denseInfo().ref;
    const rref = {
      data: data.data,
      offset: data.offset,
      rows: n,
      cols: n,
      ld: data.ld,
      layout: data.layout
    };
    this.owner._abi.trsm(dtype, ws, rref, true, 0, false, yref, scalarOne(dtype), true, threads);
    const out = allocateMatrix("col", n, X.cols, dtype, this.owner);
    for (let j = 0; j < X.cols; j++) {
      for (let i = 0; i < n; i++) {
        if (this._pivoted) out.set(this._p[i], j, Y.get(i, j));
        else out.set(i, j, Y.get(i, j));
      }
    }
    if (rhsIsVector) return matrixAsVector(out, this.owner);
    return out;
  }
  det() {
    const m = this._m;
    const n = this._n;
    if (m !== n) throw new DimensionMismatch("det requires a square QR factor");
    let d = scalarOne(this.dtype);
    for (let i = 0; i < n; i++) d = mulScalar(this.dtype, d, this._data.get(i, i));
    let neg = false;
    for (let i = 0; i < n; i++) if (!isZeroScalar(this.dtype, this.tauAt(i))) neg = !neg;
    if (this._pivoted && permParity(this._p, n) % 2 !== 0) neg = !neg;
    if (neg) d = negScalar(this.dtype, d);
    return d;
  }
  logabsdet() {
    const m = this._m;
    const n = this._n;
    if (m !== n) throw new DimensionMismatch("logabsdet requires a square QR factor");
    let logabs = 0;
    let neg = false;
    for (let i = 0; i < n; i++) {
      const v = this._data.get(i, i);
      logabs += Math.log(absScalar(this.dtype, v));
      if (!isZeroScalar(this.dtype, this.tauAt(i))) neg = !neg;
    }
    if (this._pivoted && permParity(this._p, n) % 2 !== 0) neg = !neg;
    let sign = scalarOne(this.dtype);
    for (let i = 0; i < n; i++) {
      const v = this._data.get(i, i);
      const a = absScalar(this.dtype, v);
      if (a !== 0) {
        const z = toComplex(v);
        sign = mulScalar(this.dtype, sign, unitComplex(z));
      }
    }
    if (neg) sign = negScalar(this.dtype, sign);
    return signedLogabs(this.dtype, logabs, sign);
  }
};
var LQFactor = class extends DenseFactorization {
  _qr;
  _m;
  _n;
  constructor(owner, qr, m, n) {
    super(owner, qr.dtype, qr.info, 1);
    this._qr = qr;
    this._m = m;
    this._n = n;
  }
  get rows() {
    return this._m;
  }
  get cols() {
    return this._n;
  }
  get uplo() {
    return void 0;
  }
  get qr() {
    return this._qr;
  }
  get p() {
    return this._qr.p;
  }
  get perm() {
    return this.p;
  }
  get tau() {
    return this._qr.tau;
  }
  get factors() {
    return this._qr.factors;
  }
  get L() {
    const qr = this._qr;
    const R = qr.R;
    const lrows = R.cols;
    const lcols = R.rows;
    const L = allocateMatrix("col", lrows, lcols, this.dtype, this.owner);
    const herm = isComplex(this.dtype);
    for (let j = 0; j < lcols; j++) {
      for (let i = 0; i < lrows; i++) {
        let v = R.get(j, i);
        if (herm) v = conjValue(this.dtype, v);
        L.set(i, j, v);
      }
    }
    return L;
  }
  get Q() {
    const qr = this._qr;
    const m = this._m;
    const n = this._n;
    const Qfull = qr.qMatrix(true);
    const qrows = m <= n ? m : n;
    const Q = allocateMatrix("col", qrows, n, this.dtype, this.owner);
    const herm = isComplex(this.dtype);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < qrows; i++) {
        let v = Qfull.get(j, i);
        if (herm) v = conjValue(this.dtype, v);
        Q.set(i, j, v);
      }
    }
    return Q;
  }
  reconstruct() {
    const L = this.L;
    const Q = this.Q;
    return this.owner.mul(L, Q);
  }
  solve(rhs, opts = {}) {
    checkOptions(opts, FACTOR_SOLVE_KEYS, "solve");
    opts = opts ?? {};
    const m = this._m;
    const n = this._n;
    if (m > n) throw new DimensionMismatch(`LQ solve requires rows <= columns, got ${m}\xD7${n}`);
    const rhsIsVector = this.owner._looksLikeVector(rhs);
    const threads = this.owner._resolveThreads(opts.threads ?? this.threads);
    const ws = this.owner._workspaceHandle(this.dtype, threads, opts.ws);
    let B;
    if (rhsIsVector) {
      const v = this.owner._toVector(rhs, this.dtype);
      if (v.length !== m) throw new DimensionMismatch(`LQ solve: rhs length ${v.length} != ${m}`);
      B = vectorAsColumnMatrix(v, this.owner, this.dtype);
    } else {
      const M = this.owner._toMatrix(rhs, this.dtype);
      if (M.rows !== m) throw new DimensionMismatch(`LQ solve: rhs rows ${M.rows} != ${m}`);
      B = allocateMatrix("col", m, M.cols, this.dtype, this.owner);
      copyLogicalInto(M, B);
    }
    const L = this.L;
    const L11 = this.mulSquare(L);
    const Y = allocateMatrix("col", m, B.cols, this.dtype, this.owner);
    copyLogicalInto(B, Y);
    const yref = Y._denseInfo().ref;
    const lref = L._denseInfo().ref;
    this.owner._abi.trsm(
      this.dtype,
      ws,
      lref,
      false,
      0,
      false,
      yref,
      scalarOne(this.dtype),
      true,
      threads
    );
    const qr = this._qr;
    const qrData = qr.factors;
    const k = Math.min(qr.rows, qr.cols);
    const Z = allocateMatrix("col", n, B.cols, this.dtype, this.owner);
    for (let j = 0; j < B.cols; j++) {
      for (let i = 0; i < m; i++) Z.set(i, j, Y.get(i, j));
    }
    const dtype = this.dtype;
    const tau = qr.tau;
    for (let idx = k - 1; idx >= 0; idx--) {
      const t = tau[idx];
      if (isZeroScalar(dtype, t)) continue;
      for (let col = 0; col < Z.cols; col++) {
        let s = Z.get(idx, col);
        for (let r = idx + 1; r < n; r++) {
          s = addScalar(
            dtype,
            s,
            mulScalar(dtype, conjValue(dtype, qrData.get(r, idx)), Z.get(r, col))
          );
        }
        const w = mulScalar(dtype, t, s);
        Z.set(idx, col, subScalar(dtype, Z.get(idx, col), w));
        for (let r = idx + 1; r < n; r++) {
          Z.set(r, col, subScalar(dtype, Z.get(r, col), mulScalar(dtype, w, qrData.get(r, idx))));
        }
      }
    }
    if (rhsIsVector) return matrixAsVector(Z, this.owner);
    return Z;
  }
  mulSquare(L) {
    if (L.rows === L.cols) return L;
    const M = allocateMatrix("col", this._m, this._m, this.dtype, this.owner);
    for (let i = 0; i < this._m; i++) {
      for (let j = 0; j < this._m; j++) M.set(i, j, L.get(i, j));
    }
    return M;
  }
  det() {
    if (this._m !== this._n) throw new DimensionMismatch("det requires a square LQ factor");
    const L = this.L;
    let d = scalarOne(this.dtype);
    for (let i = 0; i < this._n; i++) d = mulScalar(this.dtype, d, L.get(i, i));
    let neg = false;
    for (const t of this._qr.tau) if (!isZeroScalar(this.dtype, t)) neg = !neg;
    if (neg) d = negScalar(this.dtype, d);
    return d;
  }
  logabsdet() {
    if (this._m !== this._n) throw new DimensionMismatch("logabsdet requires a square LQ factor");
    const L = this.L;
    let logabs = 0;
    let sign = scalarOne(this.dtype);
    for (let i = 0; i < this._n; i++) {
      const v = L.get(i, i);
      const a = absScalar(this.dtype, v);
      logabs += Math.log(a);
      if (a !== 0) {
        const z = toComplex(v);
        sign = mulScalar(this.dtype, sign, unitComplex(z));
      }
    }
    let neg = false;
    for (const t of this._qr.tau) if (!isZeroScalar(this.dtype, t)) neg = !neg;
    if (neg) sign = negScalar(this.dtype, sign);
    return signedLogabs(this.dtype, logabs, sign);
  }
};
function complexDtypeOf(tag) {
  return tag === "f32" ? "c32" : tag === "f64" ? "c64" : tag;
}
var EigenFactor = class {
  dtype;
  info;
  hermitian;
  owner;
  _values;
  _vectors;
  _n;
  constructor(owner, dtype, values, vectors, hermitian, n, info) {
    this.owner = owner;
    this.dtype = dtype;
    this._values = values;
    this._vectors = vectors;
    this.hermitian = hermitian;
    this._n = n;
    this.info = info;
  }
  get rows() {
    return this._n;
  }
  get cols() {
    return this._n;
  }
  get issuccess() {
    return this.info === 0;
  }
  /** Eigenvalues: real numbers (Hermitian) or `Complex` values (general). */
  get values() {
    const out = [];
    if (this.hermitian) {
      for (let i = 0; i < this._n; i++) out.push(this._values[i]);
    } else {
      const ctag = complexDtypeOf(this.dtype);
      for (let i = 0; i < this._n; i++) out.push(readScalarAt(this._values, 2 * i, ctag));
    }
    return out;
  }
  /** Eigenvectors as columns (complex for the general solver). */
  get vectors() {
    if (!this._vectors) throw new InvalidArgument("eigen: eigenvectors were not computed");
    return this._vectors;
  }
  /** `[values, vectors]`, for destructuring. */
  [Symbol.iterator]() {
    return [this.values, this.vectors][Symbol.iterator]();
  }
  /** Rebuild `A` (`V diag(values) V^H`, or `V diag(values) V^-1` for general factors). */
  reconstruct() {
    const V = this.vectors;
    const tag = V.dtype;
    const n = this._n;
    const values = this.values;
    const VD = allocateMatrix("col", n, n, tag, this.owner);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) VD.set(i, j, mulScalar(tag, V.get(i, j), values[j]));
    }
    if (this.hermitian) return this.owner.gemm(VD, V.adjoint());
    return this.owner.rdiv(VD, V);
  }
};
var SVDFactor = class {
  dtype;
  info;
  full;
  owner;
  _U;
  _S;
  _Vt;
  _m;
  _n;
  constructor(owner, dtype, U, S, Vt, full, m, n, info) {
    this.owner = owner;
    this.dtype = dtype;
    this._U = U;
    this._S = S;
    this._Vt = Vt;
    this.full = full;
    this._m = m;
    this._n = n;
    this.info = info;
  }
  get rows() {
    return this._m;
  }
  get cols() {
    return this._n;
  }
  get issuccess() {
    return this.info === 0;
  }
  need(x) {
    if (!x) throw new InvalidArgument("svd: singular vectors were not computed");
    return x;
  }
  /** Left singular vectors. */
  get U() {
    return this.need(this._U);
  }
  /** Singular values, descending. */
  get S() {
    return Array.from(this._S);
  }
  /** Adjoint of the right singular vectors. */
  get Vt() {
    return this.need(this._Vt);
  }
  /** Right singular vectors (`Vt` adjoint). */
  get V() {
    const Vt = this.Vt;
    const V = allocateMatrix("col", Vt.cols, Vt.rows, this.dtype, this.owner);
    for (let i = 0; i < Vt.rows; i++) {
      for (let j = 0; j < Vt.cols; j++) V.set(j, i, conjValue(this.dtype, Vt.get(i, j)));
    }
    return V;
  }
  /** `[U, S, Vt]`, for destructuring. */
  [Symbol.iterator]() {
    return [this.U, this.S, this.Vt][Symbol.iterator]();
  }
  /** Rebuild `A = U[:, 1:k] * diag(S) * Vt[1:k, :]`. */
  reconstruct() {
    const U = this.U;
    const Vt = this.Vt;
    const k = this._S.length;
    const US = allocateMatrix("col", this._m, k, this.dtype, this.owner);
    const Vk = allocateMatrix("col", k, this._n, this.dtype, this.owner);
    for (let j = 0; j < k; j++) {
      for (let i = 0; i < this._m; i++)
        US.set(i, j, mulScalar(this.dtype, U.get(i, j), this._S[j]));
      for (let c = 0; c < this._n; c++) Vk.set(j, c, Vt.get(j, c));
    }
    return this.owner.gemm(US, Vk);
  }
};
var Jabr = class {
  _abi;
  target;
  libraryPath;
  BLAS;
  numpy;
  np;
  LinearAlgebra;
  Workspace;
  _defaultThreads;
  _workspaces = /* @__PURE__ */ new Map();
  _sparseFactors = /* @__PURE__ */ new Set();
  _closed = false;
  constructor(runtime, options = {}) {
    this._abi = new ABI(runtime);
    this.target = runtime.target;
    this.libraryPath = runtime.libraryPath;
    const t = options.threads ?? 1;
    if (!Number.isInteger(t) || t < 1) throw new RangeError("threads must be a positive integer");
    this._defaultThreads = t;
    this.BLAS = createBLAS(this);
    this._bindMethods();
    const owner = this;
    this.Workspace = class extends Workspace {
      constructor(dtype, maxThreads = 1) {
        super(owner, dtype, maxThreads);
      }
    };
    this.numpy = createNumpy(this);
    this.np = this.numpy;
    this.LinearAlgebra = this._makeLinearAlgebra();
  }
  _makeLinearAlgebra() {
    return {
      mul: this.mul,
      mulInto: this.mulInto,
      lmul: this.lmul,
      lmulInto: this.lmulInto,
      rmul: this.rmul,
      rmulInto: this.rmulInto,
      ldiv: this.ldiv,
      ldivInto: this.ldivInto,
      solve: this.solve,
      solveInto: this.solveInto,
      rdiv: this.rdiv,
      rdivInto: this.rdivInto,
      dot: this.dot,
      norm: this.norm,
      normalize: this.normalize,
      inv: this.inv,
      det: this.det,
      logdet: this.logdet,
      logabsdet: this.logabsdet,
      tr: this.tr,
      diag: this.diag,
      diagm: this.diagm,
      triu: this.triu,
      tril: this.tril,
      issymmetric: this.issymmetric,
      ishermitian: this.ishermitian,
      istriu: this.istriu,
      istril: this.istril,
      isdiag: this.isdiag,
      isposdef: this.isposdef,
      sparse: this.sparse,
      sparseMatrix: this.sparseMatrix,
      sparseCholesky: this.sparseCholesky,
      sparseLdlt: this.sparseLdlt,
      sparseLDLT: this.sparseLDLT,
      sparseLU: this.sparseLU,
      sparseLu: this.sparseLu,
      sparseQR: this.sparseQR,
      sparseQr: this.sparseQr,
      cholesky: this.cholesky,
      ldlt: this.ldlt,
      bunchkaufman: this.bunchkaufman,
      lu: this.lu,
      qr: this.qr,
      lq: this.lq,
      eigen: this.eigen,
      eigvals: this.eigvals,
      svd: this.svd,
      svdvals: this.svdvals,
      factorize: this.factorize,
      issuccess: this.issuccess,
      gemm: this.gemm,
      gemmInto: this.gemmInto,
      gemmt: this.gemmt,
      gemmtInto: this.gemmtInto,
      syrk: this.syrk,
      syrkInto: this.syrkInto,
      syr2k: this.syr2k,
      syr2kInto: this.syr2kInto,
      herk: this.herk,
      herkInto: this.herkInto,
      her2k: this.her2k,
      her2kInto: this.her2kInto,
      symm: this.symm,
      symmInto: this.symmInto,
      hemm: this.hemm,
      hemmInto: this.hemmInto,
      trmm: this.trmm,
      trmmInto: this.trmmInto,
      trsm: this.trsm,
      trsmInto: this.trsmInto,
      rankUpdate: this.rankUpdate,
      transpose: this.transpose,
      adjoint: this.adjoint,
      conj: this.conj,
      lower: this.lower,
      upper: this.upper,
      symmetric: this.symmetric,
      hermitian: this.hermitian,
      BLAS: this.BLAS
    };
  }
  _bindMethods() {
    const names = [
      "rowMajor",
      "colMajor",
      "matrix",
      "zeros",
      "ones",
      "eye",
      "vector",
      "array",
      "asarray",
      "matmul",
      "dot",
      "vdot",
      "outer",
      "norm",
      "inv",
      "tr",
      "diag",
      "diagm",
      "triu",
      "tril",
      "issymmetric",
      "ishermitian",
      "istriu",
      "istril",
      "isdiag",
      "isposdef",
      "normalize",
      "slogdet",
      "solve_triangular",
      "transpose",
      "adjoint",
      "conj",
      "lower",
      "upper",
      "unitlower",
      "unitupper",
      "symmetric",
      "hermitian",
      "packedSymmetric",
      "packedHermitian",
      "packedTriangular",
      "mul",
      "mulInto",
      "lmul",
      "rmul",
      "ldiv",
      "ldivInto",
      "rdiv",
      "rdivInto",
      "solve",
      "gemm",
      "gemmInto",
      "gemmt",
      "gemmtInto",
      "syrk",
      "syrkInto",
      "syr2k",
      "syr2kInto",
      "herk",
      "herkInto",
      "her2k",
      "her2kInto",
      "symm",
      "symmInto",
      "hemm",
      "hemmInto",
      "trmm",
      "trmmInto",
      "trsm",
      "trsmInto",
      "rankUpdate",
      "sparse",
      "sparseMatrix",
      "sparseCholesky",
      "sparseLdlt",
      "sparseLDLT",
      "sparseLU",
      "sparseLu",
      "sparseQR",
      "sparseQr",
      "cholesky",
      "ldlt",
      "bunchkaufman",
      "lu",
      "qr",
      "lq",
      "eigen",
      "eigvals",
      "svd",
      "svdvals",
      "factorize",
      "det",
      "logabsdet",
      "logdet",
      "issuccess",
      "get_num_threads",
      "set_num_threads"
    ];
    for (const name of names) {
      const fn = this[name];
      if (typeof fn === "function") this[name] = fn.bind(this);
    }
  }
  get version() {
    return this._abi.version;
  }
  /** True when this instance runs the standalone WASI WebAssembly module. */
  get isWasi() {
    return this._abi.runtime.isWasm;
  }
  /** True when this instance runs the native libjabr C ABI (regular host build). */
  get isNative() {
    return !this._abi.runtime.isWasm;
  }
  get hasTypes() {
    return ["f32", "f64", "c32", "c64"].filter((t) => this._abi.hasType(t));
  }
  hasType(tag) {
    return this._abi.hasType(tag);
  }
  get_num_threads() {
    return this._defaultThreads;
  }
  set_num_threads(n) {
    if (!Number.isInteger(n) || n < 1)
      throw new RangeError("thread count must be a positive integer");
    this._defaultThreads = n;
  }
  _resolveThreads(threads) {
    const t = threads ?? this._defaultThreads;
    if (!Number.isInteger(t) || t < 1)
      throw new InvalidThreadCount(`invalid thread count ${String(t)}`);
    return t;
  }
  _workspaceHandle(tag, threads, ws) {
    if (ws instanceof Workspace) {
      if (ws.closed) throw new InvalidArgument("workspace is closed");
      if (ws.dtype !== tag)
        throw new InvalidArgument(`workspace dtype ${ws.dtype} does not match ${tag}`);
      if (threads > ws.maxThreads)
        throw new InvalidThreadCount(
          `workspace max_threads ${ws.maxThreads} < requested ${threads}`
        );
      return ws._handle();
    }
    if (ws && typeof ws === "object" && "dtype" in ws && "maxThreads" in ws && "_handle" in ws) {
      if (ws.closed) throw new InvalidArgument("workspace is closed");
      if (ws.dtype !== tag)
        throw new InvalidArgument(`workspace dtype ${ws.dtype} does not match ${tag}`);
      if (threads > ws.maxThreads)
        throw new InvalidThreadCount(
          `workspace max_threads ${ws.maxThreads} < requested ${threads}`
        );
      return ws._handle();
    }
    if (ws !== void 0 && ws !== null) {
      return ws;
    }
    if (!this._abi.hasType(tag)) {
      throw new InvalidArgument(
        `libjabr was not compiled with scalar type ${tag}; build with -Dtypes=f32,f64,c32,c64 or all`
      );
    }
    const entry = this._workspaces.get(tag);
    if (!entry || entry.maxThreads < threads) {
      if (entry) {
        try {
          this._abi.workspaceDestroy(tag, entry.handle);
        } catch {
        }
      }
      const handle = this._abi.workspaceCreate(tag, Math.max(threads, 1));
      this._workspaces.set(tag, { handle, maxThreads: Math.max(threads, 1) });
      return handle;
    }
    return entry.handle;
  }
  _requireType(tag) {
    if (!this._abi.hasType(tag)) {
      throw new InvalidArgument(
        `libjabr was not compiled with scalar type ${tag}. ` + (this.target === "frontend" ? "Rebuild jabr.wasm with `jabr-build --types all --force` (or `zig build wasi -Dtypes=all`)." : "Rebuild libjabr with `jabr-build --types all --force` (or `zig build lib -Dtypes=all`).")
      );
    }
  }
  _registerSparseFactor(factor) {
    this._sparseFactors.add(factor);
  }
  _unregisterSparseFactor(factor) {
    this._sparseFactors.delete(factor);
  }
  // ------------------------------------------------------------------------
  // Constructors
  // ------------------------------------------------------------------------
  rowMajor(...args) {
    const m = this._createDense(0, args);
    return m;
  }
  colMajor(...args) {
    const m = this._createDense(1, args);
    return m;
  }
  _createDense(layout, args) {
    let m;
    if (layout === 0) {
      m = new RowMajorMatrix(...args);
    } else {
      m = new ColMajorMatrix(...args);
    }
    m._jabr = this;
    this._requireType(m.dtype);
    return m;
  }
  matrix(source, options = {}) {
    checkOptions(options, ["dtype", "ld", "data", "offset", "layout", "copy", "cols"], "matrix");
    if (source !== void 0 && typeof source !== "number" && options?.cols !== void 0)
      throw new InvalidArgument("matrix: the cols option only applies to matrix(rows, { cols })");
    options = options ?? {};
    const layout = layoutCode(options.layout);
    if (source === void 0)
      throw new InvalidArgument("matrix(source, options) requires a source");
    if (typeof source === "number" && typeof options === "object" && "cols" in options) {
      const { cols, ...rest } = options;
      return this._createDense(layout, [source, cols, rest]);
    }
    if (source instanceof JabrMatrix || isMatrixLike(source)) {
      checkOptions(options, ["dtype", "layout", "copy"], "matrix(matrix)");
      if (options.copy === false)
        throw new InvalidArgument(
          "matrix(matrix, { copy: false }): converting a matrix always copies; use the matrix itself"
        );
      const out = allocateMatrix(
        layout,
        source.rows,
        source.cols,
        options.dtype ?? source.dtype,
        this
      );
      for (let i = 0; i < source.rows; i++) {
        for (let j = 0; j < source.cols; j++) out.set(i, j, source.get(i, j));
      }
      return out;
    }
    if (source && typeof source === "object" && !Array.isArray(source) && !ArrayBuffer.isView(source) && "data" in source && "rows" in source && "cols" in source) {
      const d = source;
      const o = { ...options };
      for (const key of ["ld", "dtype", "offset"]) {
        if (d[key] === void 0) continue;
        if (o[key] !== void 0 && o[key] !== d[key])
          throw new InvalidArgument(
            `matrix: option ${key}=${String(o[key])} contradicts the descriptor's ${key}=${String(d[key])}`
          );
        o[key] = d[key];
      }
      let descLayout = layout;
      if (d.layout !== void 0) {
        descLayout = descriptorLayout(d.layout);
        if (options.layout !== void 0 && layout !== descLayout)
          throw new InvalidArgument(
            `matrix: option layout=${String(options.layout)} contradicts the descriptor's layout=${String(d.layout)}`
          );
      }
      delete o.layout;
      return this._createDense(descLayout, [d.data, d.rows, d.cols, o]);
    }
    return this._createDense(layout, [source, options]);
  }
  zeros(rows, cols, options = {}) {
    checkOptions(options, ["dtype", "layout"], "zeros");
    options = options ?? {};
    const layout = layoutCode(options.layout);
    return this._createDense(layout, [rows, cols, options]);
  }
  ones(rows, cols, options = {}) {
    const m = this.zeros(rows, cols, options);
    const one = scalarOne(m.dtype);
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) m.set(i, j, one);
    return m;
  }
  eye(n, options = {}) {
    const m = this.zeros(n, n, options);
    const one = scalarOne(m.dtype);
    for (let i = 0; i < n; i++) m.set(i, i, one);
    return m;
  }
  identity(n, options = {}) {
    return this.eye(n, options);
  }
  vector(values, options = {}) {
    checkOptions(options, ["dtype", "offset", "inc"], "vector");
    options = options ?? {};
    const v = typeof values === "number" ? new JabrVector(values, options) : new JabrVector(values, options);
    v._jabr = this;
    this._requireType(v.dtype);
    return v;
  }
  // ------------------------------------------------------------------------
  // Views
  // ------------------------------------------------------------------------
  transpose(A) {
    return A.transpose();
  }
  adjoint(A) {
    return A.adjoint();
  }
  conj(A) {
    return A.conj();
  }
  lower(A) {
    return A.lower();
  }
  upper(A) {
    return A.upper();
  }
  unitlower(A) {
    return A.unitlower();
  }
  unitupper(A) {
    return A.unitupper();
  }
  symmetric(A, uplo = "U") {
    return A.symmetric(uplo);
  }
  hermitian(A, uplo = "U") {
    return A.hermitian(uplo);
  }
  // NumPy-style creation aliases (high-level; see jabr.numpy for the full namespace).
  array(source, options = {}) {
    return this.numpy.array(source, options);
  }
  asarray(source, options = {}) {
    return this.numpy.asarray(source, options);
  }
  matmul(a, b, outOrOpts) {
    return this.numpy.matmul(a, b, outOrOpts);
  }
  vdot(a, b, out) {
    return this.numpy.vdot(a, b, out);
  }
  outer(a, b, out) {
    return this.numpy.outer(a, b, out);
  }
  slogdet(a, opts = {}) {
    return this.numpy.linalg.slogdet(a, opts);
  }
  solve_triangular(a, b, opts = {}) {
    return this.numpy.linalg.solve_triangular(a, b, opts);
  }
  // Julia LinearAlgebra-style helpers -------------------------------------
  /** Conjugating inner product (Julia `LinearAlgebra.dot`). */
  dot(a, b) {
    const av = isJabrVector(a) || this._looksLikeVector(a);
    const bv = isJabrVector(b) || this._looksLikeVector(b);
    if (av && bv) {
      const x = this._toVector(a, void 0);
      const y = this._toVector(b, void 0);
      if (x.length !== y.length)
        throw new DimensionMismatch(`dot: lengths ${x.length} and ${y.length} differ`);
      const tag2 = promoteDtype(x.dtype, y.dtype);
      const xx = x.dtype === tag2 ? x : copyAsDtypeVector(x, tag2, this);
      const yy = y.dtype === tag2 ? y : copyAsDtypeVector(y, tag2, this);
      return this.BLAS.dot(xx, yy);
    }
    const Am = this._toMatrix(a, void 0);
    const Bm = this._toMatrix(b, void 0);
    if (Am.rows !== Bm.rows || Am.cols !== Bm.cols) {
      throw new DimensionMismatch(
        `dot: shapes (${Am.rows},${Am.cols}) and (${Bm.rows},${Bm.cols}) differ`
      );
    }
    const tag = promoteDtype(Am.dtype, Bm.dtype);
    let sum = isComplex(tag) ? { re: 0, im: 0 } : 0;
    for (let i = 0; i < Am.rows; i++) {
      for (let j = 0; j < Am.cols; j++) {
        let xv = Am.get(i, j);
        let yv = Bm.get(i, j);
        if (Am.dtype !== tag) xv = isComplex(tag) ? { re: toComplex(xv).re, im: 0 } : xv;
        if (Bm.dtype !== tag) yv = isComplex(tag) ? { re: toComplex(yv).re, im: 0 } : yv;
        if (isComplex(tag)) xv = conjValue(tag, xv);
        sum = addScalar(tag, sum, mulScalar(tag, xv, yv));
      }
    }
    return sum;
  }
  norm(x, ordOrOpts = null, axis = null, keepdims = false) {
    if (ordOrOpts && typeof ordOrOpts === "object" && !Array.isArray(ordOrOpts)) {
      const o = ordOrOpts;
      checkOptions(o, ["ord", "axis", "keepdims"], "norm");
      const kd = boolOpt(o.keepdims, false, "norm: keepdims");
      return computeNorm(this, x, o.ord ?? null, o.axis ?? null, kd);
    }
    return computeNorm(this, x, ordOrOpts, axis, boolOpt(keepdims, false, "norm: keepdims"));
  }
  normalize(x, ord = null) {
    const n = this.norm(x, ord);
    if (n === 0) throw new InvalidArgument("normalize: zero norm");
    if (isJabrVector(x) || this._looksLikeVector(x)) {
      const v = this._toVector(x, void 0);
      const out2 = allocateVector(v.length, v.dtype, this);
      const inv2 = 1 / n;
      for (let i = 0; i < v.length; i++) out2.set(i, mulScalar(v.dtype, v.get(i), inv2));
      return out2;
    }
    const M = isMatrixLike(x) ? x : this._toMatrix(x, void 0);
    const out = allocateMatrix(M.layout, M.rows, M.cols, M.dtype, this);
    const inv = 1 / n;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) out.set(i, j, mulScalar(M.dtype, M.get(i, j), inv));
    }
    return out;
  }
  inv(A, opts = {}) {
    checkOptions(opts, ["threads", "ws", "check"], "inv");
    opts = opts ?? {};
    if (!isMatrixLike(A)) A = this._toMatrix(A, void 0);
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`inv requires a square matrix, got ${A.rows}\xD7${A.cols}`);
    const tag = A.dtype;
    const I = allocateMatrix(A.layout, A.rows, A.cols, tag, this);
    const one = isComplex(tag) ? { re: 1, im: 0 } : 1;
    for (let i = 0; i < A.rows; i++) I.set(i, i, one);
    const F = this.lu(A, opts);
    const sol = F.solve(I, { threads: opts.threads, ws: opts.ws });
    const out = allocateMatrix(A.layout, A.rows, A.cols, tag, this);
    for (let i = 0; i < A.rows; i++) for (let j = 0; j < A.cols; j++) out.set(i, j, sol.get(i, j));
    return out;
  }
  tr(A, k = 0) {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    const start = Math.max(0, -k);
    const end = Math.min(M.rows, M.cols - k);
    let sum = isComplex(M.dtype) ? { re: 0, im: 0 } : 0;
    for (let i = start; i < end; i++) sum = addScalar(M.dtype, sum, M.get(i, i + k));
    return sum;
  }
  diag(a, k = 0) {
    if (isJabrVector(a) || this._looksLikeVector(a)) {
      const v2 = this._toVector(a, void 0);
      const n = v2.length + Math.abs(k);
      const out = allocateMatrix(0, n, n, v2.dtype, this);
      for (let i = 0; i < v2.length; i++) {
        if (k >= 0) out.set(i, i + k, v2.get(i));
        else out.set(i - k, i, v2.get(i));
      }
      return out;
    }
    const M = isMatrixLike(a) ? a : this._toMatrix(a, void 0);
    const start = Math.max(0, -k);
    const end = Math.min(M.rows, M.cols - k);
    const len = Math.max(0, end - start);
    const v = allocateVector(len, M.dtype, this);
    for (let i = 0; i < len; i++) v.set(i, M.get(start + i, start + i + k));
    return v;
  }
  diagm(v, k = 0) {
    const d = this.diag(v, k);
    if (!isMatrixLike(d)) throw new InvalidArgument("diagm expects a vector");
    return d;
  }
  triu(A, k = 0) {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    const out = allocateMatrix(M.layout, M.rows, M.cols, M.dtype, this);
    const zero = isComplex(M.dtype) ? { re: 0, im: 0 } : 0;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) out.set(i, j, j - i >= k ? M.get(i, j) : zero);
    }
    return out;
  }
  tril(A, k = 0) {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    const out = allocateMatrix(M.layout, M.rows, M.cols, M.dtype, this);
    const zero = isComplex(M.dtype) ? { re: 0, im: 0 } : 0;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) out.set(i, j, j - i <= k ? M.get(i, j) : zero);
    }
    return out;
  }
  _scalarEq(tag, a, b) {
    if (isComplex(tag)) {
      const x = toComplex(a);
      const y = toComplex(b);
      return x.re === y.re && x.im === y.im;
    }
    return Number(a) === Number(b);
  }
  issymmetric(A) {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    if (M.rows !== M.cols) return false;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < i; j++) {
        if (!this._scalarEq(M.dtype, M.get(i, j), M.get(j, i))) return false;
      }
      const d = toComplex(M.get(i, i));
      if (Number.isNaN(d.re) || Number.isNaN(d.im)) return false;
    }
    return true;
  }
  ishermitian(A) {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    if (M.rows !== M.cols) return false;
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < i; j++) {
        const v = M.get(j, i);
        const conj = isComplex(M.dtype) ? conjValue(M.dtype, v) : v;
        if (!this._scalarEq(M.dtype, M.get(i, j), conj)) return false;
      }
      const d = toComplex(M.get(i, i));
      if (Number.isNaN(d.re) || Number.isNaN(d.im)) return false;
      if (isComplex(M.dtype) && d.im !== 0) return false;
    }
    return true;
  }
  istriu(A, k = 0) {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) {
        if (j - i < k && !isZeroScalar(M.dtype, M.get(i, j))) return false;
      }
    }
    return true;
  }
  istril(A, k = 0) {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) {
        if (j - i > k && !isZeroScalar(M.dtype, M.get(i, j))) return false;
      }
    }
    return true;
  }
  isdiag(A) {
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    for (let i = 0; i < M.rows; i++) {
      for (let j = 0; j < M.cols; j++) {
        if (i !== j && !isZeroScalar(M.dtype, M.get(i, j))) return false;
      }
    }
    return true;
  }
  isposdef(A, opts = {}) {
    checkOptions(opts, ["threads", "ws", "uplo", "upper"], "isposdef");
    opts = opts ?? {};
    const M = isMatrixLike(A) ? A : this._toMatrix(A, void 0);
    if (M.rows !== M.cols) return false;
    const kind = M._kind();
    const structured = M instanceof SymmetricView || kind === "sym" || kind === "packed-sym" || kind === "packed-herm";
    if (!structured && !this.ishermitian(M)) return false;
    if (isComplex(M.dtype) && !symmetrySource(M, uploOption(opts, "isposdef")).herm) return false;
    try {
      this.cholesky(M, { ...opts, check: true });
      return true;
    } catch (err) {
      if (err instanceof PosDefError) return false;
      throw err;
    }
  }
  /**
   * Explicitly canonicalize CSC arrays (`rows, cols, colptr, rowval, values[,
   * options]`): sorts each column's rows and sums duplicates into a new matrix.
   */
  canonicalizeCSC(rows, cols, colptr, rowval, values, options = {}) {
    const s = SparseMatrixCSC.canonicalize(rows, cols, colptr, rowval, values, options);
    s._jabr = this;
    return s;
  }
  /**
   * Build a canonical 0-based CSC sparse matrix from explicit CSC arrays
   * (`jabr.sparse(rows, cols, colptr, rowval, values[, options])` or the
   * Julia-style `(colptr, rowval, values, rows, cols[, options])`), an object
   * `{ rows, cols, colptr, rowval, values }`, a dense matrix, or a nested array.
   */
  sparse(...args) {
    let s;
    const first = args[0];
    if (typeof first === "number") {
      s = new SparseMatrixCSC(first, args[1], args[2], args[3], args[4], args[5]);
    } else if (args.length >= 5 && first !== null && typeof first === "object" && (Array.isArray(first) || ArrayBuffer.isView(first)) && typeof args[3] === "number" && typeof args[4] === "number") {
      s = new SparseMatrixCSC(first, args[1], args[2], args[3], args[4], args[5]);
    } else if (first instanceof SparseMatrixCSC) {
      const opts = args[1];
      if (opts && typeof opts === "object" && Object.keys(opts).length > 0) {
        s = new SparseMatrixCSC({
          rows: first.rows,
          cols: first.cols,
          colptr: first.colptr,
          rowval: first.rowval,
          values: first.values,
          dtype: first.dtype,
          ...opts
        });
      } else {
        s = first;
      }
    } else if (isMatrixLike(first) || Array.isArray(first) || ArrayBuffer.isView(first)) {
      s = SparseMatrixCSC.fromDense(first, args[1] ?? {});
    } else if (first && typeof first === "object") {
      s = new SparseMatrixCSC({ ...first, ...args[1] ?? {} });
    } else {
      s = new SparseMatrixCSC(first, args[1], args[2], args[3], args[4], args[5]);
    }
    s._jabr = this;
    this._requireType(s.dtype);
    return s;
  }
  sparseMatrix(...args) {
    return this.sparse(...args);
  }
  // Packed constructors are wired in packed.ts through the owner interface.
  packedSymmetric(source, options = {}) {
    const p = new PackedSymmetric(source, options);
    p._jabr = this;
    this._requireType(p.dtype);
    return p;
  }
  packedHermitian(source, options = {}) {
    const p = new PackedHermitian(source, options);
    p._jabr = this;
    this._requireType(p.dtype);
    return p;
  }
  packedTriangular(source, options = {}) {
    const p = new PackedTriangular(source, options);
    p._jabr = this;
    this._requireType(p.dtype);
    return p;
  }
  // ------------------------------------------------------------------------
  // Operand conversion and resolution
  // ------------------------------------------------------------------------
  _looksLikeVector(x) {
    if (isJabrVector(x)) return true;
    if (Array.isArray(x)) {
      if (x.length === 0) return true;
      const first = x[0];
      if (typeof first === "number") return true;
      if (first && typeof first === "object" && !Array.isArray(first)) {
        const o = first;
        return "re" in o && "im" in o;
      }
      return false;
    }
    if (x instanceof Float32Array || x instanceof Float64Array) return true;
    return false;
  }
  _toVector(x, dtype) {
    if (isJabrVector(x)) {
      if (!dtype || x.dtype === dtype) return x;
      return copyAsDtypeVector(x, dtype, this);
    }
    const tag = dtype ?? (x instanceof Float32Array ? "f32" : Array.isArray(x) && x.some((v2) => isComplexValue(v2)) ? "c64" : "f64");
    this._requireType(tag);
    const v = new JabrVector(x, { dtype: tag });
    v._jabr = this;
    return v;
  }
  _toMatrix(x, dtype) {
    if (isMatrixLike(x)) {
      if (!dtype || x.dtype === dtype) {
        if (x instanceof JabrMatrix) return x;
        return materializeMatrixLike(x);
      }
      return copyAsDtypeMatrix(x, dtype, this);
    }
    if (isJabrVector(x)) {
      const v = dtype && x.dtype !== dtype ? copyAsDtypeVector(x, dtype, this) : x;
      const col = allocateMatrix(1, v.length, 1, v.dtype, this);
      for (let i = 0; i < v.length; i++) col.set(i, 0, v.get(i));
      return col;
    }
    if (Array.isArray(x)) {
      if (x.length > 0 && !Array.isArray(x[0]) && !(x[0] && typeof x[0] === "object" && "rows" in x[0])) {
        const v = this._toVector(x, dtype);
        return vectorAsColumnMatrix(v, this, dtype ?? v.dtype);
      }
      const m = this.matrix(x, { dtype });
      if (dtype && m.dtype !== dtype) return copyAsDtypeMatrix(m, dtype, this);
      return m;
    }
    if (x instanceof Float32Array || x instanceof Float64Array) {
      const v = this._toVector(x, dtype);
      return vectorAsColumnMatrix(v, this, dtype ?? v.dtype);
    }
    throw new InvalidArgument("expected a matrix, vector, nested array or typed array");
  }
  _resolve(op) {
    if (op._kind() === "dense") {
      const info = op._denseInfo();
      return {
        kind: "dense",
        info,
        rows: op.rows,
        cols: op.cols,
        dtype: op.dtype,
        layout: op.layout,
        original: op
      };
    }
    if (op._kind() === "tri") {
      const tri = op._resolveTri();
      return {
        kind: "tri",
        tri,
        rows: op.rows,
        cols: op.cols,
        dtype: op.dtype,
        layout: op.layout,
        original: op
      };
    }
    if (op._kind() === "sym") {
      const sym = op._resolveSym();
      return {
        kind: "sym",
        sym,
        herm: op.isHermitian ?? true,
        rows: op.rows,
        cols: op.cols,
        dtype: op.dtype,
        layout: op.layout,
        original: op
      };
    }
    if (isPacked(op)) {
      const materialized = op.toMatrix();
      const info = materialized._denseInfo();
      return {
        kind: "dense",
        info,
        rows: materialized.rows,
        cols: materialized.cols,
        dtype: materialized.dtype,
        layout: materialized.layout,
        original: materialized
      };
    }
    throw new InvalidArgument(`unsupported operand kind ${op._kind()}`);
  }
  _coerceResolved(r, dtype) {
    if (r.dtype === dtype) return r;
    const conv = copyAsDtypeMatrix(r.original, dtype, this);
    const info = conv._denseInfo();
    return {
      kind: "dense",
      info,
      rows: conv.rows,
      cols: conv.cols,
      dtype,
      layout: conv.layout,
      original: conv
    };
  }
  _resultLayout(r) {
    return r.layout;
  }
  // ------------------------------------------------------------------------
  // Matrix products and solves
  // ------------------------------------------------------------------------
  mul(A, B, opts = {}) {
    checkOptions(opts, ["alpha", "threads", "ws"], "mul");
    opts = opts ?? {};
    if (isMatrixLike(A) && this._looksLikeVector(B)) {
      return this._mulMatrixVector(A, B, opts);
    }
    if (!isMatrixLike(A)) {
      throw new InvalidArgument("mul: left operand must be a Jabr matrix or matrix view");
    }
    if (!isMatrixLike(B)) {
      throw new InvalidArgument("mul: right operand must be a Jabr matrix/view (or use a vector)");
    }
    const tag = promoteDtype(A.dtype, B.dtype);
    this._requireType(tag);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (ra.cols !== rb.rows) {
      throw new DimensionMismatch(
        `mul: dimension mismatch (${ra.rows}\xD7${ra.cols} * ${rb.rows}\xD7${rb.cols})`
      );
    }
    const alpha = opts.alpha ?? scalarOne(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const layout = this._resultLayout(ra);
    const C = allocateMatrix(layout, ra.rows, rb.cols, tag, this);
    const cref = C._denseInfo().ref;
    if (ra.kind === "dense" && rb.kind === "dense") {
      this._abi.gemm(
        tag,
        ws,
        cref,
        ra.info.ref,
        denseOpCode(ra.info),
        rb.info.ref,
        denseOpCode(rb.info),
        alpha,
        scalarZero(tag),
        threads
      );
      return C;
    }
    if (ra.kind === "sym") {
      const Bmat = rb.kind === "dense" ? rb : this._coerceResolved(
        this._resolve(materializeMatrixLike(rb.original)),
        tag
      );
      if (Bmat.kind !== "dense")
        throw new InvalidArgument("internal: expected dense right operand");
      this._abi.symm(
        tag,
        ws,
        cref,
        ra.sym.ref,
        ra.sym.upper,
        ra.herm,
        ra.sym.conjA,
        Bmat.info.ref,
        denseOpCode(Bmat.info),
        alpha,
        scalarZero(tag),
        true,
        threads
      );
      return C;
    }
    if (rb.kind === "sym") {
      const Amat = ra.kind === "dense" ? ra : this._coerceResolved(
        this._resolve(materializeMatrixLike(ra.original)),
        tag
      );
      if (Amat.kind !== "dense") throw new InvalidArgument("internal: expected dense left operand");
      this._abi.symm(
        tag,
        ws,
        cref,
        rb.sym.ref,
        rb.sym.upper,
        rb.herm,
        rb.sym.conjA,
        Amat.info.ref,
        denseOpCode(Amat.info),
        alpha,
        scalarZero(tag),
        false,
        threads
      );
      return C;
    }
    if (ra.kind === "tri") {
      const Bmat = rb.kind === "dense" ? rb : this._coerceResolved(
        this._resolve(materializeMatrixLike(rb.original)),
        tag
      );
      if (Bmat.kind !== "dense")
        throw new InvalidArgument("internal: expected dense right operand");
      copyLogicalInto(Bmat.original, C);
      this._abi.trmm(
        tag,
        ws,
        ra.tri.ref,
        ra.tri.upper,
        triOpCode(ra.tri),
        ra.tri.unit,
        cref,
        alpha,
        true,
        threads
      );
      return C;
    }
    if (rb.kind === "tri") {
      const Amat = ra.kind === "dense" ? ra : this._coerceResolved(
        this._resolve(materializeMatrixLike(ra.original)),
        tag
      );
      if (Amat.kind !== "dense") throw new InvalidArgument("internal: expected dense left operand");
      copyLogicalInto(Amat.original, C);
      this._abi.trmm(
        tag,
        ws,
        rb.tri.ref,
        rb.tri.upper,
        triOpCode(rb.tri),
        rb.tri.unit,
        cref,
        alpha,
        false,
        threads
      );
      return C;
    }
    throw new InvalidArgument("unsupported operands for mul");
  }
  _mulMatrixVector(A, B, opts = {}) {
    const v = this._looksLikeVector(B) ? this._toVector(B, void 0) : null;
    if (!v) throw new InvalidArgument("expected a vector right-hand side");
    const tag = promoteDtype(A.dtype, v.dtype);
    this._requireType(tag);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rv = v.dtype === tag ? v : copyAsDtypeVector(v, tag, this);
    if (ra.cols !== rv.length) {
      throw new DimensionMismatch(
        `mul: dimension mismatch (${ra.rows}\xD7${ra.cols} * vector length ${rv.length})`
      );
    }
    if (ra.kind !== "dense") {
      const col = allocateMatrix(1, rv.length, 1, tag, this);
      for (let i = 0; i < rv.length; i++) col.set(i, 0, rv.get(i));
      const res = this.mul(ra.original, col, opts);
      const out2 = allocateVector(ra.rows, tag, this);
      for (let i = 0; i < ra.rows; i++) out2.set(i, res.get(i, 0));
      return out2;
    }
    const alpha = opts.alpha ?? scalarOne(tag);
    const out = allocateVector(ra.rows, tag, this);
    this._abi.callStatus(
      tag,
      "gemv",
      [
        { kind: "mat", value: ra.info.ref },
        { kind: "int", value: denseOpCode(ra.info) },
        { kind: "vec", value: rv._vecRef() },
        { kind: "vec", value: out._vecRef(), dir: "inout" },
        { kind: "scalar", value: alpha, tag },
        { kind: "scalar", value: scalarZero(tag), tag }
      ],
      "i32",
      "gemv"
    );
    return out;
  }
  mulInto(C, A, B, alpha = 1, beta = 0, opts = {}) {
    checkOptions(opts, ["threads", "ws"], "mulInto");
    opts = opts ?? {};
    if (!isMatrixLike(C)) throw new InvalidArgument("mulInto: destination must be a matrix");
    if (!isMatrixLike(A) || !isMatrixLike(B))
      throw new InvalidArgument("mulInto: A and B must be matrices");
    const tag = promoteDtype(C.dtype, A.dtype, B.dtype);
    this._requireType(tag);
    if (C.dtype !== tag)
      throw new InvalidArgument(
        `mulInto: destination dtype ${C.dtype} must be the promoted dtype ${tag}`
      );
    if (C.rows !== A.rows || C.cols !== B.cols) {
      throw new DimensionMismatch(
        `mulInto: destination ${C.rows}\xD7${C.cols} does not match result ${A.rows}\xD7${B.cols}`
      );
    }
    if (C._kind() !== "dense")
      throw new InvalidArgument("mulInto: destination must be a dense matrix or dense view");
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (ra.kind === "dense" && rb.kind === "dense") {
      const cref = this._outputRef(C, tag);
      this._abi.gemm(
        tag,
        ws,
        cref,
        ra.info.ref,
        denseOpCode(ra.info),
        rb.info.ref,
        denseOpCode(rb.info),
        alpha,
        beta,
        threads
      );
      return C;
    }
    const result = this.mul(A, B, { alpha: 1, threads, ws });
    const Cview = C;
    for (let i = 0; i < C.rows; i++) {
      for (let j = 0; j < C.cols; j++) {
        let v = mulScalar(tag, alpha, result.get(i, j));
        if (!isZeroScalar(tag, beta)) v = addScalar(tag, v, mulScalar(tag, beta, Cview.get(i, j)));
        Cview.set(i, j, v);
      }
    }
    return C;
  }
  // In-place B = A*B (lmul) / B = B*A (rmul) is only defined for triangular A,
  // computed in place with TRMM. A general A would overwrite B while the
  // product still reads it, needing a hidden temporary copy: that throws.
  _triInplace(A, B, side, name, opts) {
    if (!isMatrixLike(A) || !isMatrixLike(B))
      throw new InvalidArgument(`${name}: A and B must be matrices`);
    if (this._resolve(A).kind !== "tri")
      throw new InvalidArgument(
        `${name}: an in-place product with a general (non-triangular) matrix overwrites an operand it still reads, so it would need a hidden temporary and Jabr never copies silently. Use mul()/mulInto() with a separate destination, or pass a triangular view`
      );
    if (B.rows !== (side === "L" ? A.cols : B.rows) || B.cols !== (side === "R" ? A.rows : B.cols))
      throw new DimensionMismatch(`${name}: B must have the shape of the product`);
    return this.trmmInto(A, B, { ...opts, side });
  }
  lmul(A, B, opts = {}) {
    checkOptions(opts, ["threads", "ws"], "lmul");
    return this._triInplace(A, B, "L", "lmul", opts);
  }
  lmulInto(A, B, opts = {}) {
    return this.lmul(A, B, opts);
  }
  rmul(B, A, opts = {}) {
    checkOptions(opts, ["threads", "ws"], "rmul");
    return this._triInplace(A, B, "R", "rmul", opts);
  }
  rmulInto(B, A, opts = {}) {
    return this.rmul(B, A, opts);
  }
  ldiv(A, B, opts = {}) {
    checkOptions(opts, ["threads", "ws", "check"], "ldiv");
    opts = opts ?? {};
    const solveOpts = { threads: opts.threads, ws: opts.ws };
    if (!isMatrixLike(A)) throw new InvalidArgument("ldiv: left operand must be a matrix or view");
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`ldiv: matrix must be square, got ${A.rows}\xD7${A.cols}`);
    const rhsIsVector = this._looksLikeVector(B);
    if (rhsIsVector) {
      const v = this._toVector(B, void 0);
      const tag2 = promoteDtype(A.dtype, v.dtype);
      this._requireType(tag2);
      const ra2 = this._coerceResolved(this._resolve(A), tag2);
      if (v.length !== A.rows)
        throw new DimensionMismatch(`ldiv: rhs length ${v.length} != ${A.rows}`);
      if (ra2.kind === "tri") {
        const threads2 = this._resolveThreads(opts.threads);
        const ws2 = this._workspaceHandle(tag2, threads2, opts.ws);
        const col = allocateMatrix(1, v.length, 1, tag2, this);
        for (let i = 0; i < v.length; i++)
          col.set(i, 0, v.dtype === tag2 ? v.get(i) : this._convertScalar(v.get(i), v.dtype, tag2));
        const cref = col._denseInfo().ref;
        this._abi.trsm(
          tag2,
          ws2,
          ra2.tri.ref,
          ra2.tri.upper,
          triOpCode(ra2.tri),
          ra2.tri.unit,
          cref,
          scalarOne(tag2),
          true,
          threads2
        );
        const out = allocateVector(ra2.rows, tag2, this);
        for (let i = 0; i < out.length; i++) out.set(i, col.get(i, 0));
        return out;
      }
      const F2 = this.lu(ra2.original, opts);
      return F2.solve(v, solveOpts);
    }
    const Bm = this._toMatrix(B, void 0);
    const tag = promoteDtype(A.dtype, Bm.dtype);
    this._requireType(tag);
    const ra = this._coerceResolved(this._resolve(A), tag);
    if (Bm.rows !== A.rows) throw new DimensionMismatch(`ldiv: rhs rows ${Bm.rows} != ${A.rows}`);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    if (ra.kind === "tri") {
      const X = allocateMatrix(Bm.layout, Bm.rows, Bm.cols, tag, this);
      copyLogicalInto(Bm, X);
      const xref = X._denseInfo().ref;
      this._abi.trsm(
        tag,
        ws,
        ra.tri.ref,
        ra.tri.upper,
        triOpCode(ra.tri),
        ra.tri.unit,
        xref,
        scalarOne(tag),
        true,
        threads
      );
      return X;
    }
    const F = this.lu(ra.original, opts);
    return F.solve(Bm, solveOpts);
  }
  ldivInto(A, B, opts = {}) {
    if (!isJabrVector(B) && !isMatrixLike(B))
      throw new InvalidArgument(
        "ldivInto solves in place and needs a JabrVector/JabrMatrix right-hand side; use ldiv() for a new result"
      );
    requireDenseInplace(B, "ldivInto");
    const sol = this.ldiv(A, B, opts);
    requireInplaceDtype(B.dtype, sol.dtype, "ldivInto");
    if (isJabrVector(B)) {
      for (let i = 0; i < B.length; i++) B.set(i, sol.get(i));
      return B;
    }
    for (let i = 0; i < B.rows; i++) for (let j = 0; j < B.cols; j++) B.set(i, j, sol.get(i, j));
    return B;
  }
  solve(A, B, opts = {}) {
    return this.ldiv(A, B, opts);
  }
  solveInto(A, B, opts = {}) {
    return this.ldivInto(A, B, opts);
  }
  rdiv(B, A, opts = {}) {
    checkOptions(opts, ["threads", "ws", "check"], "rdiv");
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("rdiv: right operand must be a matrix or view");
    const Bm = this._toMatrix(B, void 0);
    if (Bm.cols !== A.rows)
      throw new DimensionMismatch(
        `rdiv: dimension mismatch (${Bm.rows}\xD7${Bm.cols} / ${A.rows}\xD7${A.cols})`
      );
    const tag = promoteDtype(A.dtype, Bm.dtype);
    this._requireType(tag);
    const ra = this._coerceResolved(this._resolve(A), tag);
    if (ra.kind === "tri") {
      const threads = this._resolveThreads(opts.threads);
      const ws = this._workspaceHandle(tag, threads, opts.ws);
      const X = allocateMatrix(Bm.layout, Bm.rows, A.cols, tag, this);
      copyLogicalInto(Bm, X);
      const xref = X._denseInfo().ref;
      this._abi.trsm(
        tag,
        ws,
        ra.tri.ref,
        ra.tri.upper,
        triOpCode(ra.tri),
        ra.tri.unit,
        xref,
        scalarOne(tag),
        false,
        threads
      );
      return X;
    }
    const At = A.transpose();
    const Bt = Bm.transpose();
    const sol = this.ldiv(At, Bt, opts);
    const result = allocateMatrix(Bm.layout, Bm.rows, A.cols, tag, this);
    for (let i = 0; i < result.rows; i++) {
      for (let j = 0; j < result.cols; j++) result.set(i, j, sol.get(j, i));
    }
    return result;
  }
  rdivInto(B, A, opts = {}) {
    if (!isMatrixLike(B))
      throw new InvalidArgument(
        "rdivInto solves in place and needs a JabrMatrix left-hand side; use rdiv() for a new result"
      );
    requireDenseInplace(B, "rdivInto");
    const sol = this.rdiv(B, A, opts);
    requireInplaceDtype(B.dtype, sol.dtype, "rdivInto");
    for (let i = 0; i < B.rows; i++) for (let j = 0; j < B.cols; j++) B.set(i, j, sol.get(i, j));
    return B;
  }
  _convertScalar(v, from, to) {
    if (isComplex(to) && !isComplex(from)) return { re: v, im: 0 };
    if (!isComplex(to) && isComplex(from)) return v.re;
    return v;
  }
  // ------------------------------------------------------------------------
  // BLAS-3 sugar
  // ------------------------------------------------------------------------
  _parseTrans(value) {
    return normalizeOp(value ?? "N", "N");
  }
  _parseUploDefault(value, fallback = "L") {
    return normalizeUplo(value, fallback);
  }
  _alphaBeta(tag, opts, defaults = {}) {
    const alpha = opts.alpha ?? defaults.alpha ?? scalarOne(tag);
    const beta = opts.beta ?? defaults.beta ?? scalarZero(tag);
    return [alpha, beta];
  }
  gemm(A, B, opts = {}) {
    checkOptions(opts, GEMM_KEYS, "gemm");
    opts = opts ?? {};
    const rows = this._parseTrans(opts.transa) === "N" ? A.rows : A.cols;
    const cols = this._parseTrans(opts.transb) === "N" ? B.cols : B.rows;
    const C = this.zeros(rows, cols, {
      dtype: promoteDtype(A.dtype, B.dtype),
      layout: A.layout === 0 ? "row" : "col"
    });
    this.gemmInto(C, A, B, opts);
    return C;
  }
  gemmInto(C, A, B, opts = {}) {
    checkOptions(opts, GEMM_KEYS, "gemmInto");
    opts = opts ?? {};
    const tag = promoteDtype(C.dtype, A.dtype, B.dtype);
    const [alpha, beta] = this._alphaBeta(tag, opts);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (ra.kind !== "dense" || rb.kind !== "dense")
      throw new InvalidArgument("gemm requires dense operands");
    const cOut = this._outputRef(C, tag);
    this._abi.gemm(
      tag,
      ws,
      cOut,
      ra.info.ref,
      denseOpCode(ra.info) ^ transCode(this._parseTrans(opts.transa)),
      rb.info.ref,
      denseOpCode(rb.info) ^ transCode(this._parseTrans(opts.transb)),
      alpha,
      beta,
      threads
    );
    return C;
  }
  gemmt(A, B, opts = {}) {
    checkOptions(opts, [...GEMM_KEYS, "uplo"], "gemmt");
    opts = opts ?? {};
    const n = this._parseTrans(opts.transa) === "N" ? A.rows : A.cols;
    const C = this.zeros(n, n, {
      dtype: promoteDtype(A.dtype, B.dtype),
      layout: A.layout === 0 ? "row" : "col"
    });
    this.gemmtInto(C, A, B, opts);
    return C;
  }
  gemmtInto(C, A, B, opts = {}) {
    checkOptions(opts, [...GEMM_KEYS, "uplo"], "gemmtInto");
    opts = opts ?? {};
    const tag = promoteDtype(C.dtype, A.dtype, B.dtype);
    const upper = this._parseUploDefault(opts.uplo, "U") === "U";
    const alpha = opts.alpha ?? scalarOne(tag);
    const beta = opts.beta ?? scalarZero(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (ra.kind !== "dense" || rb.kind !== "dense")
      throw new InvalidArgument("gemmt requires dense operands");
    const cOut = this._outputRef(C, tag);
    this._abi.gemmt(
      tag,
      ws,
      cOut,
      upper,
      ra.info.ref,
      denseOpCode(ra.info) ^ transCode(this._parseTrans(opts.transa)),
      rb.info.ref,
      denseOpCode(rb.info) ^ transCode(this._parseTrans(opts.transb)),
      alpha,
      beta,
      threads
    );
    return C;
  }
  syrk(A, opts = {}) {
    checkOptions(opts, RANKK_KEYS, "syrk");
    opts = opts ?? {};
    const n = this._rankkOrder(A, opts);
    const C = this.zeros(n, n, { dtype: A.dtype, layout: "row" });
    this.syrkInto(C, A, opts);
    return C;
  }
  syrkInto(C, A, opts = {}) {
    checkOptions(opts, RANKK_KEYS, "syrkInto");
    opts = opts ?? {};
    return this._rankkInto(C, A, null, false, opts, "syrk");
  }
  syr2k(A, B, opts = {}) {
    checkOptions(opts, RANK2K_KEYS, "syr2k");
    opts = opts ?? {};
    const n = this._rankkOrder(A, opts);
    const C = this.zeros(n, n, { dtype: promoteDtype(A.dtype, B.dtype), layout: "row" });
    this.syr2kInto(C, A, B, opts);
    return C;
  }
  syr2kInto(C, A, B, opts = {}) {
    checkOptions(opts, RANK2K_KEYS, "syr2kInto");
    opts = opts ?? {};
    return this._rankkInto(C, A, B, false, opts, "syr2k");
  }
  herk(A, opts = {}) {
    checkOptions(opts, RANKK_KEYS, "herk");
    opts = opts ?? {};
    const n = this._rankkOrder(A, opts);
    const C = this.zeros(n, n, { dtype: A.dtype, layout: "row" });
    this.herkInto(C, A, opts);
    return C;
  }
  herkInto(C, A, opts = {}) {
    checkOptions(opts, RANKK_KEYS, "herkInto");
    opts = opts ?? {};
    return this._rankkInto(C, A, null, true, opts, "herk");
  }
  her2k(A, B, opts = {}) {
    checkOptions(opts, RANK2K_KEYS, "her2k");
    opts = opts ?? {};
    const n = this._rankkOrder(A, opts);
    const C = this.zeros(n, n, { dtype: promoteDtype(A.dtype, B.dtype), layout: "row" });
    this.her2kInto(C, A, B, opts);
    return C;
  }
  her2kInto(C, A, B, opts = {}) {
    checkOptions(opts, RANK2K_KEYS, "her2kInto");
    opts = opts ?? {};
    return this._rankkInto(C, A, B, true, opts, "her2k");
  }
  /** Order of a rank-k result: rows of op(A) for the `trans` option. */
  _rankkOrder(A, opts) {
    return this._parseTrans(opts.trans ?? opts.transa) === "N" ? A.rows : A.cols;
  }
  _rankkInto(C, A, B, herm, opts, what) {
    const tag = promoteDtype(C.dtype, A.dtype, ...B ? [B.dtype] : []);
    const upper = this._parseUploDefault(opts.uplo, "L") === "U";
    const trans = opts.trans ?? opts.transa ?? "N";
    const opA = this._parseTrans(trans);
    const hermCode = (t, flag) => {
      if (t === "N") return 0;
      if (t === "T" && isComplex(tag))
        throw new InvalidArgument(
          `${what}: ${flag}='T' is not supported for complex data; use 'C'`
        );
      return 3;
    };
    const opCodeA = herm ? hermCode(opA, "trans") : opA === "N" ? 0 : opA === "T" ? 1 : 3;
    let opCodeB = 0;
    if (B) {
      const tb = this._parseTrans(opts.transb ?? trans);
      opCodeB = herm ? hermCode(tb, "transb") : tb === "N" ? 0 : tb === "T" ? 1 : 3;
    }
    const alpha = opts.alpha ?? scalarOne(tag);
    const beta = opts.beta ?? scalarZero(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._coerceResolved(this._resolve(A), tag);
    const rb = B ? this._coerceResolved(this._resolve(B), tag) : null;
    if (ra.kind !== "dense" || rb && rb.kind !== "dense")
      throw new InvalidArgument(`${what} requires dense operands`);
    const cOut = this._outputRef(C, tag);
    this._abi.rankk(
      tag,
      ws,
      cOut,
      upper,
      herm,
      ra.info.ref,
      // Op bits compose by XOR with the view's own transpose/conjugation.
      opCodeA ^ denseOpCode(ra.info),
      rb ? rb.info.ref : null,
      rb ? opCodeB ^ denseOpCode(rb.info) : opCodeB,
      alpha,
      beta,
      threads
    );
    return C;
  }
  symm(A, B, opts = {}) {
    checkOptions(opts, SYMM_KEYS, "symm");
    opts = opts ?? {};
    const C = this._symmOutput(A, B, opts);
    this.symmInto(C, A, B, opts);
    return C;
  }
  /** The zeroed destination of `symm`/`hemm`: A*op(B) (side L) or op(B)*A (side R). */
  _symmOutput(A, B, opts) {
    const sideLeft = normalizeSide(opts.side, "L") === "L";
    const opB = this._parseTrans(opts.transb ?? opts.transa ?? "N");
    const bRows = opB === "N" ? B.rows : B.cols;
    const bCols = opB === "N" ? B.cols : B.rows;
    return this.zeros(sideLeft ? A.rows : bRows, sideLeft ? bCols : A.cols, {
      dtype: promoteDtype(A.dtype, B.dtype),
      layout: A.layout === 0 ? "row" : "col"
    });
  }
  symmInto(C, A, B, opts = {}) {
    checkOptions(opts, SYMM_KEYS, "symmInto");
    opts = opts ?? {};
    return this._symmInto(C, A, B, false, opts);
  }
  hemm(A, B, opts = {}) {
    checkOptions(opts, SYMM_KEYS, "hemm");
    opts = opts ?? {};
    const C = this._symmOutput(A, B, opts);
    this.hemmInto(C, A, B, opts);
    return C;
  }
  hemmInto(C, A, B, opts = {}) {
    checkOptions(opts, SYMM_KEYS, "hemmInto");
    opts = opts ?? {};
    return this._symmInto(C, A, B, true, opts);
  }
  _symmInto(C, A, B, herm, opts) {
    const tag = promoteDtype(C.dtype, A.dtype, B.dtype);
    const sideLeft = normalizeSide(opts.side, "L") === "L";
    const upper = this._parseUploDefault(opts.uplo, "L") === "U";
    const opB = this._parseTrans(opts.transb ?? opts.transa ?? "N");
    const opCodeB = opB === "N" ? 0 : opB === "T" ? 1 : 3;
    const alpha = opts.alpha ?? scalarOne(tag);
    const beta = opts.beta ?? scalarZero(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const ra = this._resolve(A);
    const rb = this._coerceResolved(this._resolve(B), tag);
    if (rb.kind !== "dense") throw new InvalidArgument("symm/hemm requires a dense B");
    if (herm && ra.kind === "sym" && !ra.herm && isComplex(tag))
      throw new InvalidArgument("hemm: a complex symmetric view needs symm (not hemm)");
    let aRef;
    let upperFlag = upper;
    let conjA = false;
    let hermFlag = herm;
    if (ra.kind === "sym" && ra.dtype === tag) {
      aRef = ra.sym.ref;
      upperFlag = ra.sym.upper;
      conjA = ra.sym.conjA;
      hermFlag = herm || ra.herm;
    } else if (ra.kind === "dense") {
      const da = this._coerceResolved(ra, tag);
      aRef = da.info.ref;
      upperFlag = upper !== da.info.transpose;
      conjA = da.info.conj !== (herm && da.info.transpose);
    } else {
      const da = this._coerceResolved(
        this._resolve(materializeMatrixLike(A)),
        tag
      );
      aRef = da.info.ref;
      hermFlag = herm || ra.kind === "sym" && ra.herm;
    }
    const cOut = this._outputRef(C, tag);
    this._abi.symm(
      tag,
      ws,
      cOut,
      aRef,
      upperFlag,
      hermFlag,
      conjA,
      rb.info.ref,
      // Op bits compose by XOR with B's own transpose/conjugation view.
      opCodeB ^ denseOpCode(rb.info),
      alpha,
      beta,
      sideLeft,
      threads
    );
    return C;
  }
  trmm(A, B, opts = {}) {
    checkOptions(opts, TRI_KEYS, "trmm");
    opts = opts ?? {};
    const C = allocateMatrix(B.layout, B.rows, B.cols, promoteDtype(A.dtype, B.dtype), this);
    copyLogicalInto(B, C);
    this.trmmInto(A, C, opts);
    return C;
  }
  trmmInto(A, X, opts = {}) {
    checkOptions(opts, TRI_KEYS, "trmmInto");
    opts = opts ?? {};
    return this._triInto(A, X, opts, true);
  }
  trsm(A, B, opts = {}) {
    checkOptions(opts, TRI_KEYS, "trsm");
    opts = opts ?? {};
    const C = allocateMatrix(B.layout, B.rows, B.cols, promoteDtype(A.dtype, B.dtype), this);
    copyLogicalInto(B, C);
    this.trsmInto(A, C, opts);
    return C;
  }
  trsmInto(A, X, opts = {}) {
    checkOptions(opts, TRI_KEYS, "trsmInto");
    opts = opts ?? {};
    return this._triInto(A, X, opts, false);
  }
  _triInto(A, X, opts, isTrmm) {
    const what = isTrmm ? "trmm" : "trsm";
    const tag = promoteDtype(A.dtype, X.dtype);
    const sideLeft = normalizeSide(opts.side, "L") === "L";
    let upperDefault = normalizeUplo(opts.uplo, "L") === "U";
    const trans = normalizeOp(opts.transa ?? opts.trans ?? "N", "N");
    let unitFlag = normalizeDiag(opts.diag, "N") === "U";
    const alpha = opts.alpha ?? scalarOne(tag);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const xOut = this._outputRef(X, tag);
    let ra = this._resolve(A);
    if (ra.kind !== "tri" && ra.kind !== "dense")
      throw new InvalidArgument(`${what} requires a triangular or dense operand`);
    if (ra.kind === "tri") {
      const viewUpper = ra.tri.upper !== ra.tri.transpose;
      if (opts.uplo !== void 0 && normalizeUplo(opts.uplo) === "U" !== viewUpper)
        throw new InvalidArgument(
          `${what}: uplo=${String(opts.uplo)} contradicts the ${viewUpper ? "upper" : "lower"} triangular view`
        );
      if (opts.diag !== void 0 && normalizeDiag(opts.diag) === "N" && ra.tri.unit)
        throw new InvalidArgument(`${what}: diag="N" contradicts the unit-diagonal view`);
    }
    if (ra.kind === "tri" && ra.dtype !== tag) {
      upperDefault = ra.tri.upper !== ra.tri.transpose;
      unitFlag = unitFlag || ra.tri.unit;
    }
    ra = this._coerceResolved(ra, tag);
    let ref;
    let upper;
    let viewTr;
    let viewCj;
    if (ra.kind === "tri") {
      ref = ra.tri.ref;
      upper = ra.tri.upper;
      viewTr = ra.tri.transpose;
      viewCj = ra.tri.conj;
      unitFlag = unitFlag || ra.tri.unit;
    } else {
      const info = ra.info;
      ref = info.ref;
      upper = upperDefault !== info.transpose;
      viewTr = info.transpose;
      viewCj = info.conj;
    }
    const reqTr = trans === "T" || trans === "C";
    const reqCj = trans === "C";
    const opA = opCode(viewTr !== reqTr, viewCj !== reqCj);
    if (isTrmm) this._abi.trmm(tag, ws, ref, upper, opA, unitFlag, xOut, alpha, sideLeft, threads);
    else this._abi.trsm(tag, ws, ref, upper, opA, unitFlag, xOut, alpha, sideLeft, threads);
    return X;
  }
  rankUpdate(P, x, y, alphaOrOpts = {}) {
    return rankUpdate(this, P, x, y, alphaOrOpts);
  }
  _outputRef(C, tag) {
    if (C.dtype !== tag)
      throw new InvalidArgument(`destination dtype ${C.dtype} does not match ${tag}`);
    if (C instanceof JabrMatrix) {
      return {
        data: C.data,
        offset: C.offset,
        rows: C.rows,
        cols: C.cols,
        ld: C.ld,
        layout: C.layout
      };
    }
    if (C._kind() === "dense") {
      const info = C._denseInfo();
      if (info.conj)
        throw new InvalidArgument("cannot write through a conjugated view as an output");
      if (!info.transpose) {
        return info.ref;
      }
      const ref = info.ref;
      return {
        data: ref.data,
        offset: ref.offset,
        rows: ref.cols,
        cols: ref.rows,
        ld: ref.ld,
        layout: ref.layout === 0 ? 1 : 0
      };
    }
    throw new InvalidArgument("destination must be a dense matrix or dense view");
  }
  // ------------------------------------------------------------------------
  // Factorizations
  // ------------------------------------------------------------------------
  /** Sparse Cholesky `A = L L^H` of a square SPD sparse matrix. */
  sparseCholesky(A, opts = {}) {
    return new SparseCholeskyFactor(this, A, opts);
  }
  /** Sparse `L D L^T` factorization of a square symmetric sparse matrix. */
  sparseLdlt(A, opts = {}) {
    return new SparseLDLTFactor(this, A, opts);
  }
  sparseLDLT(A, opts = {}) {
    return this.sparseLdlt(A, opts);
  }
  /** Sparse partial-pivoting LU factorization of a square sparse matrix. */
  sparseLU(A, opts = {}) {
    return new SparseLUFactor(this, A, opts);
  }
  sparseLu(A, opts = {}) {
    return this.sparseLU(A, opts);
  }
  /** Sparse Householder QR factorization (`rows >= cols`; least-squares solves). */
  sparseQR(A, opts = {}) {
    return new SparseQRFactor(this, A, opts);
  }
  sparseQr(A, opts = {}) {
    return this.sparseQR(A, opts);
  }
  cholesky(A, opts = {}) {
    checkOptions(opts, ["threads", "ws", "check", "uplo", "upper"], "cholesky");
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("cholesky: expected a matrix");
    if (A.rows !== A.cols)
      throw new DimensionMismatch(
        `cholesky requires a square matrix, got ${A.rows}\xD7${A.cols}`
      );
    const tag = A.dtype;
    this._requireType(tag);
    const { input, upper, herm } = symmetrySource(A, uploOption(opts, "cholesky"));
    if (isComplex(tag) && !herm) {
      throw new InvalidArgument(
        "cholesky needs a Hermitian matrix; got a complex symmetric (non-Hermitian) one"
      );
    }
    const n = A.rows;
    const L = allocateMatrix("col", n, n, tag, this);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const check = boolOpt(opts.check, true, "cholesky: check");
    const res = this._abi.raw(tag, "cholesky_factor", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: L._denseInfo().ref, dir: "out" },
      { kind: "int", value: upper ? 1 : 0 },
      { kind: "int", value: herm ? 1 : 0 },
      { kind: "int", value: check ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" }
    ]);
    const info = Number(res.outs[0] ?? 0);
    const st = Number(res.value);
    if (st !== 0) throw errorFromStatus(st, "cholesky_factor", info);
    return new CholeskyFactor(this, L, upper ? "U" : "L", info, threads);
  }
  ldlt(A, opts = {}) {
    checkOptions(opts, LDLT_KEYS, "ldlt");
    opts = opts ?? {};
    const pivot = opts.pivot ?? true;
    if (typeof pivot !== "boolean")
      throw new InvalidArgument(`ldlt: pivot must be true or false, got ${String(pivot)}`);
    return this._ldlt(A, pivot, opts);
  }
  bunchkaufman(A, opts = {}) {
    checkOptions(opts, LDLT_KEYS, "bunchkaufman");
    opts = opts ?? {};
    if (opts.pivot !== void 0 && opts.pivot !== true)
      throw new InvalidArgument(
        "bunchkaufman is always pivoted; use ldlt(A, { pivot: false }) for unpivoted LDLT"
      );
    return this._ldlt(A, true, opts);
  }
  _ldlt(A, pivot, opts) {
    if (!isMatrixLike(A)) throw new InvalidArgument("ldlt: expected a matrix");
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`ldlt requires a square matrix, got ${A.rows}\xD7${A.cols}`);
    const tag = A.dtype;
    this._requireType(tag);
    const { input, upper, herm } = symmetrySource(A, uploOption(opts, "ldlt"));
    const n = A.rows;
    const L = allocateMatrix("col", n, n, tag, this);
    const D = allocateMatrix("col", n, n, tag, this);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const check = boolOpt(opts.check, true, "ldlt: check");
    const suffix = pivot ? "ldlt_factor_0b" : "ldlt_unpivoted_factor_0b";
    const res = this._abi.raw(tag, suffix, [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: L._denseInfo().ref, dir: "out" },
      { kind: "mat", value: D._denseInfo().ref, dir: "out" },
      { kind: "sizeArray", count: n, dir: "out" },
      { kind: "u8Array", count: n, dir: "out" },
      { kind: "int", value: upper ? 1 : 0 },
      { kind: "int", value: herm ? 1 : 0 },
      { kind: "int", value: check ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" }
    ]);
    const st = Number(res.value);
    const perm = res.outs[0];
    const page = res.outs[1];
    const info = Number(res.outs[2] ?? 0);
    if (st !== 0) throw errorFromStatus(st, suffix, info);
    const p = perm ? Array.from(perm, (x) => Number(x)) : Array.from({ length: n }, (_, i2) => i2);
    const block2 = [];
    for (let i2 = 0; i2 < n; i2++) block2.push(Boolean(page ? page[i2] : 0));
    const Ddiag = new Array(n);
    const Dsub = new Array(n).fill(scalarZero(tag));
    let i = 0;
    while (i < n) {
      if (i + 1 < n && block2[i]) {
        Ddiag[i] = D.get(i, i);
        Ddiag[i + 1] = D.get(i + 1, i + 1);
        Dsub[i] = D.get(i + 1, i);
        Dsub[i + 1] = scalarZero(tag);
        i += 2;
      } else {
        Ddiag[i] = D.get(i, i);
        Dsub[i] = scalarZero(tag);
        i += 1;
      }
    }
    return new LDLTFactor(this, L, Ddiag, Dsub, p, block2, upper ? "U" : "L", herm, info, threads);
  }
  lu(A, opts = {}) {
    checkOptions(opts, ["threads", "ws", "check"], "lu");
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("lu: expected a matrix");
    const tag = A.dtype;
    this._requireType(tag);
    const input = factorDenseInput(A, this);
    const m = input.rows;
    const n = input.cols;
    const k = Math.min(m, n);
    const F = allocateMatrix("col", m, n, tag, this);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const check = boolOpt(opts.check, true, "lu: check");
    const res = this._abi.raw(tag, "lu_factor_0b", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: F._denseInfo().ref, dir: "out" },
      { kind: "sizeArray", count: k, dir: "out" },
      { kind: "int", value: check ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" }
    ]);
    const st = Number(res.value);
    const piv = res.outs[0];
    const info = Number(res.outs[1] ?? 0);
    if (st !== 0) throw errorFromStatus(st, "lu_factor", info);
    const ipiv = Array.from({ length: k }, (_, idx) => Number(piv ? piv[idx] : idx));
    const p = Array.from({ length: m }, (_, idx) => idx);
    for (let i = 0; i < k; i++) {
      const pivrow = ipiv[i];
      if (pivrow < 0 || pivrow >= m)
        throw new InvalidArgument(`lu_factor: invalid pivot ${pivrow}`);
      const tmp = p[i];
      p[i] = p[pivrow];
      p[pivrow] = tmp;
    }
    return new LUFactor(this, F, p, ipiv, info, threads);
  }
  qr(A, opts = {}) {
    checkOptions(opts, ["threads", "ws", "pivot", "full"], "qr");
    opts = opts ?? {};
    const pivot = boolOpt(opts.pivot, false, "qr: pivot");
    const full = boolOpt(opts.full, false, "qr: full");
    if (!isMatrixLike(A)) throw new InvalidArgument("qr: expected a matrix");
    const tag = A.dtype;
    this._requireType(tag);
    const input = factorDenseInput(A, this);
    const m = input.rows;
    const n = input.cols;
    const k = Math.min(m, n);
    const F = allocateMatrix("col", m, n, tag, this);
    const tau = new (typedArrayFor(tag))(k * components(tag));
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const res = this._abi.raw(tag, "qr_factor_0b", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: F._denseInfo().ref, dir: "out" },
      { kind: "typedArray", tag, count: k, value: tau, dir: "out" },
      { kind: "sizeArray", count: n, dir: "out" },
      { kind: "int", value: pivot ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" }
    ]);
    const st = Number(res.value);
    const tauOut = res.outs[0];
    const piv = res.outs[1];
    const info = Number(res.outs[2] ?? 0);
    if (st !== 0) throw errorFromStatus(st, "qr_factor", info);
    const p = Array.from({ length: n }, (_, i) => Number(piv ? piv[i] : i));
    return new QRFactor(this, F, tauOut, p, full, pivot, info, threads);
  }
  lq(A, opts = {}) {
    checkOptions(opts, ["threads", "ws"], "lq");
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("lq: expected a matrix");
    const tag = A.dtype;
    this._requireType(tag);
    const input = factorDenseInput(A, this);
    const m = input.rows;
    const n = input.cols;
    const At = allocateMatrix("col", n, m, tag, this);
    const herm = isComplex(tag);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < m; j++) {
        let v = input.get(j, i);
        if (herm) v = conjValue(tag, v);
        At.set(i, j, v);
      }
    }
    const qr = this.qr(At, { ...opts, full: false, pivot: false });
    return new LQFactor(this, qr, m, n);
  }
  /**
   * Eigendecomposition. Symmetric/Hermitian views (`symmetric`/`hermitian`,
   * packed ones) or `hermitian: true` use the Hermitian solver (real ascending
   * values, orthonormal vectors); other matrices use the general solver.
   */
  eigen(A, opts = {}) {
    checkOptions(opts, EIGEN_KEYS, "eigen");
    return this._eigen(A, true, opts);
  }
  /** Eigenvalues only (same solver choice as `eigen`). */
  eigvals(A, opts = {}) {
    checkOptions(opts, EIGEN_KEYS, "eigvals");
    return this._eigen(A, false, opts).values;
  }
  _eigen(A, wantVectors, opts) {
    opts = opts ?? {};
    if (!isMatrixLike(A)) throw new InvalidArgument("eigen: expected a matrix");
    if (A.rows !== A.cols)
      throw new DimensionMismatch(`eigen requires a square matrix, got ${A.rows}\xD7${A.cols}`);
    const tag = A.dtype;
    this._requireType(tag);
    const hopt = opts.hermitian;
    if (hopt !== void 0 && typeof hopt !== "boolean")
      throw new InvalidArgument(`eigen: hermitian must be true or false, got ${String(hopt)}`);
    const kind = A._kind();
    const symView = A instanceof SymmetricView || kind === "sym" || kind === "packed-sym" || kind === "packed-herm";
    const uplo = uploOption(opts, "eigen");
    if (uplo !== void 0) normalizeUplo(uplo);
    const src = symmetrySource(A, uplo);
    const symHerm = !isComplex(tag) || src.herm;
    if (hopt === true && symView && !symHerm)
      throw new InvalidArgument(
        "eigen: hermitian=true on a complex Symmetric (non-Hermitian) view; use hermitian=false or a Hermitian view"
      );
    const herm = hopt ?? (symView && symHerm);
    const n = A.rows;
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    if (herm) {
      const V2 = wantVectors ? allocateMatrix("col", n, n, tag, this) : null;
      const res2 = this._abi.raw(tag, "eigen_sym", [
        { kind: "ws", value: ws },
        { kind: "mat", value: src.input._denseInfo().ref },
        { kind: "realArray", tag, count: n, dir: "out" },
        { kind: "mat", value: V2 ? V2._denseInfo().ref : null, dir: "out" },
        { kind: "int", value: src.upper ? 1 : 0 },
        { kind: "int", value: 1 },
        { kind: "size", value: threads },
        { kind: "sizeOut" }
      ]);
      const values2 = res2.outs[0];
      const info2 = Number(res2.outs[1] ?? 0);
      const st2 = Number(res2.value);
      if (st2 !== 0) throw errorFromStatus(st2, "eigen", info2);
      return new EigenFactor(this, tag, values2, V2, true, n, info2);
    }
    const ctag = complexDtypeOf(tag);
    const input = factorDenseInput(A, this);
    const V = wantVectors ? allocateMatrix("col", n, n, ctag, this) : null;
    const res = this._abi.raw(tag, "eigen_general", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "typedArray", tag: ctag, count: n, dir: "out" },
      { kind: "mat", value: V ? V._denseInfo().ref : null, dir: "out", _tag: ctag },
      { kind: "size", value: threads },
      { kind: "sizeOut" }
    ]);
    const values = res.outs[0];
    const info = Number(res.outs[1] ?? 0);
    const st = Number(res.value);
    if (st !== 0) throw errorFromStatus(st, "eigen", info);
    return new EigenFactor(this, tag, values, V, false, n, info);
  }
  /** Singular value decomposition (thin by default, `full: true` for square factors). */
  svd(A, opts = {}) {
    checkOptions(opts, ["threads", "ws", "full"], "svd");
    opts = opts ?? {};
    const full = opts.full;
    if (full !== void 0 && typeof full !== "boolean")
      throw new InvalidArgument(`svd: full must be true or false, got ${String(full)}`);
    return this._svd(A, full === true, true, opts);
  }
  /** Singular values only, descending. */
  svdvals(A, opts = {}) {
    checkOptions(opts, ["threads", "ws"], "svdvals");
    opts = opts ?? {};
    return this._svd(A, false, false, opts).S;
  }
  _svd(A, full, wantVectors, opts) {
    if (!isMatrixLike(A)) throw new InvalidArgument("svd: expected a matrix");
    const tag = A.dtype;
    this._requireType(tag);
    const input = factorDenseInput(A, this);
    const m = input.rows;
    const n = input.cols;
    const k = Math.min(m, n);
    const threads = this._resolveThreads(opts.threads);
    const ws = this._workspaceHandle(tag, threads, opts.ws);
    const U = wantVectors ? allocateMatrix("col", m, full ? m : k, tag, this) : null;
    const Vt = wantVectors ? allocateMatrix("col", full ? n : k, n, tag, this) : null;
    const res = this._abi.raw(tag, "svd_factor", [
      { kind: "ws", value: ws },
      { kind: "mat", value: input._denseInfo().ref },
      { kind: "mat", value: U ? U._denseInfo().ref : null, dir: "out" },
      { kind: "realArray", tag, count: k, dir: "out" },
      { kind: "mat", value: Vt ? Vt._denseInfo().ref : null, dir: "out" },
      { kind: "int", value: full ? 1 : 0 },
      { kind: "size", value: threads },
      { kind: "sizeOut" }
    ]);
    const S = res.outs[0];
    const info = Number(res.outs[1] ?? 0);
    const st = Number(res.value);
    if (st !== 0) throw errorFromStatus(st, "svd", info);
    return new SVDFactor(this, tag, U, S, Vt, full, m, n, info);
  }
  factorize(A, opts = {}) {
    return this.lu(A, opts);
  }
  det(x, opts = {}) {
    checkOptions(opts, ["threads", "ws", "check"], "det");
    opts = opts ?? {};
    if (x instanceof DenseFactorization) return x.det();
    const M = isMatrixLike(x) ? x : this._toMatrix(x, void 0);
    return this.lu(M, { ...opts, check: opts?.check ?? false }).det();
  }
  logabsdet(x, opts = {}) {
    checkOptions(opts, ["threads", "ws", "check"], "logabsdet");
    opts = opts ?? {};
    if (x instanceof DenseFactorization) return x.logabsdet();
    const M = isMatrixLike(x) ? x : this._toMatrix(x, void 0);
    return this.lu(M, { ...opts, check: opts?.check ?? false }).logabsdet();
  }
  logdet(x, opts = {}) {
    checkOptions(opts, ["threads", "ws", "check"], "logdet");
    opts = opts ?? {};
    if (typeof x.logdet === "function") return x.logdet();
    const F = x instanceof DenseFactorization ? x : this.lu(isMatrixLike(x) ? x : this._toMatrix(x, void 0), {
      ...opts,
      check: opts?.check ?? false
    });
    const [la, s] = F.logabsdet();
    return logdetFromParts(la, s);
  }
  issuccess(F) {
    return F.issuccess;
  }
  // Release cached workspaces (not the whole module instance; call close on the loaded instance).
  close() {
    if (this._closed) return;
    this._closed = true;
    for (const factor of Array.from(this._sparseFactors)) {
      try {
        factor.free();
      } catch {
      }
    }
    this._sparseFactors.clear();
    for (const [tag, entry] of this._workspaces) {
      try {
        this._abi.workspaceDestroy(tag, entry.handle);
      } catch {
      }
    }
    this._workspaces.clear();
    this._abi.runtime.destroy();
  }
};
async function loadJabr(options = {}) {
  const target = options.target ?? options.mode ?? "auto";
  if (target === "frontend") return jabrOrDestroy(await loadWasmRuntime(options), options);
  if (target === "backend") return jabrOrDestroy(await loadNativeRuntime(options), options);
  if (target !== "auto")
    throw new InvalidArgument(
      `unknown target ${String(target)} (use "frontend", "backend" or "auto")`
    );
  const isBrowser = typeof window !== "undefined" || typeof globalThis.WorkerGlobalScope !== "undefined";
  if (!isBrowser) {
    let native;
    try {
      native = await loadNativeRuntime(options);
    } catch (err) {
      const env = globalThis.process?.env ?? {};
      const explicitNative = options.library || envValue(env.JABR_LIB) || envValue(env.JABR_NATIVE_DIR) || envValue(env.JABR_LIB_DIR);
      if (explicitNative || !(err instanceof NativeUnavailable)) throw err;
    }
    if (native) return jabrOrDestroy(native, options);
  }
  return jabrOrDestroy(await loadWasmRuntime(options), options);
}
function jabrOrDestroy(runtime, options) {
  try {
    return new Jabr(runtime, options);
  } catch (err) {
    runtime.destroy();
    throw err;
  }
}
var createJabr = loadJabr;
var initJabr = loadJabr;
async function loadWasmRuntime(options) {
  const { WasmRuntime: WasmRuntime2 } = await Promise.resolve().then(() => (init_abi(), abi_exports));
  if (options.instance) return new WasmRuntime2(options.instance);
  const source = options.wasm;
  let bytes;
  if (source instanceof WebAssembly.Module) {
    bytes = source;
  } else {
    bytes = await resolveWasmBytes(source);
  }
  const imports = {};
  const instantiated = await WebAssembly.instantiate(bytes, imports);
  if (instantiated instanceof WebAssembly.Instance) return new WasmRuntime2(instantiated);
  return new WasmRuntime2(instantiated.instance);
}
async function resolveWasmBytes(source) {
  if (source === void 0) {
    const base = moduleBaseUrl();
    if (!base)
      throw new JabrError("Could not locate jabr.wasm automatically; pass { wasm: bytesOrPath }");
    return fetchWasm(new URL("../jabr.wasm", base));
  }
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return source;
  if (typeof Response !== "undefined" && source instanceof Response) {
    return new Uint8Array(await source.arrayBuffer());
  }
  if (source instanceof URL) return fetchWasm(source);
  if (typeof source === "string") {
    if (/^https?:\/\//.test(source) || source.startsWith("file://")) {
      return fetchWasm(new URL(source));
    }
    return fetchWasm(source);
  }
  throw new InvalidArgument(
    "unsupported wasm source; pass bytes, ArrayBuffer, Response, URL or a path/URL string"
  );
}
async function fetchWasm(urlOrPath) {
  const isUrl = typeof urlOrPath !== "string";
  const href = isUrl ? urlOrPath.href : urlOrPath;
  if (isUrl && href.startsWith("file:")) {
    const path = await fileUrlToPath(urlOrPath);
    return readFileBytes(path);
  }
  if (typeof fetch === "function" && (isUrl || /^https?:/.test(href) || typeof window !== "undefined")) {
    const response = await fetch(urlOrPath);
    if (!response.ok)
      throw new JabrError(`Failed to fetch ${String(urlOrPath)}: HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  }
  return readFileBytes(href);
}
async function readFileBytes(path) {
  const g = globalThis;
  if (g.Deno?.readFile) {
    const data = await g.Deno.readFile(path);
    return data instanceof Uint8Array ? data : new Uint8Array(data);
  }
  if (g.Bun?.file) {
    return new Uint8Array(await g.Bun.file(path).arrayBuffer());
  }
  try {
    const specifier = "node:fs/promises";
    const fs = await import(
      /* @vite-ignore */
      specifier
    );
    const buf = await fs.readFile(path);
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  } catch (err) {
    throw new JabrError(`Could not read WASM file ${path}: ${err?.message ?? err}`);
  }
}
function pathJoin(...parts) {
  return parts.join("/").replace(/\/+/g, "/");
}
function envFlag(env, name, fallback) {
  const raw = env[name];
  const s = String(raw ?? "").trim().toLowerCase();
  if (s === "") return fallback;
  if (s === "1" || s === "true" || s === "yes" || s === "on") return true;
  if (s === "0" || s === "false" || s === "no" || s === "off") return false;
  throw new JabrError(
    `${name}=${JSON.stringify(String(raw))} is not a boolean (use 1/true/yes/on or 0/false/no/off)`
  );
}
async function resolveNativeLibrary(options) {
  const env = globalThis.process?.env ?? {};
  const nativeDirEnv = String(env.JABR_NATIVE_DIR ?? "").trim() || void 0;
  const candidate = options.library ?? envValue(env.JABR_LIB);
  if (candidate) return resolveExplicitLibrary(candidate, options.library ? "library" : "JABR_LIB");
  if (nativeDirEnv) {
    const fs2 = await importNodeFs();
    if (fs2 && !isJabrNativeDir(fs2, await importNodePath(), nativeDirEnv)) {
      throw new JabrError(
        `JABR_NATIVE_DIR=${nativeDirEnv} is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)`
      );
    }
  }
  const autoBuildEnabled = options.autoBuild !== void 0 ? Boolean(options.autoBuild) : envFlag(env, "JABR_AUTO_BUILD", true);
  const forceRebuild = envFlag(env, "JABR_REBUILD", false);
  const libDirEnv = envValue(env.JABR_LIB_DIR);
  let forcedTried = false;
  let forcedFailure = null;
  if (autoBuildEnabled && forceRebuild) {
    if (libDirEnv && !nativeDirEnv) {
      globalThis.console?.warn?.(
        "jabr: JABR_REBUILD has no effect with JABR_LIB_DIR alone (a prebuilt library)"
      );
    } else {
      forcedTried = true;
      try {
        const rebuilt = await autoBuildNative(options, true);
        if (rebuilt && !libDirEnv) return rebuilt;
        if (!rebuilt) forcedFailure = "Zig is not installed or no Jabr native/ tree was found";
      } catch (err) {
        if (err instanceof RequestedZigError) throw err;
        forcedFailure = String(err?.message ?? err);
      }
      if (forcedFailure) throw new JabrError(`JABR_REBUILD: ${forcedFailure}`);
    }
  }
  const names = nativeLibNames();
  const dirs = [];
  if (libDirEnv) dirs.push(libDirEnv);
  if (nativeDirEnv) {
    dirs.push(pathJoin(nativeDirEnv, "zig-out", "lib"));
    dirs.push(pathJoin(nativeDirEnv, "zig-out", "bin"));
  }
  if (!nativeDirEnv && !libDirEnv) {
    const fsMod = await importNodeFs();
    const pm = await importNodePath();
    if (fsMod) {
      for (const tree of await defaultNativeTrees(fsMod, pm)) {
        for (const sub of ["lib", "bin"]) {
          const p = pathJoin(tree, "zig-out", sub);
          if (!dirs.includes(p)) dirs.push(p);
        }
      }
    }
  }
  const pathMod = await importNodePath();
  const fs = await importNodeFs();
  const rawTypes = options.types ?? env.JABR_TYPES;
  const explicitTypes = rawTypes && String(rawTypes).trim() ? String(rawTypes) : void 0;
  if (explicitTypes && !typeSet(explicitTypes)) {
    throw new InvalidArgument(
      `unknown scalar type in ${JSON.stringify(explicitTypes)}; valid tags are ${ALL_TYPE_TAGS.join(", ")} or 'all'`
    );
  }
  for (const dir of dirs) {
    for (const name of names) {
      const p = pathMod?.resolve ? pathMod.resolve(dir, name) : `${dir}/${name}`;
      let exists = false;
      try {
        exists = fs.existsSync(p);
      } catch {
      }
      if (!exists) continue;
      const state = checkBuiltLib(fs, pathMod, p, explicitTypes ?? "all");
      const lacksRequested = (state === "types" || state === "norecord") && explicitTypes !== void 0;
      if (state === "ok") return p;
      const prebuilt = libDirEnv !== void 0 && dir === libDirEnv;
      if (!autoBuildEnabled || prebuilt) {
        if (lacksRequested) {
          throw new JabrError(
            prebuilt ? `${p} (JABR_LIB_DIR) was not built for the requested scalar types (${explicitTypes}); replace it with a build that has them, or unset JABR_LIB_DIR.` : `${p} was not built for the requested scalar types (${explicitTypes}); run \`zig build lib -Dtypes=...\` in native/` + (autoBuildEnabled ? "." : " or enable automatic builds.")
          );
        }
        if (autoBuildEnabled && (state === "stale" || state === "norecord")) {
          throw new JabrError(
            state === "stale" ? `${p} (JABR_LIB_DIR) is older than its sources; replace it with a current build, set JABR_AUTO_BUILD=0 to use it as is, or unset JABR_LIB_DIR.` : `${p} (JABR_LIB_DIR) has no libjabr.types record next to it, so its scalar types are unknown; replace it with a build that has the record, set JABR_AUTO_BUILD=0 to use it as is, or unset JABR_LIB_DIR.`
          );
        }
        return p;
      }
      const tree = pathMod.dirname(pathMod.dirname(pathMod.dirname(p)));
      let rebuilt = null;
      let why = `${tree} is not Jabr's native/ tree`;
      if (isJabrNativeDir(fs, pathMod, tree)) {
        try {
          rebuilt = await runZigBuild(
            options.zig ?? envValue(env.JABR_ZIG),
            tree,
            explicitTypes ?? "all"
          );
          why = `zig build lib succeeded but installed no libjabr in ${tree}/zig-out`;
        } catch (e) {
          if (e instanceof RequestedZigError) throw e;
          rebuilt = null;
          why = String(e?.message ?? e);
        }
      }
      if (rebuilt) return rebuilt;
      throw new JabrError(
        `rebuilding ${p} failed (set JABR_AUTO_BUILD=0 to use the existing library as is): ${why}`
      );
    }
  }
  if (autoBuildEnabled && !forcedTried && !(libDirEnv && !nativeDirEnv)) {
    const built = await autoBuildNative(options);
    if (built) return built;
  }
  if (nativeDirEnv || libDirEnv) {
    throw new JabrError(
      `no libjabr was found in ${nativeDirEnv ? `JABR_NATIVE_DIR=${nativeDirEnv}` : `JABR_LIB_DIR=${libDirEnv}`}` + (autoBuildEnabled ? "" : " and automatic builds are off")
    );
  }
  throw new NativeUnavailable(
    "Backend mode could not find libjabr. Build it with `zig build lib -Dtypes=all` in native/ (Zig 0.17+), or pass { library: '/path/to/libjabr.so' } / set JABR_LIB."
  );
}
function nativeLibNames() {
  const os = detectOs();
  return os === "win32" ? ["jabr.dll", "libjabr.dll"] : os === "darwin" ? ["libjabr.dylib", "libjabr.so"] : ["libjabr.so", "libjabr.dylib"];
}
async function resolveExplicitLibrary(candidate, label) {
  const fs = await importNodeFs();
  const pathMod = await importNodePath();
  if (!fs || !pathMod?.join) return candidate;
  let stat = null;
  try {
    stat = fs.statSync(candidate);
  } catch {
    stat = null;
  }
  if (stat?.isDirectory()) {
    for (const name of nativeLibNames()) {
      const p = pathMod.join(candidate, name);
      if (fs.existsSync(p)) return pathMod.resolve ? pathMod.resolve(p) : p;
    }
    throw new JabrError(`${label}=${candidate} does not contain libjabr`);
  }
  if (!stat && /[\\/]/.test(candidate)) {
    throw new JabrError(`${label}=${candidate} does not exist`);
  }
  return stat && pathMod.resolve ? pathMod.resolve(candidate) : candidate;
}
function validateNativeSettings(options) {
  const env = globalThis.process?.env ?? {};
  const explicitLibrary = Boolean(options.library ?? envValue(env.JABR_LIB));
  if (!explicitLibrary) {
    if (options.autoBuild === void 0) envFlag(env, "JABR_AUTO_BUILD", true);
    envFlag(env, "JABR_REBUILD", false);
  }
  const rawTypes = explicitLibrary ? options.types : options.types ?? env.JABR_TYPES;
  if (rawTypes && String(rawTypes).trim() && !typeSet(String(rawTypes))) {
    throw new InvalidArgument(
      `unknown scalar type in ${JSON.stringify(String(rawTypes))}; valid tags are ${ALL_TYPE_TAGS.join(", ")} or 'all'`
    );
  }
}
async function loadNativeRuntime(options) {
  const { NativeRuntime: NativeRuntime2, getKoffi: getKoffi2 } = await Promise.resolve().then(() => (init_abi(), abi_exports));
  validateNativeSettings(options);
  await getKoffi2();
  const libraryPath = await resolveNativeLibrary(options);
  return NativeRuntime2.load(libraryPath);
}
function detectOs() {
  const g = globalThis;
  if (g.process?.platform) return g.process.platform;
  if (g.Deno?.build?.os) {
    const os = String(g.Deno.build.os);
    return os === "windows" ? "win32" : os;
  }
  if (g.navigator?.userAgent?.includes("Windows")) return "win32";
  if (g.navigator?.userAgent?.includes("Mac")) return "darwin";
  return "linux";
}
async function importNodePath() {
  try {
    const specifier = "node:path";
    return await import(
      /* @vite-ignore */
      specifier
    );
  } catch {
    return null;
  }
}
async function importNodeFs() {
  try {
    const specifier = "node:fs";
    return await import(
      /* @vite-ignore */
      specifier
    );
  } catch {
    return null;
  }
}
function isJabrNativeDir(fs, pathMod, dir) {
  return ["build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig"].every(
    (rel) => fs.existsSync(pathMod?.join ? pathMod.join(dir, ...rel.split("/")) : `${dir}/${rel}`)
  );
}
var ALL_TYPE_TAGS = ["f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128"];
function typeSet(spec) {
  const out = /* @__PURE__ */ new Set();
  for (const item of spec.split(/[,\s]+/)) {
    const t = item.trim().toLowerCase();
    if (!t) continue;
    if (t === "all" || t === "*") ALL_TYPE_TAGS.forEach((x) => out.add(x));
    else if (ALL_TYPE_TAGS.includes(t)) out.add(t);
    else return null;
  }
  return out.size ? out : null;
}
function checkBuiltLib(fs, pathMod, libPath, wantedTypes) {
  if (!fs?.statSync || !pathMod?.dirname) return "ok";
  const zigOut = pathMod.dirname(pathMod.dirname(libPath));
  if (pathMod.basename(zigOut) !== "zig-out") return "ok";
  if (wantedTypes) {
    let record = "";
    try {
      record = String(fs.readFileSync(pathMod.join(zigOut, "lib", "libjabr.types"))).trim();
    } catch {
      return "norecord";
    }
    const built = record ? typeSet(record) : new Set(ALL_TYPE_TAGS);
    const wanted = typeSet(wantedTypes);
    if (!built || !wanted || [...wanted].some((t) => !built.has(t))) return "types";
  }
  const native = pathMod.dirname(zigOut);
  const sources = [pathMod.join(native, "build.zig"), pathMod.join(native, "include", "jabr.h")];
  if (!sources.every((f) => fs.existsSync(f))) return "ok";
  const walk = (dir) => {
    let entries = [];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      const full = pathMod.join(dir, e.name);
      if (e.isDirectory()) walk(full);
      else if (e.name.endsWith(".zig")) sources.push(full);
    }
  };
  walk(pathMod.join(native, "src"));
  try {
    const libTime = fs.statSync(libPath).mtimeMs;
    if (sources.some((f) => fs.statSync(f).mtimeMs > libTime)) return "stale";
  } catch {
    return "stale";
  }
  return "ok";
}
function envValue(value) {
  return String(value ?? "").trim() || void 0;
}
async function defaultNativeTrees(fs, pathMod) {
  const base = moduleBaseUrl();
  const layout = /\/typescript\/(dist|src)\/$/;
  if (!base || base.protocol !== "file:" || !layout.test(base.pathname)) return [];
  try {
    const root = await fileUrlToPath(new URL("../../", base));
    const native = pathMod?.join ? pathMod.join(root, "native") : `${root}/native`;
    return isJabrNativeDir(fs, pathMod, native) ? [native] : [];
  } catch {
    return [];
  }
}
async function autoBuildNative(options, force = false) {
  const g = globalThis;
  const env = g.process?.env ?? {};
  const nativeDirEnv = String(env.JABR_NATIVE_DIR ?? "").trim() || void 0;
  const zig = options.zig ?? envValue(env.JABR_ZIG);
  const rawTypes = options.types ?? env.JABR_TYPES;
  const types = rawTypes && String(rawTypes).trim() ? String(rawTypes) : "all";
  const fs = await importNodeFs();
  if (!fs) return null;
  const pathMod = await importNodePath();
  const candidates = nativeDirEnv ? [nativeDirEnv] : await defaultNativeTrees(fs, pathMod);
  const isNativeDir = (dir2) => isJabrNativeDir(fs, pathMod, dir2);
  const dir = candidates.find(isNativeDir);
  if (dir === void 0) return null;
  try {
    return await runZigBuild(zig, dir, types, force);
  } catch (err) {
    if (err instanceof NativeUnavailable) return null;
    if (err instanceof RequestedZigError) throw err;
    let failure = `building libjabr in ${dir} failed: ${String(err?.message ?? err)}`;
    if (nativeDirEnv) failure = `JABR_NATIVE_DIR=${nativeDirEnv}: ${failure}`;
    throw new JabrError(
      `${failure} (fix the build, load with target: "frontend" to use the bundled WASM module, or set JABR_AUTO_BUILD=0 to skip building)`
    );
  }
}
async function zigTooOld(zig) {
  try {
    const spec = "node:child_process";
    const { spawnSync } = await import(
      /* @vite-ignore */
      spec
    );
    const res = spawnSync(zig, ["version"], { encoding: "utf8", timeout: 1e4 });
    const version = String(res.stdout ?? "").trim();
    const m = /^(\d+)\.(\d+)/.exec(version);
    if (m && Number(m[1]) === 0 && Number(m[2]) < 17)
      return ` (Jabr requires Zig 0.17 or newer, but ${zig} is version ${version}; set JABR_ZIG to a newer Zig)`;
  } catch {
  }
  return "";
}
var RequestedZigError = class extends JabrError {
};
function powershellPath(env) {
  const root = env.SystemRoot ?? env.SYSTEMROOT ?? env.windir;
  if (!root) {
    throw new JabrError(
      "SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be found; set JABR_ZIG to a Zig 0.17+ binary"
    );
  }
  return `${root}\\System32\\WindowsPowerShell\\v1.0\\powershell.exe`;
}
async function pinnedZig(nativeDir) {
  const fs = await importNodeFs();
  const pm = await importNodePath();
  const win = detectOs() === "win32";
  const script = pm.join(nativeDir, "tools", win ? "fetch-zig.ps1" : "fetch-zig.sh");
  if (!fs?.existsSync(script)) {
    throw new JabrError(
      `${script}, which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary`
    );
  }
  const spec = "node:child_process";
  const { spawn } = await import(
    /* @vite-ignore */
    spec
  );
  const [cmd, args] = win ? [
    powershellPath(globalThis.process?.env ?? {}),
    ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script]
  ] : (
    // /bin/sh, not `sh` looked up on a PATH that may hold "." or an empty entry.
    ["/bin/sh", [script]]
  );
  const res = await new Promise((resolve, reject) => {
    let child;
    try {
      child = spawn(cmd, args, { stdio: ["ignore", "pipe", "inherit"] });
    } catch (err) {
      reject(new JabrError(`could not run ${script}: ${String(err?.message ?? err)}`));
      return;
    }
    const chunks = [];
    child.stdout?.setEncoding("utf8");
    child.stdout?.on("data", (c) => chunks.push(c));
    child.on(
      "error",
      (err) => reject(new JabrError(`could not run ${script}: ${String(err?.message ?? err)}`))
    );
    child.on("close", (status) => resolve({ status, stdout: chunks.join("") }));
  });
  if (res.status === 3) return void 0;
  const lines = String(res.stdout ?? "").trim().split(/\r?\n/);
  const found = lines[lines.length - 1]?.trim();
  if (res.status !== 0 || !found) {
    throw new JabrError(
      "getting the pinned Zig failed (see the fetch-zig messages above); set JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use `zig` on PATH"
    );
  }
  let isFile = false;
  try {
    isFile = pm.isAbsolute(found) && fs.statSync(found).isFile();
  } catch {
    isFile = false;
  }
  if (!isFile) {
    throw new JabrError(
      `${script} printed ${JSON.stringify(found)}, which is not an absolute path to a file`
    );
  }
  return found;
}
async function pathLookup(name) {
  const fs = await importNodeFs();
  const pm = await importNodePath();
  if (!fs || !pm?.win32 || !pm?.posix) return void 0;
  const win = detectOs() === "win32";
  const env = globalThis.process?.env ?? {};
  const exts = win && !/\.(exe|com|bat|cmd)$/i.test(name) ? [".exe", ".com"] : [""];
  const raw = String(env.PATH ?? (win ? env.Path : void 0) ?? "");
  for (const entry of raw.split(win ? ";" : ":")) {
    const dir = win ? entry.trim().replace(/^"(.*)"$/, "$1") : entry;
    const paths = win ? pm.win32 : pm.posix;
    if (!dir || !paths.isAbsolute(dir)) continue;
    for (const ext of exts) {
      const p = paths.join(dir, name + ext);
      try {
        if (!fs.statSync(p).isFile()) continue;
        if (!win) fs.accessSync(p, fs.constants.X_OK);
        return p;
      } catch {
      }
    }
  }
  return void 0;
}
async function runZigBuild(requestedZig, nativeDir, types, force = false) {
  const set = typeSet(types);
  if (!set) throw new InvalidArgument(`invalid scalar type list ${JSON.stringify(types)}`);
  const fs = await importNodeFs();
  const pathMod = await importNodePath();
  if (!fs || !pathMod?.resolve) throw new JabrError("building libjabr needs node:fs and node:path");
  const prefix = pathMod.resolve(nativeDir, "zig-out");
  return withBuildLock(prefix, async () => {
    if (!force) {
      const lib = installedLib(fs, pathMod, nativeDir);
      if (lib && checkBuiltLib(fs, pathMod, lib, types) === "ok") return lib;
    }
    return zigBuildLib(requestedZig, nativeDir, set);
  });
}
var BUILD_QUEUE = /* @__PURE__ */ Symbol.for("jabr.buildQueue");
async function withBuildLock(prefix, fn) {
  const g = globalThis;
  const previous = g[BUILD_QUEUE] ?? Promise.resolve();
  let done;
  g[BUILD_QUEUE] = new Promise((resolve) => done = resolve);
  try {
    await previous;
    const unlock = await lockBuildPrefix(prefix);
    try {
      return await fn();
    } finally {
      unlock();
    }
  } finally {
    done();
  }
}
var lockApi = null;
function buildLockApi(koffi, os) {
  if (lockApi) return lockApi;
  if (os === "win32") {
    const k32 = koffi.load("kernel32.dll");
    lockApi = {
      win: {
        CreateFileW: k32.func(
          "intptr_t __stdcall CreateFileW(const char16_t *name, uint32_t access, uint32_t share, void *security, uint32_t disposition, uint32_t flags, intptr_t templ)"
        ),
        // The OVERLAPPED argument is passed as a zeroed buffer (offset 0).
        LockFileEx: k32.func(
          "int __stdcall LockFileEx(intptr_t file, uint32_t flags, uint32_t reserved, uint32_t lenLow, uint32_t lenHigh, void *overlapped)"
        ),
        CloseHandle: k32.func("int __stdcall CloseHandle(intptr_t h)"),
        GetLastError: k32.func("uint32_t __stdcall GetLastError()")
      }
    };
    return lockApi;
  }
  const names = os === "darwin" ? ["/usr/lib/libSystem.B.dylib", "libSystem.B.dylib"] : ["libc.so.6", "libc.so", "libc.so.7"];
  let libc = null;
  const errors = [];
  for (const name of names) {
    try {
      libc = koffi.load(name);
      break;
    } catch (err) {
      errors.push(`${name}: ${String(err?.message ?? err)}`);
    }
  }
  if (!libc) throw new Error(`could not load the C library (${errors.join("; ")})`);
  const offT = os === "linux" || os === "android" ? "long" : "int64_t";
  lockApi = {
    posix: {
      lockf: libc.func(`int lockf(int fd, int cmd, ${offT} len)`),
      flock: libc.func("int flock(int fd, int op)")
    }
  };
  return lockApi;
}
function callAsync(f, ...args) {
  return new Promise(
    (resolve, reject) => f.async(...args, (err, res) => err ? reject(err) : resolve(res))
  );
}
async function lockBuildPrefix(prefix) {
  const g = globalThis;
  const fs = await importNodeFs();
  const pathMod = await importNodePath();
  const file = pathMod.join(prefix, ".jabr-build.lock");
  const fail = (why) => {
    throw new JabrError(
      `cannot take the build lock ${file}, which keeps concurrent libjabr builds apart: ${why}`
    );
  };
  let koffi;
  try {
    koffi = (await (await Promise.resolve().then(() => (init_abi(), abi_exports))).getKoffi()).koffi;
  } catch (err) {
    fail(`it needs Koffi (npm/pnpm/yarn/bun add koffi): ${String(err?.message ?? err)}`);
  }
  const os = detectOs();
  let api;
  try {
    api = buildLockApi(koffi, os);
    fs.mkdirSync(prefix, { recursive: true });
  } catch (err) {
    return fail(String(err?.message ?? err));
  }
  const waiting = () => {
    const line = `jabr: waiting for another build in ${prefix}
`;
    if (g.process?.stderr?.write) g.process.stderr.write(line);
    else g.console?.error?.(line.trimEnd());
  };
  const poll = !!g.Bun;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  if (api.win) {
    const w = api.win;
    const GENERIC_READ_WRITE = 3221225472;
    const SHARE_READ_WRITE = 1 | 2;
    const OPEN_ALWAYS = 4;
    const LOCKFILE_FAIL_IMMEDIATELY = 1;
    const LOCKFILE_EXCLUSIVE_LOCK = 2;
    const ERROR_LOCK_VIOLATION = 33;
    const h = w.CreateFileW(file, GENERIC_READ_WRITE, SHARE_READ_WRITE, null, OPEN_ALWAYS, 128, 0);
    if (Number(h) === -1) fail(`CreateFileW failed (error ${w.GetLastError()})`);
    const overlapped = new Uint8Array(32);
    const lock = (flags) => w.LockFileEx(h, flags, 0, 1, 0, overlapped);
    try {
      if (!lock(LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY)) {
        waiting();
        if (poll) {
          for (; ; ) {
            await sleep(200);
            if (lock(LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY)) break;
            const again = w.GetLastError();
            if (again !== ERROR_LOCK_VIOLATION) fail(`LockFileEx failed (error ${again})`);
          }
        } else if (!await callAsync(w.LockFileEx, h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, overlapped)) {
          fail("LockFileEx failed");
        }
      }
    } catch (err) {
      w.CloseHandle(h);
      throw err;
    }
    return () => void w.CloseHandle(h);
  }
  const { lockf, flock } = api.posix;
  const F_LOCK = 1;
  const F_TLOCK = 2;
  const LOCK_EX = 2;
  const LOCK_NB = 4;
  const errno = koffi.os?.errno ?? {};
  const busy = (e) => e === errno.EACCES || e === errno.EAGAIN;
  let announced = false;
  const acquire = async (name, tryLock, blockLock) => {
    if (tryLock() === 0) return;
    const e = koffi.errno();
    if (!busy(e)) fail(`${name} failed (errno ${e})`);
    if (!announced) waiting();
    announced = true;
    if (poll) {
      for (; ; ) {
        await sleep(200);
        if (tryLock() === 0) return;
        const again = koffi.errno();
        if (!busy(again)) fail(`${name} failed (errno ${again})`);
      }
    } else if (await blockLock() !== 0) {
      fail(`${name} failed (errno ${koffi.errno()})`);
    }
  };
  const open = (path) => {
    try {
      return fs.openSync(path, fs.constants.O_RDWR | fs.constants.O_CREAT, 432);
    } catch (err) {
      return fail(String(err?.message ?? err));
    }
  };
  const threadFd = open(pathMod.join(prefix, ".jabr-build-threads.lock"));
  let fd = -1;
  try {
    await acquire(
      "flock",
      () => flock(threadFd, LOCK_EX | LOCK_NB),
      () => callAsync(flock, threadFd, LOCK_EX)
    );
    fd = open(file);
    await acquire(
      "lockf",
      () => lockf(fd, F_TLOCK, 1),
      () => callAsync(lockf, fd, F_LOCK, 1)
    );
  } catch (err) {
    if (fd >= 0) fs.closeSync(fd);
    fs.closeSync(threadFd);
    throw err;
  }
  return () => {
    fs.closeSync(fd);
    fs.closeSync(threadFd);
  };
}
function installedLib(fs, pathMod, nativeDir) {
  const os = detectOs();
  const names = os === "win32" ? ["jabr.dll", "libjabr.dll"] : os === "darwin" ? ["libjabr.dylib", "libjabr.so"] : ["libjabr.so"];
  const sub = os === "win32" ? "bin" : "lib";
  for (const name of names) {
    const p = pathMod.resolve(nativeDir, "zig-out", sub, name);
    if (fs.existsSync(p)) return p;
  }
  return null;
}
async function zigBuildLib(requestedZig, nativeDir, set) {
  const g = globalThis;
  const explicitZig = requestedZig !== void 0;
  let zig = requestedZig ?? await pinnedZig(nativeDir) ?? "zig";
  const pathZig = !explicitZig && zig === "zig";
  if (/[\\/]/.test(zig)) {
    const pm = await importNodePath();
    if (pm?.resolve) zig = pm.resolve(zig);
  }
  try {
    const fsMod = await importNodeFs();
    const pm = await importNodePath();
    const sub = detectOs() === "win32" ? "bin" : "lib";
    const installed = fsMod && pm?.join && nativeLibNames().some((n) => fsMod.existsSync(pm.join(nativeDir, "zig-out", sub, n)));
    if (installed) {
      const record = String(
        fsMod.readFileSync(pm.join(nativeDir, "zig-out", "lib", "libjabr.types"))
      ).trim();
      const have = record ? typeSet(record) : new Set(ALL_TYPE_TAGS);
      have?.forEach((t) => set.add(t));
    }
  } catch {
  }
  const args = ["build", "lib", `-Dtypes=${ALL_TYPE_TAGS.filter((t) => set.has(t)).join(",")}`];
  const buildStart = /* @__PURE__ */ new Date();
  let status = 1;
  let detail = "";
  const notInstalled = (err) => {
    const absent = err?.code === "ENOENT" || err?.name === "NotFound";
    if (pathZig && absent)
      throw new NativeUnavailable(`Zig is not installed (${String(err?.message ?? err)})`);
    const message = `could not run Zig '${zig}': ${String(err?.message ?? err)}`;
    throw explicitZig ? new RequestedZigError(message) : new JabrError(message);
  };
  if (!/[\\/]/.test(zig)) {
    const onPath = await pathLookup(zig);
    if (!onPath) {
      notInstalled(Object.assign(new Error(`${zig} was not found on PATH`), { code: "ENOENT" }));
    }
    zig = onPath;
  }
  if (g.Bun?.spawn) {
    let proc;
    try {
      proc = g.Bun.spawn([zig, ...args], {
        cwd: nativeDir,
        stdout: "ignore",
        stderr: "pipe"
      });
    } catch (err) {
      notInstalled(err);
    }
    const [errText, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited]);
    status = code;
    detail = String(errText ?? "").trim().slice(-2e3);
  } else if (g.Deno?.Command) {
    const cmd = new g.Deno.Command(zig, { args, cwd: nativeDir, stdout: "null", stderr: "piped" });
    let out;
    try {
      out = await cmd.output();
    } catch (err) {
      notInstalled(err);
    }
    status = out.code;
    detail = new TextDecoder().decode(out.stderr ?? new Uint8Array()).trim().slice(-2e3);
  } else {
    const spec = "node:child_process";
    const { spawn } = await import(
      /* @vite-ignore */
      spec
    );
    const res = await new Promise(
      (resolve) => {
        let child;
        try {
          child = spawn(zig, args, { cwd: nativeDir, stdio: ["ignore", "ignore", "pipe"] });
        } catch (error) {
          resolve({ error, status: null, stderr: "" });
          return;
        }
        let tail = "";
        child.stderr?.setEncoding("utf8");
        child.stderr?.on("data", (c) => {
          tail = (tail + c).slice(-8e3);
        });
        child.on("error", (error) => resolve({ error, status: null, stderr: tail }));
        child.on("close", (status2) => resolve({ status: status2, stderr: tail }));
      }
    );
    if (res.error) notInstalled(res.error);
    status = res.status ?? 1;
    detail = res.stderr.trim().slice(-2e3);
  }
  if (status !== 0) {
    throw new JabrError(
      `\`${zig} ${args.join(" ")}\` failed in ${nativeDir} (exit code ${status})` + await zigTooOld(zig) + (detail ? `: ${detail}` : "")
    );
  }
  const fs = await importNodeFs();
  const pathMod = await importNodePath();
  const lib = installedLib(fs, pathMod, nativeDir);
  if (lib) {
    try {
      fs.utimesSync(lib, buildStart, buildStart);
    } catch {
    }
    return lib;
  }
  throw new JabrError(`\`${zig} build lib\` succeeded but produced no libjabr in ${nativeDir}`);
}

// typescript/src/index.ts
init_errors();
init_types();
// Annotate the CommonJS export names for ESM import in node:
0 && (module.exports = {
  BLAS,
  CholeskyFactor,
  ColMajorMatrix,
  ConvergenceError,
  DenseFactorization,
  DimensionMismatch,
  EigenFactor,
  InvalidArgument,
  InvalidThreadCount,
  Jabr,
  JabrError,
  JabrMatrix,
  JabrVector,
  LDLTFactor,
  LQFactor,
  LUFactor,
  LinAlgError,
  MatrixLike,
  NativeUnavailable,
  NumpyAPI,
  NumpyLinalgAPI,
  OpView,
  OutOfMemory,
  PackedHermitian,
  PackedMatrix,
  PackedSymmetric,
  PackedTriangular,
  PosDefError,
  QRFactor,
  RowMajorMatrix,
  SUPPORTED_DTYPES,
  SVDFactor,
  SingularError,
  SparseCSC,
  SparseCholeskyFactor,
  SparseFactorization,
  SparseLDLTFactor,
  SparseLUFactor,
  SparseMatrixCSC,
  SparseQRFactor,
  SymmetricView,
  TriangularView,
  Workspace,
  allocateMatrix,
  allocateVector,
  componentBytes,
  components,
  createJabr,
  elementBytes,
  initJabr,
  isComplex,
  isJabrVector,
  isMatrixLike,
  isPacked,
  loadJabr,
  makeOpView,
  materializeMatrixLike,
  matrixFromFlat,
  matrixFromNested,
  matrixFromRef,
  ndarray,
  packedLength,
  promoteDtype,
  realBytes,
  realDtype,
  statusName,
  toComplex
});
//# sourceMappingURL=index.cjs.map
