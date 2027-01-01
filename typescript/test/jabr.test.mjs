import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

import {
  loadJabr,
  createJabr,
  Jabr,
  RowMajorMatrix,
  ColMajorMatrix,
  JabrError,
  InvalidArgument,
  DimensionMismatch,
  PosDefError,
  SingularError,
  packedLength,
  SparseMatrixCSC,
  SparseCSC,
  SparseCholeskyFactor,
  SparseLDLTFactor,
  SparseLUFactor,
  SparseQRFactor,
  JabrVector,
} from "jabr";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..", "..");

function nativeLibPath() {
  if (process.env.JABR_LIB && fs.existsSync(process.env.JABR_LIB)) return process.env.JABR_LIB;
  const names =
    process.platform === "win32"
      ? ["jabr.dll", "libjabr.dll"]
      : process.platform === "darwin"
        ? ["libjabr.dylib", "libjabr.so"]
        : ["libjabr.so"];
  for (const dir of [
    path.join(repoRoot, "native", "zig-out", "lib"),
    path.join(repoRoot, "native", "zig-out", "bin"),
  ]) {
    for (const name of names) {
      const p = path.join(dir, name);
      if (fs.existsSync(p)) return p;
    }
  }
  return null;
}

const close = (a, b, tol = 1e-10) => assert.ok(Math.abs(a - b) <= tol, `${a} !~= ${b}`);
function closeArray(got, want, tol = 1e-10) {
  assert.equal(got.length, want.length);
  for (let i = 0; i < got.length; i++) {
    if (Array.isArray(want[i])) closeArray(got[i], want[i], tol);
    else close(got[i], want[i], tol);
  }
}

for (const target of ["frontend", "backend"]) {
  const lib = target === "backend" ? nativeLibPath() : null;
  const skip = target === "backend" && !lib && process.env.JABR_REQUIRE_BACKEND !== "1";
  if (skip) {
    test("backend native C ABI (skipped: build libjabr or set JABR_LIB)", { skip: true }, () => {});
    continue;
  }

  test(`${target}: loading and basic matrix operations`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    assert.equal(jabr.target, target);
    assert.equal(jabr.version, 4);
    assert.ok(jabr.hasType("f64"));
    assert.ok(jabr.hasTypes.includes("f64"));

    const A = jabr.rowMajor([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    const B = jabr.colMajor([
      [1, 0],
      [0, 1],
      [1, 1],
    ]);
    assert.ok(A instanceof RowMajorMatrix);
    assert.ok(B instanceof ColMajorMatrix);
    assert.deepEqual(A.shape, [2, 3]);
    assert.equal(A.get(1, 2), 6);
    A.set(1, 2, 7);
    assert.equal(A.get(1, 2), 7);
    A.set(1, 2, 6);

    const C = jabr.mul(A, B);
    assert.deepEqual(C.toArray(), [
      [4, 5],
      [10, 11],
    ]);
    closeArray(jabr.mul(A, A.transpose()).toArray(), [
      [14, 32],
      [32, 77],
    ]);
    closeArray(A.mul(B).toArray(), [
      [4, 5],
      [10, 11],
    ]);

    // mulInto: C = 2 A B + C.
    jabr.mulInto(C, A, B, 2, 1);
    closeArray(C.toArray(), [
      [12, 15],
      [30, 33],
    ]);

    // Flat typed-array wrapping, padded leading dimension, and views.
    const rowData = new Float64Array([1, 2, 3, 0, 4, 5, 6]);
    const padded = jabr.rowMajor(rowData, 2, 3, { ld: 4 });
    assert.equal(padded.ld, 4);
    assert.equal(padded.get(1, 0), 4);
    assert.equal(padded.storage().buffer, rowData.buffer);
    assert.equal(padded.storage().length, 7);

    // Vector product and triangular solve through views.
    const b = jabr.vector([1, 1, 1]);
    assert.deepEqual(A.mul(b).toArray(), [6, 15]);
    const L = jabr.lower(
      jabr.rowMajor([
        [2, 0, 0],
        [1, 1, 0],
        [0, 3, 4],
      ]),
    );
    const X = jabr.ldiv(
      L,
      jabr.rowMajor([
        [1, 0],
        [0, 1],
        [1, 1],
      ]),
    );
    closeArray(X.toArray(), [
      [0.5, 0],
      [-0.5, 1],
      [0.625, -0.5],
    ]);

    // Symmetric / Hermitian views use only the selected triangle.
    const S = jabr.symmetric(
      jabr.rowMajor([
        [2, 1],
        [99, 3],
      ]),
      "U",
    );
    resetViewTest(S, jabr);
    const packed = jabr.packedSymmetric(
      [
        [4, 1],
        [1, 3],
      ],
      { uplo: "L" },
    );
    assert.equal(packed.storage().length, packedLength(2));
    assert.equal(packed.length, 4);
    jabr.rankUpdate(packed, [1, 2]);
    assert.deepEqual(packed.toArray(), [
      [5, 3],
      [3, 7],
    ]);
    assert.equal(
      jabr
        .mul(packed, jabr.vector([1, 1]))
        .toArray()
        .join(","),
      "8,10",
    );

    // f32 works too (mixed types promote to f64).
    const F = jabr.rowMajor(
      [
        [1, 2],
        [3, 4],
      ],
      { dtype: "f32" },
    );
    assert.equal(F.dtype, "f32");
    const G = jabr.rowMajor(
      [
        [1, 0],
        [0, 1],
      ],
      { dtype: "f64" },
    );
    assert.equal(F.mul(G).dtype, "f64");
  });

  test(`${target}: factorizations and solves`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const A = jabr.rowMajor([
      [4, 1],
      [1, 3],
    ]);
    const b = jabr.vector([1, 2]);
    const x = jabr.ldiv(A, b);
    closeArray(jabr.mul(A, x).toArray(), [1, 2]);

    const F = jabr.cholesky(A);
    assert.equal(F.issuccess, true);
    const Xnested = F.solve([
      [1, 0],
      [0, 1],
    ]);
    closeArray(jabr.mul(A, Xnested).toArray(), [
      [1, 0],
      [0, 1],
    ]);
    assert.equal(F.info, 0);
    closeArray(F.L.toArray(), [
      [2, 0],
      [0.5, Math.sqrt(11) / 2],
    ]);
    close(F.det(), 11, 1e-10);
    close(F.logdet(), Math.log(11), 1e-10);
    closeArray(F.solve(b).toArray(), x.toArray());

    // Not positive definite with check=false records info; check=true throws.
    const bad = jabr.rowMajor([
      [-1, 0],
      [0, 1],
    ]);
    const badF = jabr.cholesky(bad, { check: false });
    assert.equal(badF.info, 1);
    assert.equal(badF.issuccess, false);
    assert.throws(() => jabr.cholesky(bad), PosDefError);

    const FL = jabr.ldlt(A);
    closeArray(FL.reconstruct().toArray(), A.toArray());
    closeArray(FL.solve(b).toArray(), x.toArray());
    close(FL.det(), 11, 1e-10);
    assert.deepEqual(FL.p, [0, 1]);

    // Bunch-Kaufman 2x2 pivot.
    const H = jabr.rowMajor([
      [0, 1, 0],
      [1, 0, 0],
      [0, 0, 1],
    ]);
    const FH = jabr.ldlt(H, { pivot: true });
    assert.equal(FH.block2[0], true);
    closeArray(FH.reconstruct().toArray(), H.toArray());

    const X = jabr.rowMajor([
      [2, 1, 0],
      [4, 3, 1],
      [1, 0, -4],
    ]);
    const FLU = jabr.lu(X);
    closeArray(FLU.reconstruct().toArray(), X.toArray());
    const bx = jabr.vector([1, 2, 3]);
    closeArray(jabr.mul(X, FLU.solve(bx)).toArray(), bx.toArray());

    const FQ = jabr.qr(X);
    closeArray(FQ.reconstruct().toArray(), X.toArray());
    closeArray(jabr.mul(X, FQ.solve(bx)).toArray(), bx.toArray());
    const FQP = jabr.qr(X, { pivot: true });
    assert.equal(FQP.p.length, 3);
    closeArray(FQP.reconstruct().toArray(), X.toArray());

    const FLQ = jabr.lq(X);
    closeArray(FLQ.reconstruct().toArray(), X.toArray());
    closeArray(jabr.mul(X, FLQ.solve(bx)).toArray(), bx.toArray());

    // Triangular right solve and general dense right divide.
    const U = jabr.upper(
      jabr.rowMajor([
        [2, 1, 0],
        [0, 3, 1],
        [0, 0, 4],
      ]),
    );
    const B = jabr.rowMajor([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    const R = jabr.rdiv(B, U.transpose());
    closeArray(jabr.mul(R, U.transpose()).toArray(), B.toArray());
    const Y = jabr.rdiv(B, X);
    closeArray(jabr.mul(Y, X).toArray(), B.toArray());
  });

  test(`${target}: eigen and SVD`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const S = jabr.rowMajor([
      [4, 1, 2],
      [1, 3, 0],
      [2, 0, 5],
    ]);
    const E = jabr.eigen(jabr.symmetric(S));
    assert.equal(E.hermitian, true);
    const vals = E.values;
    assert.ok(vals[0] < vals[1] && vals[1] < vals[2]);
    closeArray(E.reconstruct().toArray(), S.toArray(), 1e-12);
    const [values, vectors] = E;
    assert.equal(values.length, 3);
    assert.equal(vectors.rows, 3);
    closeArray(jabr.eigvals(S, { hermitian: true }), vals, 1e-12);
    closeArray(jabr.LinearAlgebra.eigvals(jabr.symmetric(S, "L")), vals, 1e-12);
    // A plain matrix uses the general solver (complex eigenpairs).
    const G = jabr.eigen(
      jabr.rowMajor([
        [0, -1],
        [1, 0],
      ]),
    );
    assert.equal(G.hermitian, false);
    assert.equal(G.vectors.dtype, "c64");
    close(Math.abs(G.values[0].im), 1, 1e-12);
    const B = jabr.rowMajor([
      [3, 0],
      [4, 5],
      [0, 0],
    ]);
    const F = jabr.svd(B);
    assert.equal(F.full, false);
    assert.equal(F.U.rows, 3);
    assert.equal(F.U.cols, 2);
    closeArray(F.S, [Math.sqrt(45), Math.sqrt(5)], 1e-12);
    closeArray(F.reconstruct().toArray(), B.toArray(), 1e-12);
    closeArray(F.V.toArray(), F.Vt.transpose().toArray(), 1e-12);
    const Ff = jabr.svd(B, { full: true });
    assert.equal(Ff.U.cols, 3);
    closeArray(Ff.reconstruct().toArray(), B.toArray(), 1e-12);
    closeArray(jabr.svdvals(B), F.S, 1e-12);
    close(jabr.norm(B, 2), Math.sqrt(45), 1e-12);
    const C = jabr.rowMajor(
      [
        [
          { re: 2, im: 0 },
          { re: 1, im: 1 },
        ],
        [
          { re: 1, im: -1 },
          { re: 3, im: 0 },
        ],
      ],
      { dtype: "c64" },
    );
    closeArray(jabr.eigvals(jabr.hermitian(C)), [1, 4], 1e-12);
    // A complex symmetric (non-Hermitian) view cannot use the Hermitian solver.
    assert.throws(() => jabr.eigen(jabr.symmetric(C), { hermitian: true }), /non-Hermitian/);
    assert.equal(jabr.eigen(jabr.symmetric(C)).hermitian, false);
    closeArray(jabr.svdvals(C), [4, 1], 1e-12);
    const f32 = jabr.eigvals(
      jabr.symmetric(
        jabr.rowMajor(
          [
            [2, 1],
            [1, 2],
          ],
          { dtype: "f32" },
        ),
      ),
    );
    closeArray(f32, [1, 3], 1e-5);
    assert.throws(() => jabr.eigen(S, { hermitian: 1 }), JabrError);
    assert.throws(() => jabr.eigen(B), DimensionMismatch);
    assert.equal(jabr.eigvals(jabr.zeros(0, 0)).length, 0);
    assert.equal(jabr.svdvals(jabr.zeros(0, 3)).length, 0);
  });

  test(`${target}: BLAS namespace and explicit BLAS-3 sugar`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const B = jabr.BLAS;
    assert.equal(B.dot([1, 2, 3], [4, 5, 6]), 32);
    assert.equal(B.dotu([1, 2, 3], [4, 5, 6]), 32);
    assert.equal(B.nrm2([3, 4]), 5);
    assert.equal(B.asum([1, -2, 3]), 6);
    assert.equal(B.iamax([1, -5, 2]), 2);
    const y = B.axpy(2, [1, 2, 3], [1, 1, 1]);
    assert.deepEqual(y.toArray(), [3, 5, 7]);

    const A = jabr.rowMajor([
      [1, 2],
      [3, 4],
    ]);
    assert.deepEqual(B.gemv("N", 1, A, [1, 1]).toArray(), [3, 7]);
    const C = B.gemm("N", "T", A, A);
    assert.deepEqual(C.toArray(), [
      [5, 11],
      [11, 25],
    ]);
    const S = B.syrk("L", "N", 1, A);
    assert.deepEqual(S.toArray(), [
      [5, 0],
      [11, 25],
    ]);
    const T = B.trsm(
      "L",
      "L",
      "N",
      "N",
      1,
      jabr.lower(
        jabr.rowMajor([
          [2, 0],
          [1, 1],
        ]),
      ),
      jabr.rowMajor([
        [2, 0],
        [0, 2],
      ]),
    );
    closeArray(T.toArray(), [
      [1, 0],
      [-1, 2],
    ]);

    // Explicit sugar with options.
    const Cs = jabr.zeros(2, 2, { dtype: "f64" });
    jabr.syrkInto(Cs, A, { uplo: "L" });
    assert.deepEqual(Cs.toArray(), [
      [5, 0],
      [11, 25],
    ]);
    const G = jabr.gemm(A, A.transpose(), { alpha: 2 });
    assert.deepEqual(G.toArray(), [
      [10, 22],
      [22, 50],
    ]);
    const Tm = jabr.trmm(
      jabr.lower(
        jabr.rowMajor([
          [2, 0],
          [1, 1],
        ]),
      ),
      jabr.rowMajor([
        [1, 0],
        [0, 1],
      ]),
    );
    assert.deepEqual(Tm.toArray(), [
      [2, 0],
      [1, 1],
    ]);
  });

  test(`${target}: errors and workspaces`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    assert.throws(
      () => jabr.mul(jabr.rowMajor([[1, 2]]), jabr.rowMajor([[1, 2]])),
      DimensionMismatch,
    );
    assert.throws(() => jabr.zeros(2, 3).get(5, 0), RangeError);
    const singular = jabr.rowMajor([
      [1, 2],
      [2, 4],
    ]);
    assert.throws(() => jabr.lu(singular), SingularError);
    const F = jabr.lu(singular, { check: false });
    assert.equal(F.info, 2);
    assert.equal(F.issuccess, false);

    const ws = new jabr.Workspace("f64", 2);
    const A = jabr.rowMajor([
      [1, 2],
      [3, 4],
    ]);
    const C = jabr.zeros(2, 2);
    jabr.gemmInto(C, A, A, { ws, threads: 2 });
    assert.deepEqual(C.toArray(), [
      [7, 10],
      [15, 22],
    ]);
    assert.throws(() => jabr.gemmInto(C, A, A, { ws, threads: 3 }), /workspace max_threads/);
    ws.close();
    assert.equal(ws.closed, true);
    assert.throws(() => jabr.gemmInto(C, A, A, { ws }), /closed/);
    assert.equal(jabr.BLAS.get_num_threads(), 1);
    jabr.BLAS.set_num_threads(2);
    assert.equal(jabr.BLAS.get_num_threads(), 2);
    jabr.BLAS.set_num_threads(1);
  });

  test(`${target}: sparse direct factorizations`, async (t) => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    if (jabr.isWasi) {
      const exports = jabr._abi?.runtime?.exports;
      if (typeof exports?.jabr_f64_sparse_cholesky_factor !== "function") {
        t.skip("bundled jabr.wasm lacks sparse factor exports (rebuild with Zig 0.17+)");
        return;
      }
    }
    if (!jabr.hasType("f64")) {
      t.skip("sparse f64 kernels are not available in this build");
      return;
    }

    assert.equal(SparseCSC, SparseMatrixCSC);

    // 3x3 SPD matrix A = [[4, 1, 0], [1, 3, 1], [0, 1, 2]].
    const spdA = jabr.rowMajor([
      [4, 1, 0],
      [1, 3, 1],
      [0, 1, 2],
    ]);
    const colptr = [0, 2, 5, 7];
    const rowval = [0, 1, 0, 1, 2, 1, 2];
    const values = [4, 1, 1, 3, 1, 1, 2];
    const S = new SparseMatrixCSC(3, 3, colptr, rowval, values);
    assert.ok(S.colptr instanceof Uint32Array);
    assert.ok(S.rowval instanceof Uint32Array);
    assert.ok(S.values instanceof Float64Array);
    assert.equal(S.data, S.values);
    assert.equal(S.nnz, 7);
    assert.equal(S.dtype, "f64");
    assert.deepEqual(Array.from(S.rowval), rowval);
    assert.deepEqual(S.toArray(), spdA.toArray());
    assert.equal(S.get(1, 1), 3);
    assert.equal(S.get(0, 2), 0);
    closeArray(SparseMatrixCSC.fromDense(spdA).toArray(), spdA.toArray());

    // Non-canonical rows (unsorted or duplicate) are rejected naming
    // canonicalizeCSC, which sorts and sums duplicates into a new matrix.
    for (const bad of [
      [1, 0, 2, 1, 0, 2, 1],
      [0, 0, 0, 1, 2, 1, 2],
    ]) {
      assert.throws(
        () => new SparseMatrixCSC(3, 3, [0, 2, 5, 7], bad, [1, 4, 1, 3, 1, 2, 1]),
        (e) => e instanceof InvalidArgument && /canonicalizeCSC/.test(e.message),
      );
    }
    const rawRows = [1, 0, 0, 2, 1, 0, 2, 1];
    const canon = jabr.canonicalizeCSC(3, 3, [0, 3, 6, 8], rawRows, [1, 3, 1, 1, 3, 1, 2, 1]);
    assert.deepEqual(rawRows, [1, 0, 0, 2, 1, 0, 2, 1]);
    assert.deepEqual(Array.from(canon.rowval), rowval);
    assert.deepEqual(canon.toArray(), spdA.toArray());
    // Exact typed arrays are wrapped without copying.
    const tcp = Uint32Array.from(colptr);
    const trv = Uint32Array.from(rowval);
    const tvx = Float64Array.from(values);
    const wrapped = new SparseMatrixCSC(3, 3, tcp, trv, tvx);
    assert.equal(wrapped.colptr, tcp);
    assert.equal(wrapped.rowval, trv);
    assert.equal(wrapped.values, tvx);
    const oneBased = new SparseMatrixCSC(3, 3, [1, 3, 6, 8], [1, 2, 1, 2, 3, 2, 3], values, {
      oneBased: true,
    });
    assert.deepEqual(oneBased.toArray(), spdA.toArray());
    const fromFactory = jabr.sparse(3, 3, colptr, rowval, values);
    assert.ok(fromFactory instanceof SparseMatrixCSC);
    closeArray(fromFactory.toDense(jabr).toArray(), spdA.toArray());

    // Cholesky: residual, repeated solves, matrix RHS by columns, cleanup.
    const F = jabr.sparseCholesky(S);
    assert.ok(F instanceof SparseCholeskyFactor);
    assert.equal(F.info, 0);
    assert.equal(F.issuccess, true);
    assert.equal(F.rows, 3);
    assert.equal(F.cols, 3);
    const b = jabr.vector([1, 2, 3]);
    const x = F.solve(b);
    closeArray(x.toArray(), [2 / 9, 1 / 9, 13 / 9]);
    closeArray(jabr.mul(spdA, x).toArray(), [1, 2, 3]);
    const x2 = F.solve([3, -1, 2]);
    closeArray(jabr.mul(spdA, x2).toArray(), [3, -1, 2]);
    const B = jabr.rowMajor([
      [1, 0],
      [0, 1],
      [1, 1],
    ]);
    const X = F.solve(B);
    assert.equal(X.rows, 3);
    assert.equal(X.cols, 2);
    closeArray(jabr.mul(spdA, X).toArray(), B.toArray());
    closeArray(F.solve(B.toArray()).toArray(), X.toArray());
    F.delete();
    assert.equal(F.freed, true);
    assert.throws(() => F.solve([1, 2, 3]), InvalidArgument);
    F.free(); // idempotent
    const Fdisp = jabr.sparseCholesky(S);
    if (Symbol.dispose) Fdisp[Symbol.dispose]();
    else Fdisp.dispose();
    assert.throws(() => Fdisp.solve([1, 2, 3]), InvalidArgument);

    // LDLT on the same SPD matrix.
    const FL = jabr.sparseLdlt(S);
    assert.ok(FL instanceof SparseLDLTFactor);
    assert.equal(FL.issuccess, true);
    closeArray(jabr.mul(spdA, FL.solve([1, 2, 3])).toArray(), [1, 2, 3]);
    closeArray(FL.solve(B).toArray(), X.toArray());
    closeArray(jabr.mul(spdA, FL.solve([3, -1, 2])).toArray(), [3, -1, 2]);
    FL.free();

    // Non-positive definite Cholesky: check=true throws, check=false returns a handle.
    const bad = jabr.sparse(2, 2, [0, 1, 2], [0, 1], [-1, 1]);
    assert.throws(() => jabr.sparseCholesky(bad), PosDefError);
    const badF = jabr.sparseCholesky(bad, { check: false });
    assert.equal(badF.info, 1);
    assert.equal(badF.issuccess, false);
    badF.free();

    // Lower-triangle-only input equals the full matrix; upper-only is rejected.
    const lowerS = jabr.sparse(2, 2, [0, 2, 3], [0, 1, 1], [4, 1, 3]);
    const FLo = jabr.sparseCholesky(lowerS);
    closeArray(FLo.solve([5, 4]).toArray(), [1, 1]);
    FLo.free();
    const upperS = jabr.sparse(2, 2, [0, 1, 3], [0, 0, 1], [4, 1, 3]);
    assert.throws(() => jabr.sparseCholesky(upperS), InvalidArgument);

    // Nonsymmetric LU.
    const luDense = jabr.rowMajor([
      [2, 1, 0],
      [4, 3, 1],
      [1, 0, -4],
    ]);
    const SLU = jabr.sparse(luDense);
    const FLU = jabr.sparseLU(SLU);
    assert.ok(FLU instanceof SparseLUFactor);
    assert.equal(FLU.info, 0);
    assert.equal(FLU.issuccess, true);
    const bx = [1, 2, 3];
    const xlu = FLU.solve(bx);
    closeArray(jabr.mul(luDense, xlu).toArray(), bx);
    closeArray(jabr.mul(luDense, FLU.solve([-2, 5, 1])).toArray(), [-2, 5, 1]);
    const Xlu = FLU.solve(B);
    closeArray(jabr.mul(luDense, Xlu).toArray(), B.toArray());
    FLU.free();

    // Tall QR (least squares), vector and multiple right-hand sides.
    const tallDense = jabr.rowMajor([
      [1, 2],
      [3, 4],
      [5, 6],
    ]);
    const ST = jabr.sparse(tallDense);
    const FQ = jabr.sparseQR(ST);
    assert.ok(FQ instanceof SparseQRFactor);
    assert.equal(FQ.rows, 3);
    assert.equal(FQ.cols, 2);
    assert.equal(FQ.info, 0);
    assert.equal(FQ.issuccess, true);
    const xqr = FQ.solve([1, 2, 3]);
    assert.equal(xqr.length, 2);
    closeArray(xqr.toArray(), [0, 0.5]);
    const leastSqCheck = (sol, rhs) => {
      const Ar = jabr.mul(tallDense, sol);
      const r = [0, 1, 2].map((i) => Ar.get(i, 0) - rhs[i]);
      close(r[0] + 3 * r[1] + 5 * r[2], 0, 1e-10);
      close(2 * r[0] + 4 * r[1] + 6 * r[2], 0, 1e-10);
    };
    leastSqCheck(xqr, [1, 2, 3]);
    const Btall = jabr.rowMajor([
      [1, 0],
      [2, 1],
      [3, 1],
    ]);
    const Xtall = FQ.solve(Btall);
    assert.equal(Xtall.rows, 2);
    assert.equal(Xtall.cols, 2);
    for (let j = 0; j < 2; j++) {
      const Ar = jabr.mul(tallDense, Xtall);
      const r = [0, 1, 2].map((i) => Ar.get(i, j) - Btall.get(i, j));
      close(r[0] + 3 * r[1] + 5 * r[2], 0, 1e-10);
      close(2 * r[0] + 4 * r[1] + 6 * r[2], 0, 1e-10);
    }
    closeArray(FQ.solve([0, 1, 1]).toArray(), [1 / 3, -1 / 12]);
    // ldivInto writes the solution into the first `cols` rows (vector or matrix).
    const Binto = Btall.copy();
    FQ.ldivInto(Binto);
    for (let j = 0; j < 2; j++) {
      for (let i = 0; i < 2; i++) close(Binto.get(i, j), Xtall.get(i, j), 1e-10);
      assert.equal(Binto.get(2, j), Btall.get(2, j));
    }
    FQ.free();

    // 0x0 factors solve empty right-hand sides; nnz == 0 with n > 0 is
    // singular (not positive definite) rather than a crash.
    for (const factor of ["sparseCholesky", "sparseLDLT", "sparseLU", "sparseQR"]) {
      const F0 = jabr[factor](jabr.sparse(0, 0, [0], [], []));
      assert.equal(F0.solve([]).length, 0);
      assert.deepEqual(F0.solve(jabr.colMajor(0, 3)).shape, [0, 3]);
      F0.free();
      const expected = factor === "sparseCholesky" ? PosDefError : SingularError;
      assert.throws(() => {
        const Fz = jabr[factor](jabr.sparse(2, 2, [0, 0, 0], [], []));
        try {
          Fz.solve([1, 1]);
        } finally {
          Fz.free();
        }
      }, expected);
      const F2 = jabr[factor](jabr.sparse(2, 2, [0, 1, 2], [0, 1], [2, 3]));
      assert.deepEqual(F2.solve(jabr.colMajor(2, 0)).shape, [2, 0]);
      F2.free();
    }

    // NaN/Infinity values are rejected by libjabr with InvalidArgument.
    for (const bad of [NaN, Infinity, -Infinity]) {
      for (const factor of ["sparseCholesky", "sparseLDLT", "sparseLU", "sparseQR"]) {
        assert.throws(
          () => jabr[factor](jabr.sparse(2, 2, [0, 1, 2], [0, 1], [2, bad])),
          (e) => e instanceof InvalidArgument && /NaN or Infinity/.test(e.message),
        );
      }
    }

    // f32 and complex scalar types share the same bindings when compiled in.
    if (jabr.hasType("f32")) {
      const Sf = jabr.sparse(2, 2, [0, 2, 3], [0, 1, 1], new Float32Array([4, 1, 3]));
      assert.equal(Sf.dtype, "f32");
      const Ff = jabr.sparseCholesky(Sf);
      closeArray(Ff.solve(new Float32Array([1, 2])).toArray(), [1 / 11, 7 / 11], 1e-5);
      Ff.free();
    }
    if (jabr.hasType("c64")) {
      const Sc = jabr.sparse(
        2,
        2,
        [0, 2, 4],
        [0, 1, 0, 1],
        [2, { re: 1, im: -1 }, { re: 1, im: 1 }, 3],
        { dtype: "c64" },
      );
      assert.equal(Sc.dtype, "c64");
      const Fc = jabr.sparseCholesky(Sc);
      const xc = Fc.solve([1, 2]);
      const Ad = jabr.rowMajor(
        [
          [2, { re: 1, im: 1 }],
          [{ re: 1, im: -1 }, 3],
        ],
        { dtype: "c64" },
      );
      const rc = jabr.mul(Ad, xc).toArray();
      close(rc[0].re, 1, 1e-10);
      close(rc[0].im, 0, 1e-10);
      close(rc[1].re, 2, 1e-10);
      close(rc[1].im, 0, 1e-10);
      Fc.free();
    }

    // Typed-array subarray views with a nonzero byteOffset are kept as is and
    // read from their own offset, for both the CSC arrays and the RHS.
    {
      const vbuf = new Float64Array([9, 9, 9, 4, 1, 1, 3, 1, 1, 2, 9]);
      const vals = vbuf.subarray(3, 10);
      const cpv = new Uint32Array([7, 0, 2, 5, 7]).subarray(1);
      const rvv = new Uint32Array([5, 5, 0, 1, 0, 1, 2, 1, 2, 5]).subarray(2, 9);
      const Sv = new SparseMatrixCSC(3, 3, cpv, rvv, vals);
      assert.equal(Sv.values, vals);
      assert.equal(Sv.colptr, cpv);
      assert.equal(Sv.rowval, rvv);
      const rhs = new Float64Array([8, 8, 1, 2, 3, 8]).subarray(2, 5);
      for (const factor of ["sparseCholesky", "sparseLDLT", "sparseLU", "sparseQR"]) {
        const Fv = jabr[factor](Sv);
        closeArray(jabr.mul(spdA, Fv.solve(rhs)).toArray(), [1, 2, 3], 1e-10);
        Fv.free();
        Fv.free();
        assert.throws(() => Fv.solve(rhs), InvalidArgument);
      }
    }

    // Invalid CSC input and invalid factor shapes.
    assert.throws(() => new SparseMatrixCSC(2, 2, [0, 1], [0], [1]), DimensionMismatch);
    assert.throws(
      () => new SparseMatrixCSC(2, 2, [0, 2, 1], [0, 1, 0], [1, 2, 3]),
      InvalidArgument,
    );
    assert.throws(() => new SparseMatrixCSC(2, 1, [0, 1], [2], [1]), InvalidArgument);
    assert.throws(() => new SparseMatrixCSC(2, 1, [0, 2], [1, 1], [1, 2]), InvalidArgument);
    assert.throws(() => new SparseMatrixCSC(1, 1, [0, 1], [0], [1, 2]), DimensionMismatch);
    assert.throws(
      () => new SparseMatrixCSC(1, 1, [0, 1], [0], [1], { indexBase: 2 }),
      InvalidArgument,
    );
    const rect = jabr.sparse(2, 3, [0, 1, 2, 3], [0, 1, 0], [1, 2, 3]);
    assert.throws(() => jabr.sparseCholesky(rect), DimensionMismatch);
    assert.throws(() => jabr.sparseLDLT(rect), DimensionMismatch);
    assert.throws(() => jabr.sparseLU(rect), DimensionMismatch);
    assert.throws(() => jabr.sparseQR(rect), DimensionMismatch);
    assert.throws(() => new SparseCholeskyFactor(S), InvalidArgument);

    // Factors are also released when the Jabr instance is closed.
    const Fowner = jabr.sparseCholesky(S);
    jabr.close();
    assert.equal(Fowner.freed, true);
    assert.throws(() => Fowner.solve([1, 2, 3]), InvalidArgument);
  });

  test(`${target}: buffers shrunk after wrapping are rejected`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const n = 64;
    // A zero-copy matrix over a resizable buffer that shrinks before use
    // must raise, never read past the buffer's end.
    const rab = new ArrayBuffer(n * n * 8, { maxByteLength: n * n * 8 });
    const d = new Float64Array(rab);
    for (let i = 0; i < n; i++) d[i * n + i] = 2;
    const A = jabr.matrix({ data: d, rows: n, cols: n }, { dtype: "f64" });
    assert.equal(A.data, d);
    rab.resize(8);
    assert.throws(() => jabr.lu(A));
    const sab = new ArrayBuffer(n * 8, { maxByteLength: n * 8 });
    const vals = new Float64Array(sab).fill(4);
    const cp = Uint32Array.from({ length: n + 1 }, (_, i) => i);
    const rv = Uint32Array.from({ length: n }, (_, i) => i);
    const S = jabr.sparse(n, n, cp, rv, vals);
    assert.equal(S.values, vals);
    sab.resize(8);
    assert.throws(() => jabr.sparseLU(S), /buffer has/);
    jabr.close();
  });

  test(`${target}: views, BLAS trans flags and singular determinants`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const near = (P, Q) => {
      const a = P.toArray().flat();
      const b = Q.toArray().flat();
      assert.equal(a.length, b.length);
      a.forEach((z, i) => {
        const w = b[i];
        const d = typeof z === "number" ? Math.abs(z - w) : Math.hypot(z.re - w.re, z.im - w.im);
        assert.ok(d < 1e-9, `${JSON.stringify(z)} != ${JSON.stringify(w)}`);
      });
    };
    // A singular matrix has determinant zero rather than an error.
    const S = jabr.rowMajor([
      [1, 2],
      [2, 4],
    ]);
    assert.equal(Math.abs(jabr.det(S)), 0);
    assert.equal(Math.abs(jabr.numpy.linalg.det(S)), 0);
    assert.equal(jabr.logabsdet(S)[0], -Infinity);
    assert.equal(jabr.logabsdet(S)[1], 0);
    assert.equal(jabr.logdet(S), -Infinity);
    // An odd row exchange on a singular matrix still has sign 0.
    assert.equal(
      jabr.logabsdet(
        jabr.rowMajor([
          [0, 1],
          [0, 1],
        ]),
      )[1],
      0,
    );
    assert.equal(
      jabr.logdet(
        jabr.rowMajor([
          [0, 1],
          [0, 1],
        ]),
      ),
      -Infinity,
    );
    // The logarithm of a negative real determinant is not real.
    assert.throws(() => jabr.logdet(jabr.rowMajor([[-2]])), /negative/);

    // Op flags and transposed views compose for gemmt and rank-k updates.
    const A = jabr.rowMajor([
      [1, 2],
      [3, 4],
      [5, 6],
    ]);
    const B = jabr.rowMajor([
      [1, 0],
      [2, 1],
      [0, 3],
    ]);
    const AtB = jabr.mul(A.transpose(), B);
    const G = jabr.BLAS.gemmt("T", "N", 1, A, B, 0, { uplo: "U" });
    assert.equal(G.rows, 2);
    for (const [i, j] of [
      [0, 0],
      [0, 1],
      [1, 1],
    ])
      assert.equal(G.get(i, j), AtB.get(i, j));
    const AtA = jabr.mul(A.transpose(), A);
    for (const K of [jabr.syrk(A.transpose(), { uplo: "U" }), jabr.BLAS.syrk("U", "T", 1, A)]) {
      assert.equal(K.rows, 2);
      assert.equal(K.get(0, 1), AtA.get(0, 1));
      assert.equal(K.get(1, 1), AtA.get(1, 1));
    }
    // tpmv takes alpha like the other BLAS wrappers.
    const P = jabr.packedTriangular([1, 0, 1], { uplo: "U" });
    assert.deepEqual(jabr.BLAS.tpmv(2, P, jabr.vector([1, 1])).toArray(), [2, 2]);
    // A complex alpha is never applied to a real vector by dropping its
    // imaginary part.
    assert.throws(() => jabr.BLAS.tpmv({ re: 0, im: 2 }, P, jabr.vector([1, 1])), /complex/);
    // A NaN pivot gives NaN, not a complex-value error.
    const nanDet = jabr.logabsdet(
      jabr.rowMajor([
        [NaN, 1],
        [1, 1],
      ]),
    );
    assert.ok(nanDet.every(Number.isNaN), String(nanDet));
    assert.deepEqual(jabr.BLAS.tpmv({ re: 3, im: 0 }, P, jabr.vector([1, 1])).toArray(), [3, 3]);

    if (!jabr.hasType("c64")) return;
    const c = (re, im) => ({ re, im });
    const M = jabr.rowMajor(
      [
        [c(1, 0), c(9, 9), c(8, 7)],
        [c(2, 1), c(3, 0), c(6, 5)],
        [c(4, -1), c(5, 2), c(6, 0)],
      ],
      { dtype: "c64" },
    );
    const X = jabr.rowMajor(
      [
        [c(1, 0), c(0, 2)],
        [c(0, 1), c(1, 1)],
        [c(2, -1), c(3, 0)],
      ],
      { dtype: "c64" },
    );
    for (const V of [M, M.transpose(), M.adjoint()]) {
      for (const uplo of ["U", "L"]) {
        near(jabr.hemm(V, X, { uplo }), jabr.mul(V.hermitian(uplo).copy(), X));
        near(jabr.symm(V, X, { uplo }), jabr.mul(V.symmetric(uplo).copy(), X));
        near(jabr.hemm(V.hermitian(uplo), X), jabr.mul(V.hermitian(uplo).copy(), X));
      }
    }
    // trans "T" is a plain transpose for complex data (not the adjoint).
    const T = jabr.rowMajor(
      [
        [c(1, 1), c(2, 3)],
        [c(0, 0), c(3, 0)],
      ],
      { dtype: "c64" },
    );
    const y = jabr.BLAS.trmv(T, jabr.vector([c(1, 0), c(1, 0)], { dtype: "c64" }), { trans: "T" });
    assert.deepEqual(y.toArray(), [c(1, 1), c(5, 3)]);
    // Complex logdet keeps the phase of det = i.
    const ld = jabr.logdet(jabr.rowMajor([[c(0, 1)]], { dtype: "c64" }));
    assert.ok(Math.abs(ld.re) < 1e-12 && Math.abs(ld.im - Math.PI / 2) < 1e-12);
    // Hermitian rank-k updates reject a plain transpose of complex data.
    assert.throws(() => jabr.herk(X, { trans: "T" }), /not supported/);
  });

  test(`${target}: trmm/trsm trans flags read the stored triangle`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    // op(A) used to flip the triangle the kernel reads, so transa "T"/"C"
    // multiplied or solved with the (mostly zero) opposite triangle.
    const U = [
      [2, 1, 3],
      [0, 4, 5],
      [0, 0, 6],
    ];
    const Ut = [
      [2, 0, 0],
      [1, 4, 0],
      [3, 5, 6],
    ];
    const X = [
      [1, 2],
      [3, 4],
      [5, 6],
    ];
    const UtX = [
      [2, 4],
      [13, 18],
      [48, 62],
    ];
    const UX = [
      [20, 26],
      [37, 46],
      [30, 36],
    ];
    for (const lay of ["rowMajor", "colMajor"]) {
      const Um = jabr[lay](U);
      const Xm = jabr[lay](X);
      closeArray(jabr.BLAS.trmm("L", "U", "T", "N", 1, Um, Xm).toArray(), UtX);
      closeArray(jabr.BLAS.trmm("L", "U", "C", "N", 1, Um, Xm).toArray(), UtX);
      closeArray(jabr.trmm(Um.upper(), Xm, { transa: "T" }).toArray(), UtX);
      closeArray(jabr.trmm(Um, Xm, { uplo: "U", transa: "T" }).toArray(), UtX);
      closeArray(jabr.BLAS.trsm("L", "U", "T", "N", 1, Um, jabr[lay](UtX)).toArray(), X);
      closeArray(jabr.trsm(Um.upper(), jabr[lay](UtX), { transa: "T" }).toArray(), X);
      closeArray(jabr.BLAS.trmm("R", "U", "T", "N", 1, Um, jabr[lay]([[1, 1, 1]])).toArray(), [
        [6, 9, 6],
      ]);
      // uplo names a triangle of a dense view's logical values.
      const view = jabr[lay](Ut).transpose();
      closeArray(jabr.trmm(view, Xm, { uplo: "U" }).toArray(), UX);
      closeArray(jabr.trmm(view, Xm, { uplo: "U", transa: "T" }).toArray(), UtX);
      closeArray(jabr.trsm(view, jabr[lay](UtX), { uplo: "U", transa: "T" }).toArray(), X);
      closeArray(
        jabr.numpy.linalg.solve_triangular(Um, jabr[lay](UtX), { trans: "T" }).toArray(),
        X,
      );
    }
    // Complex: op "C" conjugates as well as transposes.
    const c = (re, im) => ({ re, im });
    const A = jabr.rowMajor(
      [
        [c(1, 1), c(2, -1)],
        [c(0, 0), c(3, 2)],
      ],
      { dtype: "c64" },
    );
    const x = jabr.rowMajor([[c(1, 0)], [c(0, 1)]], { dtype: "c64" });
    const got = jabr.trmm(A.upper(), x, { transa: "C" }).toArray().flat();
    // A^H x = [conj(1+i)*1, conj(2-i)*1 + conj(3+2i)*i] = [1-i, 4+4i]
    closeArray(
      got.map((z) => [z.re, z.im]),
      [
        [1, -1],
        [4, 4],
      ],
    );
    // assume_a "sym" is complex symmetric (it was factored as Hermitian).
    const Sc = jabr.rowMajor(
      [
        [c(2, 0), c(1, 1)],
        [c(1, 1), c(3, 0)],
      ],
      { dtype: "c64" },
    );
    const bc = jabr.vector([c(1, 0), c(0, 2)], { dtype: "c64" });
    const want = jabr.numpy.linalg.solve(Sc, bc).toArray();
    for (const lower of [false, true]) {
      const got = jabr.numpy.linalg.solve(Sc, bc, { assume_a: "sym", lower }).toArray();
      closeArray(
        got.map((z) => [z.re, z.im]),
        want.map((z) => [z.re, z.im]),
      );
    }
    // BLAS.symm/hemm forwarded their options to a private helper with the
    // wrong arity and threw a TypeError.
    const S = jabr.rowMajor([
      [1, 2],
      [0, 3],
    ]);
    const B = jabr.rowMajor([
      [1, 0],
      [0, 1],
    ]);
    closeArray(jabr.BLAS.symm("L", "U", 1, S, B).toArray(), [
      [1, 2],
      [2, 3],
    ]);
    closeArray(jabr.BLAS.hemm("R", "U", 2, S, B).toArray(), [
      [2, 4],
      [4, 6],
    ]);
  });

  test(`${target}: typed-array dtype conversion and mixed-dtype BLAS`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const B = jabr.BLAS;
    const c = (re, im) => ({ re, im });
    // copy: true with a dtype converts values instead of reinterpreting bytes.
    const w = jabr.rowMajor(new Float32Array([1, 2, 3, 4]), 2, 2, { dtype: "f64", copy: true });
    assert.equal(w.dtype, "f64");
    assert.deepEqual(w.toArray(), [
      [1, 2],
      [3, 4],
    ]);
    const src64 = new Float64Array([1, 2, 3, 4]);
    const n = jabr.colMajor(src64, 2, 2, { dtype: "f32", copy: true });
    assert.equal(n.dtype, "f32");
    assert.deepEqual(n.toArray(), [
      [1, 3],
      [2, 4],
    ]);
    assert.notEqual(n.storage().buffer, src64.buffer);
    assert.throws(
      () => jabr.rowMajor(new Float32Array(3), 2, 2, { dtype: "f64", copy: true }),
      DimensionMismatch,
    );
    // vector/asarray convert a typed array of another element width.
    const v = jabr.vector(new Float64Array([1, 2]), { dtype: "f32" });
    assert.ok(v.data instanceof Float32Array);
    close(B.nrm2(v), Math.sqrt(5), 1e-6);
    const a = jabr.numpy.asarray(new Float32Array([1, 2]), { dtype: "f64" });
    assert.ok(a.data instanceof Float64Array);
    close(B.nrm2(a), Math.sqrt(5), 1e-6);
    assert.throws(
      () => jabr.numpy.asarray(new Float32Array([1, 2]), { dtype: "f64", copy: false }),
      /requires a copy/,
    );
    const same = new Float64Array([1, 2]);
    assert.equal(jabr.numpy.asarray(same, { dtype: "f64" }).data, same); // still zero-copy
    close(B.dot(new Float64Array([1, 2]), new Float32Array([3, 4])), 11, 1e-6);
    // swap/rot/axpy update operands in place, so a dtype mismatch is an error.
    const x = jabr.vector([1, 2]);
    const y32 = jabr.vector(new Float32Array([3, 4]));
    assert.throws(
      () => B.swap(x, y32),
      (e) => e instanceof InvalidArgument && /swap: y has dtype f32/.test(e.message),
    );
    assert.deepEqual(x.toArray(), [1, 2]);
    assert.throws(() => B.rot(x, y32, 1, 0), InvalidArgument);
    assert.throws(() => B.axpy(1, x, y32), InvalidArgument);
    const y64 = jabr.vector([3, 4]);
    B.swap(x, y64);
    assert.deepEqual(
      [x.toArray(), y64.toArray()],
      [
        [3, 4],
        [1, 2],
      ],
    );
    // Level 2 promotes read-only operands to the common dtype.
    const A = jabr.rowMajor(
      [
        [1, 0],
        [0, 2],
      ],
      { dtype: "f64" },
    );
    const xc = jabr.vector([c(1, 1), c(0, 0)]);
    const r = B.symv(A, xc);
    assert.equal(r.dtype, "c64");
    assert.deepEqual(r.toArray(), [c(1, 1), c(0, 0)]);
    const A32 = jabr.rowMajor(
      [
        [1, 0],
        [0, 2],
      ],
      { dtype: "f32" },
    );
    const r64 = B.symv(A32, jabr.vector([1e39, 0], { dtype: "f64" }));
    assert.equal(r64.dtype, "f64");
    assert.deepEqual(r64.toArray(), [1e39, 0]);
    const G = B.ger(1, jabr.vector(new Float32Array([1, 2])), jabr.vector([1, 1]));
    assert.equal(G.dtype, "f64");
    assert.deepEqual(G.toArray(), [
      [1, 1],
      [2, 2],
    ]);
    const P = jabr.packedSymmetric(
      [
        [1, 0],
        [0, 2],
      ],
      { dtype: "f32" },
    );
    const sp = B.spmv(1, P, jabr.vector([1e39, 1]));
    assert.equal(sp.dtype, "f64");
    assert.deepEqual(sp.toArray(), [1e39, 2]);
    // In-place level-2 operands must already have the promoted dtype.
    assert.throws(() => B.trmv(A, jabr.vector([1, 1], { dtype: "f32" })), InvalidArgument);
    assert.deepEqual(B.trmv(A32, jabr.vector([1, 1])).toArray(), [1, 2]);
    assert.throws(() => B.syr(A32, 1, jabr.vector([1, 1])), InvalidArgument);
    assert.throws(() => B.symv(A, xc, { y: jabr.vector([0, 0]) }), InvalidArgument);
  });

  test(`${target}: reported TypeScript binding bugs (#137-#146, #184-#187)`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const c = (re, im) => ({ re, im });
    // #137: a mixed-dtype triangular factor is converted, not reinterpreted.
    const Af = jabr.rowMajor(
      [
        [2, 0],
        [1, 3],
      ],
      { dtype: "f32" },
    );
    const Bf = jabr.rowMajor([[2], [4]]);
    closeArray(jabr.trsm(Af, Bf, { uplo: "L" }).toArray(), [[1], [1]]);
    closeArray(jabr.trmm(Af, Bf, { uplo: "L" }).toArray(), [[4], [14]]);
    const Uf = jabr
      .rowMajor(
        [
          [2, 1],
          [0, 3],
        ],
        { dtype: "f32" },
      )
      .upper();
    closeArray(jabr.trsm(Uf, Bf).toArray(), [[1 / 3], [4 / 3]]);
    closeArray(jabr.trsm(Uf, Bf, { transa: "T" }).toArray(), [[1], [1]]);
    // #138: a real factor rejects a complex matrix RHS with imaginary parts.
    const F = jabr.lu(
      jabr.rowMajor([
        [2, 0],
        [0, 4],
      ]),
    );
    assert.throws(
      () => F.solve(jabr.rowMajor([[c(1, 9)], [c(2, 9)]], { dtype: "c64" })),
      InvalidArgument,
    );
    closeArray(F.solve(jabr.rowMajor([[c(1, 0)], [c(2, 0)]], { dtype: "c64" })).toArray(), [
      [0.5],
      [0.5],
    ]);
    // #139: rectangular LU exposes trapezoidal factors.
    const tall = jabr.rowMajor([
      [1, 2],
      [3, 4],
      [5, 6],
    ]);
    const Ft = jabr.lu(tall);
    assert.deepEqual([Ft.L.rows, Ft.L.cols, Ft.U.rows, Ft.U.cols], [3, 2, 2, 2]);
    // L*U is the row-permuted input A[p, :].
    const tallRows = tall.toArray();
    closeArray(
      jabr.mul(Ft.L, Ft.U).toArray(),
      Ft.p.map((r) => tallRows[r]),
    );
    const wide = jabr.lu(
      jabr.rowMajor([
        [1, 2, 3],
        [4, 5, 6],
      ]),
    );
    assert.deepEqual([wide.L.rows, wide.L.cols, wide.U.rows, wide.U.cols], [2, 2, 2, 3]);
    const wideRows = wide.reconstruct().toArray();
    closeArray(
      jabr.mul(wide.L, wide.U).toArray(),
      wide.p.map((r) => wideRows[r]),
    );
    const [Pn, Ln, Un] = jabr.np.linalg.lu(tall);
    closeArray(jabr.mul(jabr.mul(Pn, Ln), Un).toArray(), tall.toArray());
    // #140 and #184: symm/hemm with side R and transposed/conjugated B views.
    const S = jabr.rowMajor([
      [2, 1],
      [1, 3],
    ]);
    const R = jabr.rowMajor([
      [1, 2],
      [3, 4],
      [5, 6],
    ]);
    closeArray(jabr.symm(S, R, { side: "R" }).toArray(), [
      [4, 7],
      [10, 15],
      [16, 23],
    ]);
    closeArray(jabr.hemm(S, R, { side: "R" }).toArray(), [
      [4, 7],
      [10, 15],
      [16, 23],
    ]);
    closeArray(jabr.symm(S, R.transpose()).toArray(), jabr.mul(S, R.transpose()).toArray());
    closeArray(jabr.symm(S, R, { transb: "T" }).toArray(), jabr.mul(S, R.transpose()).toArray());
    const Sq = jabr.rowMajor([
      [1, 2],
      [3, 4],
    ]);
    closeArray(jabr.symm(S, Sq.transpose()).toArray(), [
      [4, 10],
      [7, 15],
    ]);
    const Ac = jabr.rowMajor(
      [
        [2, c(0, 1)],
        [c(0, -1), 3],
      ],
      { dtype: "c64" },
    );
    const Bc = jabr.rowMajor(
      [
        [c(1, 1), c(2, -1)],
        [c(0, 2), c(3, 0)],
      ],
      { dtype: "c64" },
    );
    const want = [
      [c(4, -2), c(4, 5)],
      [c(-1, -7), c(10, -2)],
    ];
    const got = jabr.hemm(Ac, Bc.conj()).toArray();
    for (let i = 0; i < 2; i++)
      for (let k = 0; k < 2; k++) {
        close(got[i][k].re, want[i][k].re, 1e-12);
        close(got[i][k].im, want[i][k].im, 1e-12);
      }
    // #141: positional alpha for the rank-2 packed update.
    const P = jabr.packedSymmetric(
      [
        [4, 1],
        [1, 3],
      ],
      { uplo: "L" },
    );
    jabr.rankUpdate(P, [1, 2], [2, 1], 0.5);
    closeArray(P.toArray(), [
      [6, 3.5],
      [3.5, 5],
    ]);
    // #142: pivot: false selects unpivoted LDLT; bunchkaufman is always pivoted.
    const H = jabr.rowMajor([
      [0, 1, 0],
      [1, 0, 0],
      [0, 0, 1],
    ]);
    assert.deepEqual(Array.from(jabr.ldlt(H).block2), [true, false, false]);
    assert.throws(() => jabr.ldlt(H, { pivot: false }), SingularError);
    const Fu = jabr.ldlt(
      jabr.rowMajor([
        [4, 2],
        [2, -3],
      ]),
      { pivot: false },
    );
    assert.deepEqual(Array.from(Fu.block2), [false, false]);
    closeArray(Fu.solve([6, -1]).toArray(), [1, 1]);
    assert.throws(() => jabr.bunchkaufman(H, { pivot: false }), InvalidArgument);
    assert.throws(() => jabr.ldlt(H, { pivot: 0 }), InvalidArgument);
    // #143: packed kernels validate the fixed packed span of a shrunk buffer.
    {
      const rab = new ArrayBuffer(24, { maxByteLength: 24 });
      const d = new Float64Array(rab);
      d.set([4, 1, 3]);
      const Ps = jabr.packedSymmetric({ data: d, n: 2, uplo: "U" });
      rab.resize(8);
      assert.throws(() => jabr.BLAS.spmv(1, Ps, jabr.vector([1, 1])), /need 3/);
      assert.throws(() => jabr.BLAS.spmv(1, Ps, jabr.vector([1, 1], { dtype: "c64" })), /need 3/);
    }
    // #144: the frontend checks colptr/rowval spans like the backend.
    {
      const rab = new ArrayBuffer(12, { maxByteLength: 12 });
      const cp = new Uint32Array(rab);
      cp.set([0, 1, 2]);
      const Sp = jabr.sparse(2, 2, cp, Uint32Array.from([0, 1]), Float64Array.from([2, 3]));
      rab.resize(0);
      assert.throws(() => jabr.sparseLU(Sp), /sparse colptr buffer has 0 components, need 3/);
      const rab2 = new ArrayBuffer(8, { maxByteLength: 8 });
      const rv = new Uint32Array(rab2);
      rv.set([0, 1]);
      const Sr = jabr.sparse(2, 2, Uint32Array.from([0, 1, 2]), rv, Float64Array.from([2, 3]));
      rab2.resize(0);
      assert.throws(() => jabr.sparseLU(Sr), /sparse rowval buffer has 0 components, need 2/);
    }
    // #145: canonicalizeCSC honors 1-based input.
    for (const opt of [{ oneBased: true }, { indexBase: 1 }]) {
      const Sc = jabr.canonicalizeCSC(2, 2, [1, 3, 4], [2, 1, 2], [1, 2, 5], opt);
      assert.deepEqual(Array.from(Sc.colptr), [0, 2, 3]);
      assert.deepEqual(Array.from(Sc.rowval), [0, 1, 1]);
      assert.deepEqual(Sc.toArray?.() ?? Sc.toDense().toArray(), [
        [2, 0],
        [1, 5],
      ]);
    }
    assert.throws(() => jabr.canonicalizeCSC(2, 2, [1, 2, 3], [1, 2], [1, 2]), InvalidArgument);
    // #146: dense descriptors keep offset and layout.
    const M = jabr.matrix({
      data: new Float64Array([9, 9, 1, 2, 3, 4]),
      rows: 2,
      cols: 2,
      offset: 2,
    });
    assert.equal(M.offset, 2);
    assert.deepEqual(M.toArray(), [
      [1, 2],
      [3, 4],
    ]);
    for (const layout of [1, "col"]) {
      const Cm = jabr.matrix({
        data: new Float64Array([1, 2, 3, 4]),
        rows: 2,
        cols: 2,
        ld: 2,
        layout,
      });
      assert.deepEqual(Cm.toArray(), [
        [1, 3],
        [2, 4],
      ]);
    }
    const desc = { data: new Float64Array(4), rows: 2, cols: 2, layout: 1 };
    assert.throws(() => jabr.matrix(desc, { layout: "row" }), InvalidArgument);
    assert.throws(() => jabr.matrix({ ...desc, layout: 7 }), InvalidArgument);
    assert.throws(() => jabr.matrix({ ...desc, offset: 1 }, { offset: 2 }), InvalidArgument);
    assert.throws(
      () => jabr.matrix({ data: new Float64Array(4), rows: 2, cols: 2, offset: 1 }),
      DimensionMismatch,
    );
    // Short plain arrays and vector buffers are errors, never zero-padded.
    assert.throws(() => jabr.rowMajor([1, 2, 3], 2, 2), DimensionMismatch);
    assert.throws(() => jabr.vector(new Float64Array(2), { inc: 2 }), DimensionMismatch);
    // #185: lu_solve validates trans and pivots.
    const np = jabr.np;
    const A3 = jabr.rowMajor([
      [2, 1, 0],
      [0, 3, 1],
      [1, 0, 4],
    ]);
    const [lu, piv] = np.linalg.lu_factor(A3);
    closeArray(np.linalg.lu_solve([lu, piv], [1, 2, 3], { trans: 1 }).toArray(), [0.2, 0.6, 0.6]);
    assert.throws(
      () => np.linalg.lu_solve([lu, piv], [1, 2, 3], { trans: "bogus" }),
      InvalidArgument,
    );
    const [lu2, piv2] = np.linalg.lu_factor(
      jabr.rowMajor([
        [0, 1],
        [1, 0],
      ]),
    );
    closeArray(np.linalg.lu_solve([lu2, piv2], [1, 2]).toArray(), [2, 1]);
    assert.throws(() => np.linalg.lu_solve([lu2, [1, 0]], [1, 2]), InvalidArgument);
    assert.throws(() => np.linalg.lu_solve([lu2, [1]], [1, 2]), DimensionMismatch);
    assert.throws(() => np.linalg.lu_solve([lu2, [0.5, 1]], [1, 2]), InvalidArgument);
    assert.throws(() => np.linalg.lu_solve([lu2, [2, 1]], [1, 2]), InvalidArgument);
    // #186: PackedMatrix.set bounds-checks before writing.
    {
      const buf = new Float64Array(6);
      const Pb = jabr.packedSymmetric({ data: buf, n: 2, uplo: "U" });
      for (const [i, k] of [
        [0, 2],
        [-1, 0],
        [0.5, 0.5],
        [2, 2],
      ])
        assert.throws(() => Pb.set(i, k, 9), RangeError);
      assert.deepEqual(Array.from(buf), [0, 0, 0, 0, 0, 0]);
    }
    // #187: empty NumPy-style norm reductions follow NumPy 2 (as the Python
    // and R bindings): a max starts at 0, a min over nothing throws.
    const empty = new Float64Array(0);
    assert.equal(np.linalg.norm(empty, -1), Infinity);
    assert.equal(np.linalg.norm(empty, -2), Infinity);
    assert.equal(np.linalg.norm(empty, 3), 0);
    assert.equal(np.linalg.norm(empty, Infinity), 0);
    assert.throws(() => np.linalg.norm(empty, -Infinity), InvalidArgument);
    assert.equal(np.linalg.norm(jabr.zeros(0, 3), Infinity), 0);
    assert.throws(() => np.linalg.norm(jabr.zeros(0, 3), -Infinity), InvalidArgument);
    assert.equal(np.linalg.norm(jabr.zeros(3, 0), 1), 0);
    assert.throws(() => np.linalg.norm(jabr.zeros(3, 0), -1), InvalidArgument);
    assert.equal(np.linalg.norm(jabr.zeros(0, 3), 1), 0);
    assert.equal(np.linalg.norm(jabr.zeros(3, 0), Infinity), 0);
    // Spectral: ord 2 is a max over no singular values (0), ord -2 a min.
    assert.equal(np.linalg.norm(jabr.zeros(0, 3), 2), 0);
    assert.throws(() => np.linalg.norm(jabr.zeros(0, 3), -2), InvalidArgument);
    // An empty reduced axis with no outputs still throws for a min.
    assert.throws(() => np.linalg.norm(jabr.zeros(0, 0), -Infinity, 0), InvalidArgument);
    assert.equal(np.linalg.norm(jabr.zeros(0, 0), Infinity, 0).length, 0);
    // cond of an empty matrix throws for every p, as numpy.linalg.cond.
    for (const p of [null, 2, 1, Infinity, "fro"])
      assert.throws(() => np.linalg.cond(jabr.zeros(0, 0), p), /empty/);
    // solve's trans option (as Python's solve(trans=...)) was silently ignored.
    {
      const M = np.array([
        [4, 1],
        [2, 3],
      ]);
      const rhs = np.array([1, 2]);
      closeArray(np.linalg.solve(M, rhs, { trans: "T" }).toArray(), [-0.1, 0.7], 1e-12);
      closeArray(np.linalg.solve(M, rhs, { trans: "C" }).toArray(), [-0.1, 0.7], 1e-12);
      closeArray(np.linalg.solve(M, rhs, { trans: "N" }).toArray(), [0.1, 0.6], 1e-12);
      const P = np.array([
        [4, 0],
        [2, 3],
      ]);
      // assume_a="pos" reads the lower triangle; trans flips it consistently.
      closeArray(
        np.linalg.solve(P, rhs, { assume_a: "pos", lower: true, trans: "T" }).toArray(),
        [-0.125, 0.75],
        1e-12,
      );
      const Cm = np.array(
        [
          [
            { re: 1, im: 1 },
            { re: 2, im: 0 },
          ],
          [
            { re: 0, im: 1 },
            { re: 3, im: 0 },
          ],
        ],
        { dtype: "c64" },
      );
      const cb = np.array(
        [
          { re: 1, im: 0 },
          { re: 0, im: 1 },
        ],
        { dtype: "c64" },
      );
      const xj = np.linalg.solve(Cm, cb, { trans: "J" }).toArray();
      close(xj[0].re, 1.1, 1e-12);
      close(xj[0].im, -0.3, 1e-12);
      close(xj[1].re, 0.1, 1e-12);
      close(xj[1].im, 0.7, 1e-12);
      assert.throws(() => np.linalg.solve(M, rhs, { trans: "X" }), InvalidArgument);
      // cholesky's NumPy 2 `upper` option was silently ignored (returned L).
      const S = np.array([
        [4, 2],
        [2, 3],
      ]);
      closeArray(np.linalg.cholesky(S, { upper: true }).toArray(), [
        [2, 1],
        [0, Math.SQRT2],
      ]);
      closeArray(np.linalg.cholesky(S, { upper: false }).toArray(), [
        [2, 0],
        [1, Math.SQRT2],
      ]);
      assert.throws(() => np.linalg.cholesky(S, { upper: true, lower: true }), /contradictory/);
    }
    // A zero entry with a negative order gives 0, as NumPy.
    assert.equal(np.linalg.norm([0, 1], -1), 0);
    close(np.linalg.norm([1, 2], -1), 2 / 3, 1e-12);
    // #189: keepdims without axis keeps the reduced axes; a vector accepts axis -1.
    {
      const kv = np.norm([3, 4], null, null, true);
      assert.equal(kv.length, 1);
      assert.deepEqual(kv.toArray(), [5]);
      assert.deepEqual(np.norm([3, 4], { keepdims: true }).toArray(), [5]);
      const M2 = [
        [1, 2],
        [3, 4],
      ];
      const km = np.norm(M2, null, null, true);
      assert.deepEqual([km.rows, km.cols], [1, 1]);
      close(km.get(0, 0), Math.sqrt(30));
      assert.deepEqual(np.norm(M2, 1, null, true).toArray(), [[6]]);
      assert.equal(np.norm([3, 4], null, -1), 5);
      assert.equal(np.norm([3, 4], 1, -1), 7);
      assert.deepEqual(np.norm([3, 4], null, -1, true).toArray(), [5]);
      closeArray(np.norm(M2, null, -1).toArray(), np.norm(M2, null, 1).toArray());
      closeArray(np.norm(M2, null, -2).toArray(), np.norm(M2, null, 0).toArray());
      assert.throws(() => np.norm([3, 4], null, 1), InvalidArgument);
      assert.throws(() => np.norm(M2, null, 2), InvalidArgument);
    }
    // #190: inner contracts the last axis of mixed 1-D/2-D operands.
    {
      const B23 = [
        [1, 2, 3],
        [4, 5, 6],
      ];
      assert.deepEqual(np.inner([1, 2, 3], B23).toArray(), [14, 32]);
      assert.deepEqual(np.inner(B23, [1, 2, 3]).toArray(), [14, 32]);
      assert.throws(() => np.inner([1, 2], B23), DimensionMismatch);
      assert.throws(() => np.inner(B23, [1, 2]), DimensionMismatch);
    }
    // #191: lu_solve/cho_solve use the logical value of a factor view.
    {
      const [luT, pivT] = np.linalg.lu_factor(
        jabr.rowMajor([
          [2, 1],
          [0, 3],
        ]),
      );
      const view = jabr
        .rowMajor([
          [2, 0],
          [1, 3],
        ])
        .transpose();
      for (const trans of ["N", "T"]) {
        closeArray(
          np.linalg.lu_solve([view, pivT], [1, 2], { trans }).toArray(),
          np.linalg.lu_solve([luT, pivT], [1, 2], { trans }).toArray(),
        );
      }
      const U = jabr.rowMajor([
        [2, 1],
        [0, 3],
      ]);
      const uview = jabr
        .rowMajor([
          [2, 0],
          [1, 3],
        ])
        .transpose();
      closeArray(np.linalg.cho_solve([uview, false], [1, 2]).toArray(), [1 / 6, 1 / 6]);
      closeArray(
        np.linalg.cho_solve([U.transpose(), true], [1, 2]).toArray(),
        np.linalg.cho_solve([U, false], [1, 2]).toArray(),
      );
      if (jabr.hasType("c64")) {
        const cArr = (xs) => xs.flatMap((z) => [z.re, z.im]);
        const Ac = jabr.rowMajor(
          [
            [c(1, 1), c(2, 0)],
            [c(3, -1), c(1, 2)],
          ],
          { dtype: "c64" },
        );
        const [luc, pivc] = np.linalg.lu_factor(Ac);
        const bc = [c(1, 0), c(0, 1)];
        const adjView = luc.adjoint().copy().adjoint();
        const conjView = luc.conj().copy().conj();
        for (const trans of ["N", "T", "C"]) {
          const want = cArr(np.linalg.lu_solve([luc, pivc], bc, { trans }).toArray());
          closeArray(cArr(np.linalg.lu_solve([adjView, pivc], bc, { trans }).toArray()), want);
          closeArray(cArr(np.linalg.lu_solve([conjView, pivc], bc, { trans }).toArray()), want);
        }
        const H = jabr.rowMajor(
          [
            [c(4, 0), c(1, 1)],
            [c(1, -1), c(3, 0)],
          ],
          { dtype: "c64" },
        );
        for (const lower of [false, true]) {
          const [cf] = np.linalg.cho_factor(H, { lower });
          const want = cArr(np.linalg.cho_solve([cf, lower], bc).toArray());
          const cv = cf.conj().copy().conj();
          const av = cf.adjoint().copy().adjoint();
          closeArray(cArr(np.linalg.cho_solve([cv, lower], bc).toArray()), want);
          closeArray(cArr(np.linalg.cho_solve([av, lower], bc).toArray()), want);
          // The adjoint view of the opposite triangle is the same factor.
          closeArray(cArr(np.linalg.cho_solve([cf.adjoint(), !lower], bc).toArray()), want);
        }
      }
    }
  });
}

function resetViewTest(S, jabr) {
  // S = symmetric([[2,1],[99,3]], U) reads only the upper triangle.
  const M = jabr.mul(S, jabr.eye(2));
  assert.deepEqual(M.toArray(), [
    [2, 1],
    [1, 3],
  ]);
}

test("frontend can be configured with explicit WASM bytes", async () => {
  const bytes = fs.readFileSync(path.join(repoRoot, "typescript", "jabr.wasm"));
  const jabr = await createJabr({ target: "frontend", wasm: new Uint8Array(bytes) });
  assert.equal(jabr.target, "frontend");
  assert.deepEqual(jabr.mul(jabr.eye(2), jabr.eye(2)).toArray(), [
    [1, 0],
    [0, 1],
  ]);
  assert.ok(jabr instanceof Jabr);
});

test("CommonJS require works", async () => {
  const require = createRequire(import.meta.url);
  const mod = require("jabr");
  assert.equal(typeof mod.loadJabr, "function");
  const jabr = await mod.loadJabr({ target: "frontend" });
  assert.deepEqual(
    jabr
      .rowMajor([
        [1, 2],
        [3, 4],
      ])
      .toArray(),
    [
      [1, 2],
      [3, 4],
    ],
  );
});

for (const target of ["frontend", "backend"]) {
  const lib = target === "backend" ? nativeLibPath() : null;
  const skip = target === "backend" && !lib && process.env.JABR_REQUIRE_BACKEND !== "1";
  if (skip) {
    test(`${target}: NumPy and LinearAlgebra APIs (skipped: no libjabr)`, { skip: true }, () => {});
    continue;
  }

  test(`${target}: NumPy API`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const np = jabr.numpy;
    assert.equal(np, jabr.np);
    assert.equal(typeof np.linalg.solve, "function");

    const A = np.array([
      [1, 2],
      [3, 4],
    ]);
    assert.deepEqual(A.shape, [2, 2]);
    assert.equal(A.ndim, 2);
    assert.equal(A.size, 4);
    assert.deepEqual(A.tolist(), [
      [1, 2],
      [3, 4],
    ]);
    assert.deepEqual(A.T.toArray(), [
      [1, 3],
      [2, 4],
    ]);
    assert.deepEqual(A.H.toArray(), [
      [1, 3],
      [2, 4],
    ]);
    assert.equal(np.asarray(A).storage().buffer, A.storage().buffer);
    assert.notEqual(np.array(A).storage().buffer, A.storage().buffer);
    assert.equal(np.array(A, { dtype: "f32" }).dtype, "f32");
    assert.equal(np.asarray(A, { dtype: "f32" }).dtype, "f32");

    const v = np.array([1, 2]);
    assert.deepEqual(v.shape, [2]);
    assert.equal(v.ndim, 1);
    assert.deepEqual(v.tolist(), [1, 2]);
    assert.deepEqual(np.zeros([2, 2]).toArray(), [
      [0, 0],
      [0, 0],
    ]);
    assert.deepEqual(np.ones(2).toArray(), [1, 1]);
    assert.deepEqual(np.eye(2, 3, 1).toArray(), [
      [0, 1, 0],
      [0, 0, 1],
    ]);
    assert.deepEqual(np.full([2, 2], 5).toArray(), [
      [5, 5],
      [5, 5],
    ]);
    assert.deepEqual(np.arange(1, 6, 2).toArray(), [1, 3, 5]);
    assert.deepEqual(np.linspace(0, 1, 3).toArray(), [0, 0.5, 1]);
    const zerosLike = np.zeros_like(A);
    assert.deepEqual(zerosLike.shape, A.shape);
    assert.equal(zerosLike.dtype, A.dtype);

    assert.deepEqual(np.matmul(A, A).toArray(), [
      [7, 10],
      [15, 22],
    ]);
    assert.deepEqual(np.matmul(A, v).toArray(), [5, 11]);
    assert.deepEqual(np.matmul(v, A).toArray(), [7, 10]);
    assert.equal(np.matmul(v, v), 5);
    assert.deepEqual(np.matmul(A, A, { alpha: 2 }).toArray(), [
      [14, 20],
      [30, 44],
    ]);
    const out = np.zeros([2, 2]);
    const returned = np.matmul(A, A, { out, beta: 1 });
    assert.equal(returned, out);
    assert.deepEqual(out.toArray(), [
      [7, 10],
      [15, 22],
    ]);
    // out= is written directly: its dtype must match the result exactly (no
    // narrowing f64 into f32), for matrix and vector results alike.
    const out32 = np.zeros([2, 2], { dtype: "f32" });
    assert.throws(() => np.matmul(A, A, { out: out32 }), /never casts/);
    assert.deepEqual(out32.toArray(), [
      [0, 0],
      [0, 0],
    ]);
    assert.throws(() => np.matmul(A, v, { out: new Float32Array(2) }), /never casts/);
    const vout = new Float64Array(2);
    np.matmul(A, v, { out: vout });
    assert.deepEqual(Array.from(vout), [5, 11]);
    // A transposed view is a valid destination (written through its layout).
    const outT = np.zeros([2, 2]);
    np.matmul(A, A, { out: outT.transpose() });
    assert.deepEqual(outT.toArray(), [
      [7, 15],
      [10, 22],
    ]);

    assert.deepEqual(np.dot(A, A).toArray(), [
      [7, 10],
      [15, 22],
    ]);
    assert.equal(np.dot(v, v), 5);
    assert.equal(np.vdot(v, v), 5);
    assert.deepEqual(np.outer(v, [3, 4]).toArray(), [
      [3, 4],
      [6, 8],
    ]);
    assert.deepEqual(np.inner([1, 2], [3, 4]), 11);

    assert.equal(np.linalg.norm([3, 4]), 5);
    assert.equal(np.norm([3, 4], 1), 7);
    close(np.linalg.norm(A), Math.sqrt(30), 1e-12);
    close(np.linalg.norm(A, 1), 6, 1e-12);
    close(np.linalg.norm(A, Infinity), 7, 1e-12);
    closeArray(np.linalg.norm(A, null, 0).toArray(), [Math.sqrt(10), Math.sqrt(20)]);
    closeArray(np.linalg.norm(A, 2, 1).toArray(), [Math.sqrt(5), 5]);
    const kept = np.linalg.norm(A, null, 0, true);
    assert.deepEqual(kept.shape, [1, 2]);

    assert.equal(np.trace(A), 5);
    assert.equal(np.trace(A, 1), 2);
    assert.deepEqual(np.diag(A).toArray(), [1, 4]);
    assert.deepEqual(np.diag([1, 2], 1).toArray(), [
      [0, 1, 0],
      [0, 0, 2],
      [0, 0, 0],
    ]);
    assert.deepEqual(np.triu(A).toArray(), [
      [1, 2],
      [0, 4],
    ]);
    assert.deepEqual(np.tril(A, -1).toArray(), [
      [0, 0],
      [3, 0],
    ]);
    assert.deepEqual(np.transpose(A).toArray(), [
      [1, 3],
      [2, 4],
    ]);
    assert.deepEqual(np.conj(A).toArray(), [
      [1, 2],
      [3, 4],
    ]);
    assert.deepEqual(np.reshape(np.arange(4), 2, 2).toArray(), [
      [0, 1],
      [2, 3],
    ]);
    assert.deepEqual(np.ravel(A).toArray(), [1, 2, 3, 4]);

    const inv = np.linalg.inv(A);
    closeArray(np.matmul(A, inv).toArray(), [
      [1, 0],
      [0, 1],
    ]);
    assert.equal(np.linalg.det(A), -2);
    const [sign, logabs] = np.linalg.slogdet(A);
    assert.equal(sign, -1);
    close(logabs, Math.log(2), 1e-12);
    closeArray(np.linalg.solve(A, [1, 2]).toArray(), [0, 0.5]);
    assert.deepEqual(
      np.linalg
        .solve(A, [
          [1, 0],
          [0, 1],
        ])
        .toArray(),
      inv.toArray(),
    );

    const spd = np.array([
      [4, 1],
      [1, 3],
    ]);
    const Lc = np.linalg.cholesky(spd);
    assert.deepEqual(Lc.toArray()[0][0], 2);
    close(Lc.toArray()[1][1], Math.sqrt(11) / 2);
    assert.equal(np.linalg.cholesky(spd, { lower: false }).toArray()[0][1] > 0, true);
    closeArray(np.linalg.solve(spd, [1, 2], { assume_a: "pos" }).toArray(), [1 / 11, 7 / 11]);

    const [Q, R] = np.linalg.qr(
      np.array([
        [1, 2],
        [3, 4],
        [5, 6],
      ]),
    );
    assert.deepEqual(Q.shape, [3, 2]);
    assert.deepEqual(R.shape, [2, 2]);
    closeArray(np.matmul(Q, R).toArray(), [
      [1, 2],
      [3, 4],
      [5, 6],
    ]);
    const [Qc, Rc] = np.linalg.qr(
      np.array([
        [1, 2],
        [3, 4],
        [5, 6],
      ]),
      { mode: "complete" },
    );
    assert.deepEqual(Qc.shape, [3, 3]);
    assert.deepEqual(Rc.shape, [3, 2]);
    const [Qp, Rp, p] = np.linalg.qr(
      np.array([
        [1, 2],
        [3, 4],
        [5, 6],
      ]),
      { pivot: true },
    );
    assert.deepEqual(p, [1, 0]);
    closeArray(np.matmul(Qp, Rp).toArray(), [
      [2, 1],
      [4, 3],
      [6, 5],
    ]);

    const M = np.array([
      [2, 1, 3],
      [4, 2, 1],
      [3, 5, 2],
    ]);
    const [P, L, U] = np.linalg.lu(M);
    closeArray(np.matmul(np.matmul(P, L), U).toArray(), M.toArray());
    const [Lq, Qq] = np.linalg.lq(M);
    closeArray(np.matmul(Lq, Qq).toArray(), M.toArray());
    const [Ld, Dd, pd] = np.linalg.ldlt(spd);
    assert.deepEqual(pd, [0, 1]);
    closeArray(np.matmul(np.matmul(Ld, Dd), Ld.transpose()).toArray(), spd.toArray());

    closeArray(
      np.linalg
        .solve_triangular(
          [
            [2, 0],
            [1, 1],
          ],
          [2, 3],
          { lower: true },
        )
        .toArray(),
      [1, 2],
    );
    const luPair = np.linalg.lu_factor(M);
    closeArray(
      np.linalg.lu_solve(luPair, [1, 2, 3]).toArray(),
      np.linalg.solve(M, [1, 2, 3]).toArray(),
    );
    closeArray(
      np.linalg.lu_solve(luPair, [1, 2, 3], { trans: "T" }).toArray(),
      np.linalg.solve(M.transpose(), [1, 2, 3]).toArray(),
    );
    const cho = np.linalg.cho_factor(spd, { lower: true });
    closeArray(np.linalg.cho_solve(cho, [1, 2]).toArray(), [1 / 11, 7 / 11]);
    assert.equal(
      np.linalg.matrix_rank([
        [1, 2],
        [2, 4],
      ]),
      1,
    );
    assert.equal(np.linalg.matrix_rank(M), 3);
    // Eigen/SVD-backed NumPy functions.
    const [eigW, eigV] = np.linalg.eigh([
      [2, 1],
      [1, 2],
    ]);
    closeArray(eigW.toArray(), [1, 3], 1e-12);
    assert.equal(eigV.rows, 2);
    closeArray(np.linalg.eigvalsh(spd).toArray(), np.linalg.eigh(spd)[0].toArray(), 1e-12);
    const [ew] = np.linalg.eig([
      [0, -1],
      [1, 0],
    ]);
    close(Math.abs(ew.get(0).im), 1, 1e-12);
    assert.equal(np.linalg.eigvals(M).length, 3);
    // Real input gives complex outputs even for a real spectrum (NumPy >= 2.6).
    const upperTri = [
      [2, 1],
      [0, 3],
    ];
    // Packed symmetric input uses the symmetric solver (real ascending values).
    const pk = jabr.packedSymmetric(
      [
        [2, 1],
        [1, 2],
      ],
      { uplo: "L" },
    );
    const pkF = jabr.eigen(pk);
    assert.equal(pkF.hermitian, true);
    assert.throws(() => jabr.eigen(pk, { uplo: "bogus" }));
    assert.throws(() => np.linalg.svd(upperTri, { compute_uv: 0 }), /compute_uv/);
    assert.throws(() => np.linalg.svd(upperTri, { full_matrices: "false" }), /full_matrices/);
    assert.throws(() => jabr.svd(jabr.rowMajor(upperTri), { full: "no" }), /full/);
    closeArray(Array.from(pkF.values), [1, 3], 1e-12);
    const [rw, rv] = np.linalg.eig(upperTri);
    assert.equal(rw.dtype, "c64");
    assert.equal(rv.dtype, "c64");
    assert.equal(np.linalg.eigvals(upperTri).dtype, "c64");
    assert.equal(np.linalg.norm(np.zeros([0, 3]), 2), 0);
    assert.throws(() => np.linalg.norm(np.zeros([0, 3]), -2), /empty/);
    assert.throws(() => np.linalg.matrix_rank(upperTri, NaN), /NaN/);
    assert.throws(() => np.linalg.pinv(upperTri, NaN), /NaN/);
    const [svdU, s, svdVh] = np.linalg.svd(A);
    assert.equal(svdU.rows, A.rows);
    assert.equal(svdU.cols, A.rows);
    assert.equal(svdVh.rows, A.cols);
    const thin = np.linalg.svd(A, { full_matrices: false });
    assert.equal(thin[0].cols, Math.min(A.rows, A.cols));
    closeArray(np.linalg.svd(A, { compute_uv: false }).toArray(), s.toArray(), 1e-12);
    closeArray(np.linalg.svdvals(A).toArray(), s.toArray(), 1e-12);
    close(np.linalg.norm(A, 2), s.get(0), 1e-12);
    close(
      np.linalg.norm(A, "nuc"),
      s.toArray().reduce((x, y) => x + y, 0),
      1e-12,
    );
    close(
      np.linalg.cond([
        [2, 0],
        [0, 1],
      ]),
      2,
      1e-12,
    );
    const pinvA = np.linalg.pinv(A);
    assert.equal(pinvA.rows, A.cols);
    assert.equal(pinvA.cols, A.rows);
    // Singular input: +Infinity like numpy.linalg.cond (0/0 and singular inv).
    const Z = [
      [0, 0],
      [0, 0],
    ];
    const Sg = [
      [1, 0],
      [0, 0],
    ];
    assert.equal(np.linalg.cond(Z), Infinity);
    assert.equal(np.linalg.cond(Sg, 1), Infinity);
    // Positional tolerances, as in NumPy.
    const D = [
      [1, 0],
      [0, 1e-3],
    ];
    assert.equal(np.linalg.matrix_rank(D, 1e-2), 1);
    assert.equal(np.linalg.matrix_rank(D, { tol: 1e-2 }), 1);
    close(np.linalg.pinv(D, 1e-2).get(1, 1), 0, 0);
    close(np.linalg.pinv(D).get(1, 1), 1e3, 1e-9);
    assert.throws(() => np.linalg.pinv(D, "x"), /expected a number or an options object/);
  });

  test(`${target}: backend capabilities and threaded BLAS-3`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    if (target === "frontend") {
      assert.equal(jabr.isWasi, true);
      assert.equal(jabr.isNative, false);
      assert.equal(jabr.libraryPath, undefined);
    } else {
      assert.equal(jabr.isNative, true);
      assert.equal(jabr.isWasi, false);
      assert.equal(typeof jabr.libraryPath, "string");
      assert.match(jabr.libraryPath, /libjabr\.(so|dylib|dll)/);
    }
    const n = 96;
    const data = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) data[i * n + j] = ((i * 7 + j * 3) % 11) - 5;
    }
    const A = jabr.rowMajor(data, n, n);
    const ws = new jabr.Workspace("f64", 4);
    const C = jabr.zeros(n, n);
    jabr.gemmInto(C, A, A, { ws, threads: 4 });
    for (const [i, j] of [
      [0, 0],
      [10, 20],
      [n - 1, n - 1],
    ]) {
      let expected = 0;
      for (let k = 0; k < n; k++) expected += A.get(i, k) * A.get(k, j);
      close(C.get(i, j), expected, 1e-8);
    }
    assert.equal(ws.maxThreads, 4);
    ws.close();
    jabr.BLAS.set_num_threads(4);
    assert.equal(jabr.BLAS.get_num_threads(), 4);
    const D = jabr.mul(A, A);
    close(D.get(0, 0), C.get(0, 0), 1e-8);
    jabr.BLAS.set_num_threads(1);
  });

  test(`${target}: Julia LinearAlgebra API namespace and helpers`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const LA = jabr.LinearAlgebra;
    const A = jabr.rowMajor([
      [4, 1],
      [1, 3],
    ]);
    close(LA.norm(A), Math.sqrt(27), 1e-12);
    // In-place lmul/rmul: triangular views multiply in place (TRMM); a general
    // matrix would need a hidden temporary and throws. ldivInto never narrows.
    const Bm = jabr.rowMajor([
      [1, 2],
      [3, 4],
    ]);
    assert.throws(() => jabr.lmul(A, Bm), /temporary/);
    const U = jabr.rowMajor([
      [2, 1],
      [0, 3],
    ]);
    assert.equal(jabr.lmul(U.upper(), Bm), Bm);
    assert.deepEqual(Bm.toArray(), [
      [5, 8],
      [9, 12],
    ]);
    jabr.rmul(Bm, U.upper());
    assert.deepEqual(Bm.toArray(), [
      [10, 29],
      [18, 45],
    ]);
    const b32 = jabr.vector(new Float32Array([1, 2]));
    assert.throws(() => jabr.lu(A).ldivInto(b32), /never narrows/);
    assert.equal(jabr.norm([3, 4]), 5);
    assert.equal(jabr.norm(A, 1), 5);
    assert.equal(LA.dot([1, 2], [3, 4]), 11);
    assert.equal(jabr.dot(A, jabr.eye(2)), 7);
    closeArray(jabr.inv(A).toArray(), [
      [3 / 11, -1 / 11],
      [-1 / 11, 4 / 11],
    ]);
    assert.equal(jabr.tr(A), 7);
    assert.equal(jabr.det(A), 11);
    close(jabr.logdet(A), Math.log(11), 1e-12);
    close(jabr.logabsdet(A)[0], Math.log(11), 1e-12);
    assert.deepEqual(jabr.diag(A).toArray(), [4, 3]);
    assert.deepEqual(jabr.diagm([1, 2]).toArray(), [
      [1, 0],
      [0, 2],
    ]);
    assert.deepEqual(jabr.triu(A).toArray(), [
      [4, 1],
      [0, 3],
    ]);
    assert.deepEqual(jabr.tril(A).toArray(), [
      [4, 0],
      [1, 3],
    ]);
    assert.equal(jabr.issymmetric(A), true);
    assert.equal(jabr.ishermitian(A), true);
    assert.equal(
      jabr.istriu(
        jabr.rowMajor([
          [1, 2],
          [0, 3],
        ]),
      ),
      true,
    );
    assert.equal(
      jabr.istril(
        jabr.rowMajor([
          [1, 0],
          [2, 3],
        ]),
      ),
      true,
    );
    assert.equal(jabr.isdiag(jabr.eye(2)), true);
    assert.equal(jabr.isposdef(A), true);
    assert.equal(
      jabr.isposdef(
        jabr.rowMajor([
          [1, 2],
          [2, 1],
        ]),
      ),
      false,
    );
    closeArray(jabr.normalize([3, 4]).toArray(), [0.6, 0.8]);
    assert.equal(LA.BLAS, jabr.BLAS);
    assert.equal(typeof LA.cholesky, "function");
    assert.equal(typeof LA.lu, "function");
    assert.deepEqual(
      jabr
        .rowMajor([
          [1, 2],
          [3, 4],
        ])
        .astype("f32").dtype,
      "f32",
    );
  });

  test(`${target}: options are honoured or rejected, never ignored`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const np = jabr.numpy;
    const N = [
      [1, 2, 0],
      [3, 4, 5],
      [0, 6, 7],
    ];
    const S = [
      [4, 1, 0],
      [1, 3, 1],
      [0, 1, 2],
    ];
    const unknown = /unknown option/;
    const notBool = /must be true or false/;
    // Misspelled or unsupported keys used to be ignored silently.
    assert.throws(() => np.linalg.svd(N, { fullMatrices: false }), unknown);
    assert.throws(() => np.linalg.solve(N, [1, 2, 3], { assume: "pos" }), unknown);
    assert.throws(() => np.linalg.lu(N, { permute_l: true }), unknown);
    assert.throws(() => np.linalg.matrix_rank(N, { hermitian: true }), unknown);
    assert.throws(() => np.linalg.pinv(N, { hermitian: true }), unknown);
    assert.throws(() => np.linalg.norm(N, { order: 1 }), unknown);
    assert.throws(() => np.linalg.cho_factor(S, { uplo: "L" }), unknown);
    assert.throws(() => np.zeros([2, 2], { dtyp: "f32" }), unknown);
    assert.throws(() => np.matmul(N, N, { alph: 2 }), unknown);
    assert.throws(() => jabr.lu(jabr.matrix(N), { pivot: false }), unknown);
    assert.throws(() => jabr.qr(jabr.matrix(N), { pivoted: true }), unknown);
    assert.throws(() => jabr.lu(jabr.matrix(N), { workspace: null }), unknown);
    assert.throws(() => jabr.ldiv(jabr.matrix(N), [1, 2, 3], { assume_a: "pos" }), unknown);
    assert.throws(() => jabr.mul(jabr.matrix(N), jabr.matrix(N), { beta: 1 }), unknown);
    assert.throws(() => jabr.gemm(jabr.matrix(N), jabr.matrix(N), { transA: "T" }), unknown);
    assert.throws(() => jabr.matrix(N, { dtpye: "f32" }), unknown);
    assert.throws(() => jabr.vector([1, 2], { dtpye: "f32" }), unknown);
    assert.throws(() => jabr.norm(jabr.matrix(N), { p: 1 }), unknown);
    assert.throws(() => jabr.sparseLU(jabr.matrix(N), { check: true }), unknown);
    assert.throws(() => jabr.BLAS.symv(jabr.matrix(S), [1, 2, 3], { upplo: "L" }), unknown);
    // Non-boolean flags used to be coerced by truthiness ("false" was true).
    assert.throws(() => jabr.lu(jabr.matrix(N), { check: "no" }), notBool);
    assert.throws(() => jabr.qr(jabr.matrix(N), { pivot: "false" }), notBool);
    assert.throws(() => np.linalg.qr(N, { pivot: "no" }), notBool);
    assert.throws(() => np.linalg.cho_factor(S, { lower: "false" }), notBool);
    assert.throws(() => np.linalg.solve_triangular(N, [1, 2, 3], { lower: "no" }), notBool);
    assert.throws(
      () => np.linalg.solve_triangular(N, [1, 2, 3], { unit_diagonal: "false" }),
      notBool,
    );
    // Unrecognized array orders / layouts used to mean row-major.
    assert.throws(() => np.array(N, { order: "Q" }), /order must be/);
    assert.throws(() => np.eye(2, { order: "X" }), /order must be/);
    assert.throws(() => jabr.matrix(N, { layout: "F" }), /invalid layout/);
    assert.equal(jabr.matrix(N, { layout: "col" }).layout, 1);
    assert.throws(() => jabr.rowMajor(N, { dtyp: "f32" }), unknown);
    assert.throws(() => jabr.matrix(jabr.matrix(N), { copy: false }), /always copies/);
    assert.throws(() => jabr.matrix(jabr.matrix(N), { ld: 5 }), unknown);
    assert.deepEqual(jabr.matrix(2, { cols: 3 }).shape, [2, 3]);
    // jabr.cholesky ignored `upper`; it now selects the triangle read.
    assert.equal(jabr.cholesky(jabr.matrix(S), { upper: false }).uplo, "L");
    assert.throws(
      () => jabr.cholesky(jabr.matrix(S), { upper: false, uplo: "U" }),
      /contradictory/,
    );
    // jabr.gemm ignored transa/transb (gemmt honoured them).
    const Nm = jabr.matrix(N);
    closeArray(
      jabr.gemm(Nm, Nm, { transa: "T" }).toArray(),
      jabr.mul(Nm.transpose(), Nm).toArray(),
    );
    closeArray(
      jabr.gemm(Nm, Nm, { transb: "C", alpha: 2 }).toArray(),
      jabr.mul(Nm, Nm.adjoint(), { alpha: 2 }).toArray(),
    );
    // SciPy's integer trans codes for solve_triangular (0/1/2).
    closeArray(np.linalg.solve_triangular(N, [1, 2, 3], { trans: 1 }).toArray(), [1, 0, 3 / 7]);
    closeArray(np.linalg.solve_triangular(N, [1, 2, 3], { trans: 2 }).toArray(), [1, 0, 3 / 7]);
    // cond with an options object used to compute the Frobenius ratio.
    close(np.linalg.cond(N, { p: 1 }), np.linalg.cond(N, 1), 1e-12);
    close(np.linalg.cond(N, 1), 11.181818181818183, 1e-9);
    // inv's explicit dtype is the working dtype (as Python), not a promotion hint.
    assert.equal(np.linalg.inv(N, { dtype: "f32" }).dtype, "f32");
    // slogdet honours check (as Python) instead of ignoring it.
    const sing = [
      [1, 2],
      [2, 4],
    ];
    assert.deepEqual(np.linalg.slogdet(sing), [0, -Infinity]);
    assert.throws(() => np.linalg.slogdet(sing, { check: true }), SingularError);
    // spmm's side "right" used to run the left-side product.
    const P = jabr.packedSymmetric(
      [
        [2, 1],
        [1, 3],
      ],
      { uplo: "U" },
    );
    const B = jabr.matrix([[1, 2]]);
    closeArray(jabr.BLAS.spmm(1, P, B, { side: "right" }).toArray(), [[4, 7]]);
    assert.throws(() => jabr.BLAS.spmm(1, P, B, { side: "middle" }), /invalid side/);
    // packedSymmetric({ uplo: "lower" }) used to build an upper-packed matrix.
    assert.equal(
      jabr.packedSymmetric(
        [
          [1, 2],
          [2, 3],
        ],
        { uplo: "lower" },
      ).isUpper,
      false,
    );
    assert.throws(
      () =>
        jabr.packedSymmetric(
          [
            [1, 2],
            [2, 3],
          ],
          { unit: true },
        ),
      unknown,
    );
    assert.throws(() => jabr.rankUpdate(P, [1, 1], { alhpa: 2 }), unknown);
    // Buffer-describing options must agree with a packed matrix object.
    assert.throws(() => jabr.BLAS.spmv(1, P, [1, 1], { uplo: "L" }), /contradicts/);
    // asarray(copy: false) used to materialize views silently.
    assert.throws(() => np.asarray(Nm.transpose(), { copy: false }), /copy is required/);
    assert.throws(() => np.asarray(Nm.upper(), { copy: false }), /copy is required/);
    assert.equal(np.asarray(Nm, { copy: false }), Nm);
    // Sparse: contradictory index-base options and duplicate nonzero fields.
    assert.throws(
      () => jabr.sparse(2, 2, [1, 2, 3], [1, 2], [1, 2], { indexBase: 0, oneBased: true }),
      /contradictory/,
    );
    assert.throws(
      () =>
        jabr.sparse({
          rows: 1,
          cols: 1,
          colptr: [0, 1],
          rowval: [0],
          values: [1],
          nzval: [2],
        }),
      /once/,
    );
  });

  test(`${target}: outputs aliasing inputs are rejected`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const overlap = /overlaps/;
    // y = A*x into x itself, and C = A*B into A, used to return garbage on
    // the native backend (libjabr requires outputs not to alias inputs).
    const A = jabr.matrix([
      [1, 2],
      [3, 4],
    ]);
    const x = jabr.vector([1, 1]);
    assert.throws(() => jabr.BLAS.gemv("N", 1, A, x, 0, x), overlap);
    const B = jabr.matrix([
      [0, 1],
      [1, 0],
    ]);
    assert.throws(() => jabr.gemmInto(A, A, B), overlap);
    assert.deepEqual(A.toArray(), [
      [1, 2],
      [3, 4],
    ]);
    // Vectors over one buffer: partial overlap raises, exactly the same view
    // is fine for elementwise Level-1 kernels, disjoint interleaved views too.
    const buf = new Float64Array([0, 1, 2, 3, 4]);
    const lo = jabr.vector(buf.subarray(0, 4));
    const hi = jabr.vector(buf.subarray(1, 5));
    assert.throws(() => jabr.BLAS.axpy(1, lo, hi), overlap);
    assert.throws(() => jabr.BLAS.rot(lo, lo, 0.6, 0.8), overlap);
    const y = jabr.vector([1, 2]);
    jabr.BLAS.axpy(2, y, y);
    assert.deepEqual(y.toArray(), [3, 6]);
    const pairs = new Float64Array([1, 0, 2, 0]);
    const even = new JabrVector(pairs, 2, { inc: 2 });
    const odd = new JabrVector(pairs.subarray(1), 2, { inc: 2 });
    jabr.BLAS.gemv("N", 1, A, even, 0, odd);
    assert.deepEqual(Array.from(pairs), [1, 5, 2, 11]);
    // size_t arguments: -1 used to wrap and 2.5 to truncate.
    const ab = jabr.matrix([
      [0, 2],
      [1, 3],
      [4, 0],
    ]);
    assert.deepEqual(jabr.BLAS.gbmv("N", 1, ab, 2, 1, 1, [1, 1]).toArray(), [3, 7]);
    assert.throws(() => jabr.BLAS.gbmv("N", 1, ab, 2, -1, 1, [1, 1]), /non-negative integer/);
    assert.throws(() => jabr.BLAS.sbmv(1, A, 0.5, [1, 1]), /non-negative integer/);
  });

  test(`${target}: triangular-view options are honoured or rejected`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const L = jabr.numpy.linalg;
    const M = jabr.matrix([
      [2, 5],
      [1, 4],
    ]);
    const b = jabr.numpy.array([2, 5]);
    assert.deepEqual(L.solve_triangular(M.lower(), b).toArray(), [1, 1]);
    // A complex right-hand side used to densify the view and then solve with
    // the default upper triangle (reading only its diagonal).
    const bc = jabr.vector([
      { re: 2, im: 0 },
      { re: 5, im: 0 },
    ]);
    assert.deepEqual(
      L.solve_triangular(M.lower(), bc)
        .toArray()
        .map((z) => z.re),
      [1, 1],
    );
    // An explicit uplo/lower or diag contradicting the view used to be ignored.
    assert.throws(() => L.solve_triangular(M.lower(), b, { lower: false }), /contradicts/);
    assert.throws(
      () => jabr.trsm(M.lower(), jabr.matrix([[2], [5]]), { uplo: "U" }),
      /contradicts/,
    );
    assert.throws(
      () => jabr.trmm(M.unitlower(), jabr.matrix([[1], [1]]), { diag: "N" }),
      /contradicts/,
    );
    assert.deepEqual(jabr.trsm(M.lower(), jabr.matrix([[2], [5]]), { uplo: "L" }).toArray(), [
      [1],
      [1],
    ]);
    assert.deepEqual(L.solve_triangular(M.lower(), b, { unit_diagonal: true }).toArray(), [2, 3]);
    assert.deepEqual(
      L.solve_triangular(M.lower().transpose(), jabr.numpy.array([7, 4]), {
        lower: false,
      }).toArray(),
      [3, 1],
    );
  });

  test(`${target}: BLAS in-place operands and structured views`, async () => {
    const jabr = await loadJabr({
      target,
      ...(target === "backend" ? { library: lib ?? undefined, autoBuild: false } : {}),
    });
    const B = jabr.rowMajor([
      [2, 5],
      [3, 7],
    ]);
    const ones = () => jabr.vector([1, 1]);
    // Level-2 triangular kernels read a triangular view's own triangle (the
    // default uplo "U" used to read the zero upper part of lower(B)).
    assert.deepEqual(jabr.BLAS.trmv(jabr.lower(B), ones()).toArray(), [2, 10]);
    closeArray(jabr.BLAS.trsv(jabr.upper(B).transpose(), ones()).toArray(), [0.5, -1.5 / 7]);
    assert.deepEqual(jabr.BLAS.trmv(jabr.unitlower(B), ones()).toArray(), [1, 4]);
    assert.throws(() => jabr.BLAS.trmv(jabr.lower(B), ones(), { uplo: "U" }), /contradicts/);
    assert.throws(() => jabr.BLAS.trmv(jabr.unitlower(B), ones(), { diag: "N" }), /contradicts/);
    assert.deepEqual(jabr.BLAS.trmm("L", "L", "N", "N", 1, jabr.lower(B), jabr.eye(2)).toArray(), [
      [2, 0],
      [3, 7],
    ]);
    assert.throws(
      () => jabr.BLAS.trsm("L", "U", "N", "N", 1, jabr.lower(B), jabr.eye(2)),
      /contradicts/,
    );
    // symv/hemv mirror a symmetric/Hermitian view the way the view does.
    const C = jabr.rowMajor(
      [
        [2, { re: 1, im: 1 }],
        [{ re: 9, im: 9 }, 3],
      ],
      { dtype: "c64" },
    );
    const e0 = () => jabr.vector([1, 0], { dtype: "c64" });
    assert.deepEqual(jabr.BLAS.symv(C.hermitian("U"), e0()).get(1), { re: 1, im: -1 });
    assert.deepEqual(jabr.BLAS.symv(C.symmetric("U"), e0()).get(1), { re: 1, im: 1 });
    assert.throws(() => jabr.BLAS.hemv(C.symmetric("U"), e0()), /contradicts/);
    // In-place matrix operands: a transposed view is written through, a
    // structured view (no dense storage) or another dtype throws instead of
    // updating a hidden copy.
    const A = jabr.rowMajor([
      [1, 2],
      [3, 4],
    ]);
    jabr.BLAS.ger(1, [1, 0], [0, 1], A.transpose());
    assert.deepEqual(A.toArray(), [
      [1, 2],
      [4, 4],
    ]);
    assert.throws(() => jabr.BLAS.ger(1, [1, 1], [1, 1], jabr.lower(A)), InvalidArgument);
    assert.throws(() => jabr.BLAS.syr(jabr.upper(A), 1, [1, 1]), InvalidArgument);
    const ap = new Float64Array([1, 2, 3]); // upper packed [[1, 2], [2, 3]]
    const X = jabr.eye(2);
    jabr.BLAS.tpmm(1, ap, X.transpose(), { n: 2 });
    assert.deepEqual(X.toArray(), [
      [1, 0],
      [2, 3],
    ]);
    assert.throws(
      () => jabr.BLAS.tpmm(1, ap, jabr.eye(2, { dtype: "f32" }), { n: 2 }),
      InvalidArgument,
    );
    // spmmInto's C used to be reinterpreted in the packed dtype (out-of-bounds
    // writes for an f32 C on the native backend).
    assert.throws(
      () => jabr.BLAS.spmmInto(jabr.zeros(2, 2, { dtype: "f32" }), 1, ap, jabr.eye(2), { n: 2 }),
      InvalidArgument,
    );
    assert.throws(
      () => jabr.BLAS.spmmInto(jabr.zeros(2, 2, { dtype: "c64" }), 1, ap, jabr.eye(2), { n: 2 }),
      InvalidArgument,
    );
    // In-place solves never narrow into a right-hand side of another dtype.
    const f32 = () =>
      jabr.rowMajor(
        [
          [1, 2],
          [3, 4],
        ],
        { dtype: "f32" },
      );
    assert.throws(
      () =>
        jabr.rdivInto(
          f32(),
          jabr.rowMajor([
            [3, 0],
            [1, 7],
          ]),
        ),
      /dtype f32/,
    );
    assert.throws(() => jabr.rdivInto([[1, 2]], jabr.eye(2)), InvalidArgument);
    const F = jabr.sparseLU(
      jabr.sparse(
        jabr.rowMajor([
          [2, 1],
          [1, 3],
        ]),
      ),
    );
    assert.throws(() => F.ldivInto(jabr.vector([1, 2], { dtype: "f32" })), /dtype f32/);
    assert.throws(() => F.ldivInto([1, 2]), InvalidArgument);
    const bx = jabr.vector([3, 4]);
    F.ldivInto(bx);
    closeArray(bx.toArray(), [1, 1]);
    F.free();
    // A structured destination/right-hand side is rejected before anything is
    // written (it used to fail part-way through the element-wise update).
    const Z = jabr.zeros(2, 2);
    assert.throws(
      () => jabr.mulInto(jabr.lower(Z), B.symmetric("U"), jabr.eye(2)),
      InvalidArgument,
    );
    assert.throws(() => jabr.ldivInto(jabr.eye(2), jabr.lower(Z)), InvalidArgument);
    assert.throws(() => jabr.lu(jabr.eye(2)).ldivInto(jabr.lower(Z)), InvalidArgument);
    assert.deepEqual(Z.toArray(), [
      [0, 0],
      [0, 0],
    ]);
    // Packed rank updates: no narrowing of the vector, symmetric/Hermitian only.
    const P32 = jabr.packedSymmetric(
      jabr.rowMajor(
        [
          [1, 2],
          [2, 3],
        ],
        { dtype: "f32" },
      ),
    );
    assert.throws(() => jabr.rankUpdate(P32, jabr.vector([1, 1])), /never narrows/);
    jabr.rankUpdate(P32, [1, 1]);
    assert.deepEqual(P32.toArray(), [
      [2, 3],
      [3, 4],
    ]);
    const PT = jabr.packedTriangular(
      jabr.rowMajor([
        [1, 2],
        [0, 3],
      ]),
    );
    assert.throws(() => jabr.rankUpdate(PT, [1, 1]), InvalidArgument);
    const PH = jabr.packedHermitian(
      jabr.rowMajor(
        [
          [1, 2],
          [2, 3],
        ],
        { dtype: "c64" },
      ),
    );
    assert.throws(() => jabr.rankUpdate(PH, [1, 1], { re: 1, im: 2 }), /real alpha/);
  });
}
