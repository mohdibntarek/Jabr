using Jabr;
using static Jabr.NumPy;

static void Check(bool ok, string message)
{
    if (!ok) throw new Exception("assertion failed: " + message);
}

static bool Near(double a, double b, double tol = 1e-10) => Math.Abs(a - b) <= tol;

static double MaxResidual(Matrix a, double[] x, double[] b)
{
    double worst = 0.0;
    for (int i = 0; i < a.Rows; ++i)
    {
        double sum = 0.0;
        for (int j = 0; j < a.Cols; ++j) sum += a[i, j] * x[j];
        worst = Math.Max(worst, Math.Abs(sum - b[i]));
    }
    return worst;
}

JabrInfo.Load();
Check(JabrInfo.Version == 4, "ABI version");
Check(JabrInfo.HasType("f64"), "f64 compiled");

using var ws = new Workspace(2);
var a = Matrix.Array(new[] { new[] { 1.0, 2.0, 3.0 }, new[] { 4.0, 5.0, 6.0 } });
var b = Matrix.Array(new[] { new[] { 1.0, 0.0 }, new[] { 0.0, 1.0 }, new[] { 1.0, 1.0 } });
var c = ws.Mul(a, b);
Check(c[0, 0] == 4 && c[0, 1] == 5 && c[1, 0] == 10 && c[1, 1] == 11, "mul");
var gram = ws.Mul(a, a.Transpose());
Check(gram[0, 0] == 14 && gram[0, 1] == 32 && gram[1, 1] == 77, "gram");
double[] x = { 1, 2, 3 }, y = { 4, 5, 6 };
Check(ws.Dot(x, y) == 32, "dot");
Check(Near(ws.Nrm2(x), Math.Sqrt(14.0)), "nrm2");
double[] yy = { 4, 5, 6 };
ws.Axpy(2.0, x, yy);
Check(yy[0] == 6 && yy[2] == 12, "axpy");
Check(ws.Iamax(new[] { 1.0, -5.0, 3.0 }) == 2, "iamax");
Check(ws.Asum(new[] { -1.5, 2.0 }) == 3.5, "asum");
double[] copySrc = { 7, 8 }, copyDst = { 0, 0 };
ws.Copy(copySrc, copyDst);
Check(copyDst[0] == 7 && copyDst[1] == 8, "copy");
double[] sx = { 1, 2 }, sy = { 3, 4 };
ws.Swap(sx, sy);
Check(sx[0] == 3 && sy[0] == 1, "swap");
var (r, co, so) = ws.Rotg(3.0, 4.0);
Check(Near(r, 5.0) && Near(co, 0.6) && Near(so, 0.8), "rotg");

var spd = Matrix.Array(new[] { new[] { 4.0, 1.0, 0.0 }, new[] { 1.0, 4.0, 1.0 }, new[] { 0.0, 1.0, 4.0 } });
var chol = ws.Cholesky(spd);
Check(chol.Success, "cholesky");
Check(Near(chol.Det(), 56.0), "chol det");
double[] rhs = { 1, 2, 3 };
var sol = chol.Solve(rhs);
Check(Near(4 * sol[0] + sol[1], 1.0), "chol solve");
var crec = chol.Reconstruct();
Check(Near(crec[1, 1], 4.0), "chol reconstruct");

var lu = ws.Lu(spd);
Check(Near(lu.Det(), 56.0), "lu det");
var lusol = lu.Solve(rhs);
Check(Near(4 * lusol[0] + lusol[1], 1.0), "lu solve");
var lurec = lu.Reconstruct();
Check(Near(lurec[2, 2], 4.0), "lu rec");

var ldlt = ws.Ldlt(spd);
var ldsol = ldlt.Solve(rhs);
Check(Near(4 * ldsol[0] + ldsol[1], 1.0), "ldlt solve");
Check(Near(ldlt.Det(), 56.0), "ldlt det");
var ldrec = ldlt.Reconstruct();
Check(Near(ldrec[0, 2], 0.0) && Near(ldrec[1, 1], 4.0), "ldlt rec");

var tall = Matrix.Array(new[] { new[] { 1.0, 0.0 }, new[] { 1.0, 1.0 }, new[] { 1.0, 2.0 }, new[] { 1.0, 3.0 } });
var qr = ws.Qr(tall);
Check(qr.Q().Rows == 4 && qr.Q().Cols == 2, "qr Q shape");
var qrec = qr.Reconstruct();
for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) Check(Near(qrec[i, j], tall[i, j]), "qr rec");
var a23 = Matrix.Array(new[] { new[] { 1.0, 2.0, 3.0 }, new[] { 4.0, 5.0, 6.0 } });
var qrp = ws.Qr(a23, true);
Check(qrp.P().Length == 3, "qr piv");
var pr = qrp.Reconstruct();
for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) Check(Near(pr[i, j], a23[i, j]), "qr piv rec");
var qrSol = ws.Qr(a23.Transpose()).Solve(new[] { 1.0, 2.0, 3.0 });
Check(qrSol.Length == 2, "qr lstsq");
var lq = ws.Lq(a23);
var lqrec = lq.Reconstruct();
for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) Check(Near(lqrec[i, j], a23[i, j]), "lq rec");
var lqSol = lq.Solve(new[] { 1.0, 2.0 });
Check(lqSol.Length == 3, "lq solve");

Check(Matmul(a, b)[1, 1] == 11, "numpy matmul");
Check(Dot(x, y) == 32, "numpy dot");
Check(Outer(x, y)[1, 2] == 12, "numpy outer");
Check(Near(Norm(a), Math.Sqrt(91.0)), "numpy norm");
Check(Trace(spd) == 12, "trace");
var (q1, r1) = Qr(tall);
Check(q1.Rows == 4 && r1.Cols == 2, "numpy qr");
var (lp, ll, luu) = Lu(spd);
var luRec = Matmul(Matmul(lp, ll), luu);
Check(Near(luRec[1, 1], 4.0), "numpy lu");
var slog = Slogdet(spd);
Check(Near(slog[0], 1.0) && Near(slog[1], Math.Log(56.0)), "slogdet");
var inv = Inv(spd);
Check(Near(Matmul(spd, inv)[0, 0], 1.0), "inv");
var triSol = SolveTriangular(Matrix.Array(new[] { new[] { 2.0, 0.0 }, new[] { 1.0, 4.0 } }),
    new[] { 2.0, 5.0 }, true);
Check(Near(triSol[0], 1.0, 1e-12) && Near(triSol[1], 1.0, 1e-12), "solve_triangular");

// Eigen and singular value decompositions.
var sym = Matrix.Array(new[] { new[] { 2.0, 1.0, 0.0 }, new[] { 1.0, 3.0, 1.0 }, new[] { 0.0, 1.0, 4.0 } });
var es = ws.EigenSym(sym);
var w = es.Values();
Check(es.Hermitian && w[0] <= w[1] && w[1] <= w[2], "EigenSym ascending");
var esRec = es.Reconstruct();
for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Check(Near(esRec[i, j], sym[i, j]), "EigenSym rec");
Check(Near(ws.EigvalsSym(sym, lower: true)[2], w[2], 1e-12), "EigvalsSym");
var rot = Matrix.Array(new[] { new[] { 0.0, -1.0 }, new[] { 1.0, 0.0 } });
var eg = ws.Eigen(rot);
var ev = eg.Values();
Check(!eg.Hermitian && Near(ev[0].Imaginary, 1.0, 1e-12) && Near(ev[1].Imaginary, -1.0, 1e-12)
    && Near(ev[0].Real, 0.0, 1e-12), "Eigen conjugate pair order");
var egRec = eg.Reconstruct();
for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
        Check(System.Numerics.Complex.Abs(egRec[i, j] - rot[i, j]) < 1e-10, "Eigen rec");
Check(ws.Eigvals(rot).Length == 2, "Eigvals");
var sa = Matrix.Array(new[] { new[] { 3.0, 2.0, 2.0 }, new[] { 2.0, 3.0, -2.0 } });
var sv = ws.Svd(sa);
Check(!sv.Full && sv.U().Cols == 2 && sv.Vt().Rows == 2, "thin SVD shapes");
Check(Near(sv.S()[0], 5.0, 1e-12) && Near(sv.S()[1], 3.0, 1e-12), "SVD values");
var svRec = sv.Reconstruct();
for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) Check(Near(svRec[i, j], sa[i, j]), "SVD rec");
var svFull = ws.Svd(sa, full: true);
Check(svFull.Full && svFull.Vt().Rows == 3 && svFull.V().Cols == 3, "full SVD");
Check(Near(ws.Svdvals(sa)[0], 5.0, 1e-12), "Svdvals");
try
{
    ws.Eigen(sa);
    Check(false, "Eigen non-square should throw");
}
catch (JabrException e)
{
    Check(e.Status == 2, "Eigen non-square status");
}
var (hw, hv) = Eigh(sym);
Check(hw[0] == Eigvalsh(sym)[0] && hv.Rows == 3, "numpy Eigh/Eigvalsh");
var (cw, cv) = Eig(rot);
Check(Near(cw[0].Imaginary, 1.0, 1e-12) && cv.GetLength(0) == 2, "numpy Eig");
Check(Eigvals(rot).Length == 2, "numpy Eigvals");
var (u1, s1, vh1) = Svd(sa);
Check(u1.Rows == 2 && s1.Length == 2 && vh1.Rows == 3, "numpy Svd full");
var (_, _, vh2) = Svd(sa, fullMatrices: false);
Check(vh2.Rows == 2, "numpy Svd thin");
Check(Near(Svdvals(sa)[1], 3.0, 1e-12), "numpy Svdvals");
Check(Near(Cond(sa), 5.0 / 3.0, 1e-12), "numpy Cond");
Check(MatrixRank(Matrix.Array(new[] { new[] { 1.0, 2.0 }, new[] { 2.0, 4.0 } })) == 1, "MatrixRank");
var apa = Matmul(Matmul(sa, Pinv(sa)), sa);
for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) Check(Near(apa[i, j], sa[i, j]), "numpy Pinv");

SVDFactor detached;
SymEigenFactor detachedEig;
using (var tmp = new Workspace())
{
    detached = tmp.Svd(sa);
    detachedEig = tmp.EigenSym(sym);
}
Check(Near(detached.Reconstruct()[1, 2], sa[1, 2]), "svd reconstruct after dispose");
Check(Near(detachedEig.Reconstruct()[0, 1], sym[0, 1]), "eigen reconstruct after dispose");

// Sparse direct factorizations (0-based CSC).
var spdTriplets = new (int Row, int Col, double Value)[]
{
    (0, 0, 4.0), (1, 0, 1.0),
    (0, 1, 1.0), (1, 1, 4.0), (2, 1, 1.0),
    (1, 2, 1.0), (2, 2, 4.0), (3, 2, 1.0),
    (2, 3, 1.0), (3, 3, 4.0),
};
var sparseA = SparseMatrix.FromTriplets(4, 4, spdTriplets);
Check(sparseA.Rows == 4 && sparseA.Cols == 4 && sparseA.Nnz == 10, "sparse from triplets");
Check(sparseA.ColPtr().SequenceEqual(new[] { 0, 2, 5, 8, 10 }), "sparse colptr");
Check(sparseA.RowVal().SequenceEqual(new[] { 0, 1, 0, 1, 2, 1, 2, 3, 2, 3 }),
    "sparse rowval");
Check(sparseA.NzVal()[0] == 4.0 && sparseA.ToDense()[1, 2] == 1.0, "sparse values");
var denseSparseA = sparseA.ToDense();
Check(denseSparseA.Rows == 4 && Near(denseSparseA[3, 3], 4.0), "sparse to dense");

var duplicateSparse = SparseMatrix.FromTriplets(2, 2,
    new[] { (0, 0, 1.0), (0, 0, 2.0), (1, 1, 3.0) });
Check(duplicateSparse.Nnz == 2 && Near(duplicateSparse.NzVal()[0], 3.0),
    "sparse duplicate triplets summed");
var denseRoundTrip = SparseMatrix.FromDense(spd);
Check(denseRoundTrip.Nnz == 7 && Near(denseRoundTrip.ToDense()[2, 1], 1.0),
    "sparse from dense");

bool sparseThrew = false;
try
{
    SparseMatrix.FromTriplets(2, 2, new[] { (2, 0, 1.0) });
}
catch (JabrException e)
{
    sparseThrew = e.Status == 4;
}
Check(sparseThrew, "sparse triplet out of range");
// Non-canonical input is rejected naming Canonicalize, which sorts and sums
// duplicates into new arrays.
foreach (var (badPtr, badRows) in new[] { (new nuint[] { 0, 2, 4 }, new nuint[] { 1, 0, 1, 0 }), (new nuint[] { 0, 3, 4 }, new nuint[] { 1, 0, 1, 1 }) })
{
    sparseThrew = false;
    try
    {
        _ = new SparseMatrix(2, 2, badPtr, badRows, new[] { 1.0, 4.0, 3.0, 1.0 });
    }
    catch (JabrException e)
    {
        sparseThrew = e.Status == 4 && e.Message.Contains("SparseMatrix.Canonicalize");
    }
    Check(sparseThrew, "sparse non-canonical rejected");
}
int[] unsortedRows = { 1, 0, 0, 1, 0 };
var unsortedSparse = SparseMatrix.Canonicalize(2, 2, new[] { 0, 3, 5 }, unsortedRows,
    new[] { 1.0, 3.0, 1.0, 3.0, 1.0 });
Check(unsortedRows[0] == 1 && unsortedSparse.Nnz == 4 && unsortedSparse.RowVal()[0] == 0
    && Near(unsortedSparse.NzVal()[0], 4.0) && Near(unsortedSparse.NzVal()[3], 3.0),
    "sparse canonicalize sorts and sums");
using (var unsortedLu = new SparseLUFactor(unsortedSparse))
    Check(MaxResidual(unsortedSparse.ToDense(), unsortedLu.Solve(new[] { 5.0, 4.0 }), new[] { 5.0, 4.0 })
        < 1e-12, "sparse canonicalized solve");
// nuint arrays are wrapped without copying.
var nativeSparse = new SparseMatrix(2, 2, new nuint[] { 0, 2, 4 }, new nuint[] { 0, 1, 0, 1 },
    new[] { 4.0, 1.0, 1.0, 3.0 });
using (var nativeLu = new SparseLUFactor(nativeSparse))
    Check(MaxResidual(nativeSparse.ToDense(), nativeLu.Solve(new[] { 5.0, 4.0 }), new[] { 5.0, 4.0 })
        < 1e-12, "sparse nuint solve");
// Lower-only input equals the full matrix; upper-only is rejected; unchecked
// Cholesky of an indefinite matrix reports the first bad pivot in Info.
using (var lowerChol = new SparseCholeskyFactor(
    new SparseMatrix(2, 2, new nuint[] { 0, 2, 3 }, new nuint[] { 0, 1, 1 }, new[] { 4.0, 1.0, 3.0 })))
    Check(MaxResidual(Matrix.Array(new[] { new[] { 4.0, 1.0 }, new[] { 1.0, 3.0 } }),
        lowerChol.Solve(new[] { 5.0, 4.0 }), new[] { 5.0, 4.0 }) < 1e-12, "sparse cholesky lower-only");
sparseThrew = false;
try
{
    _ = new SparseCholeskyFactor(
        new SparseMatrix(2, 2, new nuint[] { 0, 1, 3 }, new nuint[] { 0, 0, 1 }, new[] { 4.0, 1.0, 3.0 }));
}
catch (JabrException e)
{
    sparseThrew = e.Status == 4;
}
Check(sparseThrew, "sparse cholesky upper-only rejected");
using (var uncheckedChol = new SparseCholeskyFactor(
    new SparseMatrix(2, 2, new nuint[] { 0, 1, 2 }, new nuint[] { 0, 1 }, new[] { 1.0, -1.0 }), check: false))
    Check(!uncheckedChol.Success && uncheckedChol.Info == 2, "sparse unchecked cholesky info");
sparseThrew = false;
try
{
    _ = new SparseMatrix(2, 2, new nuint[] { 0, 1 }, new nuint[] { 0 }, new[] { 1.0 });
}
catch (JabrException e)
{
    sparseThrew = e.Status == 2;
}
Check(sparseThrew, "sparse colptr length");
sparseThrew = false;
try
{
    _ = new SparseMatrix(1, 1, new nuint[] { 0, 1 }, new nuint[] { 1 }, new[] { 1.0 });
}
catch (JabrException e)
{
    sparseThrew = e.Status == 4;
}
Check(sparseThrew, "sparse row out of range");

double[] sparseRhs = { 1, 2, 3, 4 };
double[] sparseRhs2 = { 4, 3, 2, 1 };

var sparseChol = new SparseCholeskyFactor(sparseA);
Check(sparseChol.Success && sparseChol.Info == 0 && sparseChol.Rows == 4
    && sparseChol.Cols == 4, "sparse cholesky metadata");
var sparseX = sparseChol.Solve(sparseRhs);
Check(MaxResidual(denseSparseA, sparseX, sparseRhs) < 1e-10, "sparse cholesky solve");
var sparseX2 = sparseChol.Solve(sparseRhs2);
Check(MaxResidual(denseSparseA, sparseX2, sparseRhs2) < 1e-10, "sparse cholesky repeated solve");
Check(MaxResidual(denseSparseA, sparseX, sparseRhs) < 1e-10, "sparse cholesky solve unchanged");
var sparseRhsMat = Matrix.Array(new[]
{
    new[] { 1.0, 4.0 }, new[] { 2.0, 3.0 }, new[] { 3.0, 2.0 }, new[] { 4.0, 1.0 },
});
var sparseMsol = sparseChol.Solve(sparseRhsMat);
Check(sparseMsol.Rows == 4 && sparseMsol.Cols == 2, "sparse cholesky matrix rhs shape");
Check(MaxResidual(denseSparseA, new[] { sparseMsol[0, 0], sparseMsol[1, 0], sparseMsol[2, 0], sparseMsol[3, 0] },
    new[] { 1.0, 2.0, 3.0, 4.0 }) < 1e-10, "sparse cholesky matrix rhs col0");
Check(MaxResidual(denseSparseA, new[] { sparseMsol[0, 1], sparseMsol[1, 1], sparseMsol[2, 1], sparseMsol[3, 1] },
    new[] { 4.0, 3.0, 2.0, 1.0 }) < 1e-10, "sparse cholesky matrix rhs col1");
var sparseArrSol = sparseChol.Solve(sparseRhsMat.ToArray());
Check(sparseArrSol.GetLength(0) == 4 && sparseArrSol.GetLength(1) == 2
    && Near(sparseArrSol[2, 1], sparseMsol[2, 1]), "sparse cholesky 2d rhs");
sparseChol.Close();
sparseChol.Close();
Check(sparseChol.IsDisposed, "sparse cholesky closed");
sparseThrew = false;
try
{
    sparseChol.Solve(sparseRhs);
}
catch (JabrException e)
{
    sparseThrew = e.Status == 4;
}
Check(sparseThrew, "sparse cholesky solve after close");
sparseChol.Dispose();

using (var sparseLdlt = new SparseLDLTFactor(sparseA))
{
    Check(sparseLdlt.Success && sparseLdlt.Info == 0, "sparse ldlt metadata");
    var lx = sparseLdlt.Solve(sparseRhs);
    Check(MaxResidual(denseSparseA, lx, sparseRhs) < 1e-10, "sparse ldlt solve");
    var lx2 = sparseLdlt.Solve(sparseRhs2);
    Check(MaxResidual(denseSparseA, lx2, sparseRhs2) < 1e-10, "sparse ldlt repeated solve");
    var lxMat = sparseLdlt.Solve(sparseRhsMat);
    Check(lxMat.Rows == 4 && lxMat.Cols == 2 && MaxResidual(denseSparseA,
        new[] { lxMat[0, 0], lxMat[1, 0], lxMat[2, 0], lxMat[3, 0] },
        new[] { 1.0, 2.0, 3.0, 4.0 }) < 1e-10, "sparse ldlt matrix rhs");
}

using (var sparseLu = new SparseLUFactor(sparseA))
{
    Check(sparseLu.Success && sparseLu.Info == 0, "sparse lu metadata");
    var ux = sparseLu.Solve(sparseRhs);
    Check(MaxResidual(denseSparseA, ux, sparseRhs) < 1e-10, "sparse lu solve");
    var ux2 = sparseLu.Solve(sparseRhs2);
    Check(MaxResidual(denseSparseA, ux2, sparseRhs2) < 1e-10, "sparse lu repeated solve");
    var uxMat = sparseLu.Solve(sparseRhsMat.ToArray());
    Check(uxMat.GetLength(0) == 4 && Near(uxMat[0, 1], ux2[0]), "sparse lu 2d rhs");
}

using (var sparseQr = new SparseQRFactor(SparseMatrix.FromDense(tall)))
{
    Check(sparseQr.Success && sparseQr.Rows == 4 && sparseQr.Cols == 2, "sparse qr metadata");
    var qsol = sparseQr.Solve(new[] { 1.0, 2.0, 3.0, 4.0 });
    Check(qsol.Length == 2 && Near(qsol[0], 1.0) && Near(qsol[1], 1.0), "sparse qr least squares");
    var qsol2 = sparseQr.Solve(new[] { 1.0, 1.0, 1.0, 1.0 });
    Check(qsol2.Length == 2 && Near(qsol2[0], 1.0) && Near(qsol2[1], 0.0),
        "sparse qr repeated solve");
    var qbMat = Matrix.Array(new[] { new[] { 1.0 }, new[] { 2.0 }, new[] { 3.0 }, new[] { 4.0 } });
    var qsolMat = sparseQr.Solve(qbMat);
    Check(qsolMat.Rows == 2 && qsolMat.Cols == 1 && Near(qsolMat[0, 0], 1.0)
        && Near(qsolMat[1, 0], 1.0), "sparse qr matrix rhs");
    var qsolArr = sparseQr.Solve(qbMat.ToArray());
    Check(qsolArr.GetLength(0) == 2 && Near(qsolArr[1, 0], 1.0), "sparse qr 2d rhs");
}

using (var wsSparseLu = ws.SparseLu(sparseA))
{
    var wsSol = wsSparseLu.Solve(sparseRhs);
    Check(MaxResidual(denseSparseA, wsSol, sparseRhs) < 1e-10, "workspace sparse lu");
}
using (var wsSparseChol = ws.SparseCholesky(sparseA))
{
    Check(wsSparseChol.Success, "workspace sparse cholesky");
}
using (var wsSparseLdlt = ws.SparseLdlt(sparseA))
{
    Check(wsSparseLdlt.Success, "workspace sparse ldlt");
}
using (var wsSparseQr = ws.SparseQr(SparseMatrix.FromDense(tall)))
{
    Check(wsSparseQr.Success, "workspace sparse qr");
}

sparseThrew = false;
try
{
    _ = new SparseCholeskyFactor(SparseMatrix.FromDense(
        Matrix.Array(new[] { new[] { 1.0, 2.0 }, new[] { 2.0, 1.0 } })));
}
catch (JabrException e)
{
    sparseThrew = e.IsNotPositiveDefinite;
}
Check(sparseThrew, "sparse cholesky not positive definite");

sparseThrew = false;
try
{
    _ = new SparseLDLTFactor(SparseMatrix.FromDense(
        Matrix.Array(new[] { new[] { 1.0, 2.0 }, new[] { 2.0, 4.0 } })));
}
catch (JabrException e)
{
    sparseThrew = e.IsSingular;
}
Check(sparseThrew, "sparse ldlt singular");

sparseThrew = false;
try
{
    _ = new SparseLUFactor(SparseMatrix.FromDense(
        Matrix.Array(new[] { new[] { 1.0, 2.0 }, new[] { 2.0, 4.0 } })));
}
catch (JabrException e)
{
    sparseThrew = e.IsSingular;
}
Check(sparseThrew, "sparse lu singular");

sparseThrew = false;
try
{
    _ = new SparseQRFactor(SparseMatrix.FromDense(a23));
}
catch (JabrException e)
{
    sparseThrew = e.Status == 2;
}
Check(sparseThrew, "sparse qr wide rejected");

sparseThrew = false;
try
{
    _ = new SparseLUFactor(SparseMatrix.FromDense(a23));
}
catch (JabrException e)
{
    sparseThrew = e.Status == 2;
}
Check(sparseThrew, "sparse lu non-square rejected");

using (var sparseCholCheck = new SparseCholeskyFactor(sparseA))
{
    sparseThrew = false;
    try
    {
        sparseCholCheck.Solve(new[] { 1.0, 2.0, 3.0 });
    }
    catch (JabrException e)
    {
        sparseThrew = e.Status == 2;
    }
    Check(sparseThrew, "sparse wrong rhs length");
    sparseThrew = false;
    try
    {
        sparseCholCheck.Solve(Matrix.Array(new[] { new[] { 1.0 }, new[] { 2.0 }, new[] { 3.0 } }));
    }
    catch (JabrException e)
    {
        sparseThrew = e.Status == 2;
    }
    Check(sparseThrew, "sparse wrong matrix rhs rows");
}

// The trust check for a native/ tree found from the compile-time path.
if (!OperatingSystem.IsWindows())
{
    var requireTrusted = typeof(JabrInfo).Assembly.GetType("Jabr.Trust")!.GetMethod(
        "RequireTrusted", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
    string Trusted(string dir)
    {
        try { return (string)requireTrusted.Invoke(null, new object[] { dir })!; }
        catch (System.Reflection.TargetInvocationException e) when (e.InnerException != null) { throw e.InnerException; }
    }
    var root = Directory.CreateTempSubdirectory("jabr-trust-");
    try
    {
        var native = Directory.CreateDirectory(Path.Combine(root.FullName, "tree", "native")).FullName;
        // A private tree is trusted (resolved: the temporary directory may
        // itself be behind a link, as on macOS).
        var real = Trusted(native);
        // The resolved tree is returned, never a link that could be
        // repointed after the check.
        var link = Path.Combine(root.FullName, "link");
        Directory.CreateSymbolicLink(link, native);
        Check(Trusted(link) == real, "the trusted tree is returned resolved");
        File.SetUnixFileMode(Path.Combine(root.FullName, "tree"),
            UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute | UnixFileMode.OtherWrite
            | UnixFileMode.OtherExecute);
        var refused = false;
        try { Trusted(native); }
        catch (JabrException e) { refused = e.Message.Contains("other users can write"); }
        Check(refused, "a world-writable parent is refused");
    }
    finally
    {
        root.Delete(true);
    }
}

Console.WriteLine("All C# tests passed.");
