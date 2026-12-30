using Jabr;
using static Jabr.NumPy;

static void Check(bool ok, string message)
{
    if (!ok) throw new Exception("assertion failed: " + message);
}

static bool Near(double a, double b, double tol = 1e-10) => Math.Abs(a - b) <= tol;

JabrInfo.Load();
Check(JabrInfo.Version == 3, "ABI version");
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

Console.WriteLine("All C# tests passed.");
