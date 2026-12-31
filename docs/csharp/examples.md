# Full C# / .NET example

Build and run the complete example from the repository root:

```sh
dotnet run --project csharp/examples/Jabr.Example.csproj
```

It runs `csharp/examples/Program.cs`:

```csharp
using Jabr;

JabrInfo.Load();
using var ws = new Workspace(2);

var a = Matrix.Array(new[] { new[] { 1.0, 2.0, 3.0 }, new[] { 4.0, 5.0, 6.0 } });
var b = Matrix.Array(new[] { new[] { 1.0, 0.0 }, new[] { 0.0, 1.0 }, new[] { 1.0, 1.0 } });
Console.WriteLine($"A * B = {ws.Mul(a, b)}");

var spd = Matrix.Array(new[] { new[] { 4.0, 1.0, 0.0 }, new[] { 1.0, 4.0, 1.0 }, new[] { 0.0, 1.0, 4.0 } });
var chol = ws.Cholesky(spd);
var solution = chol.Solve(new[] { 1.0, 2.0, 3.0 });
Console.WriteLine($"Cholesky solve = [{string.Join(", ", solution)}], det = {chol.Det()}");

var (q, r) = NumPy.Qr(a.Transpose());
Console.WriteLine($"QR shapes: Q={q.Rows}x{q.Cols}, R={r.Rows}x{r.Cols}");
var eig = ws.EigenSym(spd); // real ascending eigenvalues
Console.WriteLine($"eigenvalues = [{string.Join(", ", eig.Values())}]");
var svd = ws.Svd(a); // thin: U 2x2, S length 2, Vt 2x3
Console.WriteLine($"singular values = [{string.Join(", ", svd.S())}], rank = {NumPy.MatrixRank(a)}");
Console.WriteLine($"f64 available: {JabrInfo.HasType("f64")}");
```
