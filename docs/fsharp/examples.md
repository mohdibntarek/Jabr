# Full F# example

Build and run the complete example from the repository root:

```sh
dotnet run --project fsharp/examples/Jabr.Example.fsproj
```

It runs the contents of `fsharp/examples/Program.fs`:

```fsharp
open System
open Jabr.FSharp

[<EntryPoint>]
let main _ =
    JabrInfo.load ()
    use ws = new Workspace(2)

    let a = LinearAlgebra.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
    let b = LinearAlgebra.array [| [| 1.0; 0.0 |]; [| 0.0; 1.0 |]; [| 1.0; 1.0 |] |]
    let c = a * b
    printfn "A * B = %O" c

    let spd = LinearAlgebra.array [| [| 4.0; 1.0; 0.0 |]; [| 1.0; 4.0; 1.0 |]; [| 0.0; 1.0; 4.0 |] |]
    let chol = ws.Cholesky(spd)
    let solution = chol.Solve([| 1.0; 2.0; 3.0 |])
    printfn "Cholesky solve = %A, det = %g" solution (chol.Det())

    let q, r = NumPy.qr a
    printfn "QR shapes: Q=%dx%d, R=%dx%d" q.Rows q.Cols r.Rows r.Cols
    let eig = ws.EigenSym(spd, false) // real ascending eigenvalues
    printfn "eigenvalues = %A" (eig.Values())
    let svd = ws.Svd(a, false) // thin: U 2x2, S length 2, Vt 2x3
    printfn "singular values = %A, rank = %d" (svd.S()) (NumPy.matrixRank a)
    printfn "f64 available: %b" (JabrInfo.hasType "f64")
    0
```
