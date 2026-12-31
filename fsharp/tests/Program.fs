open System
open Jabr
open Jabr.FSharp

let check (ok: bool) (msg: string) =
    if not ok then failwithf "assertion failed: %s" msg

let near (a: double) (b: double) (tol: double) = abs (a - b) <= tol

[<EntryPoint>]
let main _ =
    JabrInfo.load ()
    check (JabrInfo.version () = 4) "ABI version"
    check (JabrInfo.hasType "f64") "f64 compiled"

    use ws = new Workspace(2)
    check (ws.MaxThreads = 2) "max threads"

    let a = LinearAlgebra.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
    let b = LinearAlgebra.array [| [| 1.0; 0.0 |]; [| 0.0; 1.0 |]; [| 1.0; 1.0 |] |]
    let c = a * b
    check (c.[0, 0] = 4.0 && c.[1, 1] = 11.0) "operator *"
    let gm = a * a.T
    check (gm.[0, 0] = 14.0 && gm.[0, 1] = 32.0 && gm.[1, 1] = 77.0) "matrix * transpose"
    check ((a + a).[0, 0] = 2.0) "operator +"
    check ((a * 2.0).[1, 2] = 12.0) "scalar multiply"
    check ((-a).[0, 0] = -1.0) "unary minus"

    let x = [| 1.0; 2.0; 3.0 |]
    let y = [| 4.0; 5.0; 6.0 |]
    check (ws.Dot(x, y) = 32.0) "dot"
    check (near (ws.Nrm2(x)) (sqrt 14.0) 1e-12) "nrm2"
    check (ws.Iamax([| 1.0; -5.0; 3.0 |]) = 2) "iamax"
    let yy = Array.copy y
    ws.Axpy(2.0, x, yy)
    check (yy.[0] = 6.0 && yy.[2] = 12.0) "axpy"
    let mv = a * x
    check (mv.[0] = 14.0 && mv.[1] = 32.0) "matrix * vector"

    let spd = LinearAlgebra.array [| [| 4.0; 1.0; 0.0 |]; [| 1.0; 4.0; 1.0 |]; [| 0.0; 1.0; 4.0 |] |]
    let chol = ws.Cholesky(spd)
    check chol.Success "cholesky"
    check (near (chol.Det()) 56.0 1e-10) "chol det"
    let sol = chol.Solve([| 1.0; 2.0; 3.0 |])
    check (near (4.0 * sol.[0] + sol.[1]) 1.0 1e-10) "chol solve"
    check (near (chol.Reconstruct().[1, 1]) 4.0 1e-10) "chol reconstruct"

    let luFactor = ws.Lu(spd)
    check (near (luFactor.Det()) 56.0 1e-10) "lu det"
    let luSol = ws.Solve(spd, [| 1.0; 2.0; 3.0 |])
    check (near (4.0 * luSol.[0] + luSol.[1]) 1.0 1e-10) "solve vec"
    check (near (ws.Det(spd)) 56.0 1e-10) "det"
    let inva = ws.Inv(spd)
    check (near (ws.Mul(spd, inva).[0, 0]) 1.0 1e-10) "inv"

    let ldlt = ws.Ldlt(spd, false)
    check ldlt.Success "ldlt"
    let ldSol = ldlt.Solve([| 1.0; 2.0; 3.0 |])
    check (near (4.0 * ldSol.[0] + ldSol.[1]) 1.0 1e-10) "ldlt solve"

    let tall = LinearAlgebra.array [| [| 1.0; 0.0 |]; [| 1.0; 1.0 |]; [| 1.0; 2.0 |]; [| 1.0; 3.0 |] |]
    let qr = ws.Qr(tall, false)
    check (qr.Q().Rows = 4 && qr.Q().Cols = 2) "qr shape"
    let qrSol = qr.Solve([| 1.0; 2.0; 3.0; 4.0 |])
    check (near qrSol.[0] 1.0 1e-10 && near qrSol.[1] 1.0 1e-10) "qr solve"

    let wide = LinearAlgebra.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
    let lq = ws.Lq(wide)
    check lq.Success "lq"

    // NumPy-style API.
    let npa = NumPy.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
    let npb = NumPy.array [| [| 1.0; 0.0 |]; [| 0.0; 1.0 |]; [| 1.0; 1.0 |] |]
    let npc = NumPy.matmul npa npb
    check (npc.[0, 0] = 4.0 && npc.[1, 1] = 11.0) "numpy matmul"
    check (NumPy.matmulVec npb [| 1.0; 2.0 |] = [| 1.0; 2.0; 3.0 |]) "numpy matmul vec"
    check (NumPy.dot x y = 32.0) "numpy dot"
    check (NumPy.vdot x x = 14.0) "numpy vdot"
    check ((NumPy.outer x y).[1, 2] = 12.0) "numpy outer"
    check (near (NumPy.normVec x) (sqrt 14.0) 1e-12) "numpy norm"
    check (NumPy.trace spd = 12.0) "numpy trace"
    let npSol = NumPy.solveVec spd [| 1.0; 2.0; 3.0 |]
    check (near (4.0 * npSol.[0] + npSol.[1]) 1.0 1e-10) "numpy solve"
    let npInv = NumPy.inv spd
    check (near (NumPy.matmul spd npInv).[0, 0] 1.0 1e-10) "numpy inv"
    check (near (NumPy.det spd) 56.0 1e-10) "numpy det"
    let sign, logdet = NumPy.slogdet spd
    check (near sign 1.0 1e-10 && near logdet (log 56.0) 1e-10) "numpy slogdet"
    let npL = NumPy.cholesky spd
    check (near npL.[0, 0] 2.0 1e-10) "numpy cholesky"
    let npQ, npR = NumPy.qr npa
    check (npQ.Rows = 2 && npR.Cols = 3) "numpy qr"
    let npP, npL2, npU2 = NumPy.lu spd
    let npRec = NumPy.matmul (NumPy.matmul npP npL2) npU2
    check (near npRec.[1, 1] 4.0 1e-10) "numpy lu"
    let npLqL, npLqQ = NumPy.lq npa
    check (near (NumPy.matmul npLqL npLqQ).[1, 2] 6.0 1e-10) "numpy lq"
    let tri = NumPy.solveTriangularVec (NumPy.array [| [| 2.0; 0.0 |]; [| 1.0; 4.0 |] |]) [| 2.0; 5.0 |] true
    check (near tri.[0] 1.0 1e-12 && near tri.[1] 1.0 1e-12) "numpy solve_triangular"

    // Eigen and singular value decompositions.
    let sym = LinearAlgebra.array [| [| 2.0; 1.0; 0.0 |]; [| 1.0; 3.0; 1.0 |]; [| 0.0; 1.0; 4.0 |] |]
    let es = LinearAlgebra.eigenSym sym
    let w = es.Values()
    check (es.Hermitian && w.[0] <= w.[1] && w.[1] <= w.[2]) "eigenSym ascending"
    let esRec = es.Reconstruct()
    for i in 0 .. 2 do
        for j in 0 .. 2 do
            check (near esRec.[i, j] sym.[i, j] 1e-10) "eigenSym reconstruct"
    check (near (LinearAlgebra.eigvalsSym sym).[2] w.[2] 1e-12) "eigvalsSym"
    let rot = LinearAlgebra.array [| [| 0.0; -1.0 |]; [| 1.0; 0.0 |] |]
    let eg = LinearAlgebra.eigen rot
    let ev = eg.Values()
    check (not eg.Hermitian && near ev.[0].Imaginary 1.0 1e-12 && near ev.[1].Imaginary -1.0 1e-12) "eigen pair order"
    let egRec = eg.Reconstruct()
    check (System.Numerics.Complex.Abs(egRec.[1, 0] - System.Numerics.Complex(1.0, 0.0)) < 1e-10) "eigen reconstruct"
    check ((LinearAlgebra.eigvals rot).Length = 2) "eigvals"
    let sa = LinearAlgebra.array [| [| 3.0; 2.0; 2.0 |]; [| 2.0; 3.0; -2.0 |] |]
    let sv = LinearAlgebra.svd sa
    check (not sv.Full && sv.U().Cols = 2 && sv.Vt().Rows = 2) "thin svd shapes"
    check (near (sv.S()).[0] 5.0 1e-12 && near (sv.S()).[1] 3.0 1e-12) "svd values"
    let svRec = sv.Reconstruct()
    for i in 0 .. 1 do
        for j in 0 .. 2 do
            check (near svRec.[i, j] sa.[i, j] 1e-10) "svd reconstruct"
    check ((LinearAlgebra.svdFull sa).Vt().Rows = 3) "full svd"
    check (near (LinearAlgebra.svdvals sa).[0] 5.0 1e-12) "svdvals"
    let hw, hv = NumPy.eigh sym
    check (hw.[0] = (NumPy.eigvalsh sym).[0] && hv.Rows = 3) "numpy eigh/eigvalsh"
    let cw, cv = NumPy.eig rot
    check (near cw.[0].Imaginary 1.0 1e-12 && cv.GetLength(0) = 2) "numpy eig"
    check ((NumPy.eigvals rot).Length = 2) "numpy eigvals"
    let su, ss, svh = NumPy.svd sa
    check (su.Rows = 2 && ss.Length = 2 && svh.Rows = 3) "numpy svd"
    let _, _, tvh = NumPy.svdThin sa
    check (tvh.Rows = 2) "numpy svd thin"
    check (near (NumPy.svdvals sa).[1] 3.0 1e-12) "numpy svdvals"
    check (near (NumPy.cond sa) (5.0 / 3.0) 1e-12) "numpy cond"
    check (NumPy.matrixRank (NumPy.array [| [| 1.0; 2.0 |]; [| 2.0; 4.0 |] |]) = 1) "numpy matrixRank"
    let apa = NumPy.matmul (NumPy.matmul sa (NumPy.pinv sa)) sa
    check (near apa.[1, 2] -2.0 1e-10) "numpy pinv"

    Console.WriteLine("All F# tests passed.")
    0
