open System
open Jabr
open Jabr.FSharp

let check (ok: bool) (msg: string) =
    if not ok then failwithf "assertion failed: %s" msg

let near (a: double) (b: double) (tol: double) = abs (a - b) <= tol

let throwsJabr (action: unit -> unit) (predicate: JabrException -> bool) (message: string) =
    let mutable ok = false
    try
        action ()
    with
    | :? JabrException as e -> ok <- predicate e
    check ok message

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

    // Sparse direct factorizations (0-based CSC).
    let maxResidual (m: Matrix) (x: double[]) (b: double[]) =
        let mutable worst = 0.0
        for i in 0 .. m.Rows - 1 do
            let mutable sum = 0.0
            for j in 0 .. m.Cols - 1 do
                sum <- sum + m.[i, j] * x.[j]
            worst <- max worst (abs (sum - b.[i]))
        worst

    let sparseA =
        SparseMatrix.FromTriplets(
            4, 4,
            [| 0; 1; 0; 1; 2; 1; 2; 3; 2; 3 |],
            [| 0; 0; 1; 1; 1; 2; 2; 2; 3; 3 |],
            [| 4.0; 1.0; 1.0; 4.0; 1.0; 1.0; 4.0; 1.0; 1.0; 4.0 |])
    check (sparseA.Rows = 4 && sparseA.Cols = 4 && sparseA.Nnz = 10) "sparse from triplets"
    check (sparseA.ColPtr() = [| 0; 2; 5; 8; 10 |]) "sparse colptr"
    check (sparseA.RowVal() = [| 0; 1; 0; 1; 2; 1; 2; 3; 2; 3 |]) "sparse rowval"
    let denseSparseA = sparseA.ToDense()
    check (near denseSparseA.[1, 2] 1.0 1e-12 && near denseSparseA.[3, 3] 4.0 1e-12) "sparse to dense"
    let duplicateSparse =
        SparseMatrix.FromTriplets(2, 2, [| 0; 0; 1 |], [| 0; 0; 1 |], [| 1.0; 2.0; 3.0 |])
    check (duplicateSparse.Nnz = 2 && near ((duplicateSparse.NzVal()).[0]) 3.0 1e-12)
        "sparse duplicate triplets summed"
    let sparseFromDense = SparseMatrix.FromDense(spd)
    check (sparseFromDense.Nnz = 7 && near ((sparseFromDense.ToDense()).[2, 1]) 1.0 1e-12)
        "sparse from dense"

    throwsJabr (fun () -> SparseMatrix.FromTriplets(2, 2, [| 2 |], [| 0 |], [| 1.0 |]) |> ignore)
        (fun e -> e.Status = 4) "sparse triplet out of range"
    // Non-canonical input is rejected naming Canonicalize, which sorts and sums.
    throwsJabr (fun () -> SparseMatrix(2, 2, [| 0un; 2un; 4un |], [| 1un; 0un; 1un; 0un |], [| 1.0; 4.0; 3.0; 1.0 |]) |> ignore)
        (fun e -> e.Status = 4 && e.Message.Contains("Canonicalize")) "sparse unsorted rows rejected"
    throwsJabr (fun () -> SparseMatrix(2, 1, [| 0un; 3un |], [| 1un; 0un; 1un |], [| 1.0; 1.0; 1.0 |]) |> ignore)
        (fun e -> e.Status = 4 && e.Message.Contains("Canonicalize")) "sparse duplicate row indices"
    let unsortedRows = [| 1; 0; 0; 1; 0 |]
    let unsortedSparse =
        SparseMatrix.Canonicalize(2, 2, [| 0; 3; 5 |], unsortedRows, [| 1.0; 3.0; 1.0; 3.0; 1.0 |])
    check (unsortedRows.[0] = 1 && unsortedSparse.RowVal() = [| 0; 1; 0; 1 |]
           && unsortedSparse.NzVal() = [| 4.0; 1.0; 1.0; 3.0 |]) "sparse canonicalize sorts and sums"
    using (LinearAlgebra.sparseLu unsortedSparse) (fun f ->
        check (maxResidual (unsortedSparse.ToDense()) (f.Solve([| 5.0; 4.0 |])) [| 5.0; 4.0 |] < 1e-12)
            "sparse canonicalized solve")
    // Lower-only input equals the full matrix; upper-only is rejected; unchecked
    // Cholesky of an indefinite matrix reports the first bad pivot in Info.
    using (LinearAlgebra.sparseCholesky (SparseMatrix(2, 2, [| 0un; 2un; 3un |], [| 0un; 1un; 1un |], [| 4.0; 1.0; 3.0 |]))) (fun f ->
        let full = SparseMatrix(2, 2, [| 0un; 2un; 4un |], [| 0un; 1un; 0un; 1un |], [| 4.0; 1.0; 1.0; 3.0 |])
        check (maxResidual (full.ToDense()) (f.Solve([| 5.0; 4.0 |])) [| 5.0; 4.0 |] < 1e-12)
            "sparse cholesky lower-only")
    throwsJabr (fun () ->
        LinearAlgebra.sparseCholesky (SparseMatrix(2, 2, [| 0un; 1un; 3un |], [| 0un; 0un; 1un |], [| 4.0; 1.0; 3.0 |])) |> ignore)
        (fun e -> e.Status = 4) "sparse cholesky upper-only rejected"
    using (LinearAlgebra.sparseCholeskyCheck (SparseMatrix(2, 2, [| 0un; 1un; 2un |], [| 0un; 1un |], [| 1.0; -1.0 |])) false) (fun f ->
        check (not f.Success && f.Info = 2) "sparse unchecked cholesky info")
    throwsJabr (fun () -> SparseMatrix(2, 2, [| 0un; 1un |], [| 0un |], [| 1.0 |]) |> ignore)
        (fun e -> e.Status = 2) "sparse colptr length"
    throwsJabr (fun () -> SparseMatrix(1, 1, [| 0un; 1un |], [| 1un |], [| 1.0 |]) |> ignore)
        (fun e -> e.Status = 4) "sparse row out of range"

    let sparseRhs = [| 1.0; 2.0; 3.0; 4.0 |]
    let sparseRhs2 = [| 4.0; 3.0; 2.0; 1.0 |]
    let sparseChol = ws.SparseCholesky(sparseA)
    check (sparseChol.Success && sparseChol.Info = 0 && sparseChol.Rows = 4 && sparseChol.Cols = 4)
        "sparse chol metadata"
    let sparseX = sparseChol.Solve(sparseRhs)
    check (maxResidual denseSparseA sparseX sparseRhs < 1e-10) "sparse chol solve"
    let sparseX2 = sparseChol.Solve(sparseRhs2)
    check (maxResidual denseSparseA sparseX2 sparseRhs2 < 1e-10) "sparse chol repeated solve"
    check (maxResidual denseSparseA sparseX sparseRhs < 1e-10) "sparse chol solve unchanged"
    let sparseRhsMat =
        LinearAlgebra.array
            [| [| 1.0; 4.0 |]; [| 2.0; 3.0 |]; [| 3.0; 2.0 |]; [| 4.0; 1.0 |] |]
    let sparseMsol = sparseChol.Solve(sparseRhsMat)
    check (sparseMsol.Rows = 4 && sparseMsol.Cols = 2) "sparse chol matrix rhs shape"
    check (maxResidual denseSparseA [| sparseMsol.[0, 0]; sparseMsol.[1, 0]; sparseMsol.[2, 0]; sparseMsol.[3, 0] |]
            [| 1.0; 2.0; 3.0; 4.0 |] < 1e-10) "sparse chol matrix rhs col0"
    let sparseArrSol = sparseChol.Solve(sparseRhsMat.ToArray())
    check (sparseArrSol.GetLength(0) = 4 && sparseArrSol.GetLength(1) = 2
           && near sparseArrSol.[2, 1] sparseMsol.[2, 1] 1e-10) "sparse chol 2d rhs"
    sparseChol.Dispose()
    sparseChol.Dispose()
    check sparseChol.IsDisposed "sparse chol disposed"
    throwsJabr (fun () -> sparseChol.Solve(sparseRhs) |> ignore)
        (fun e -> e.Status = 4) "sparse chol solve after dispose"

    let sparseLdlt = ws.SparseLdlt(sparseA)
    check (sparseLdlt.Success && sparseLdlt.Info = 0) "sparse ldlt metadata"
    let ldSparseSol = sparseLdlt.Solve(sparseRhs)
    check (maxResidual denseSparseA ldSparseSol sparseRhs < 1e-10) "sparse ldlt solve"
    let ldSparseSol2 = sparseLdlt.Solve(sparseRhs2)
    check (maxResidual denseSparseA ldSparseSol2 sparseRhs2 < 1e-10) "sparse ldlt repeated solve"
    let ldSparseMat = sparseLdlt.Solve(sparseRhsMat)
    check (ldSparseMat.Rows = 4 && ldSparseMat.Cols = 2
           && maxResidual denseSparseA [| ldSparseMat.[0, 0]; ldSparseMat.[1, 0]; ldSparseMat.[2, 0]; ldSparseMat.[3, 0] |]
               [| 1.0; 2.0; 3.0; 4.0 |] < 1e-10) "sparse ldlt matrix rhs"
    sparseLdlt.Dispose()

    let sparseLu = LinearAlgebra.sparseLu sparseA
    check (sparseLu.Success && sparseLu.Info = 0) "sparse lu metadata"
    let luSparseSol = sparseLu.Solve(sparseRhs)
    check (maxResidual denseSparseA luSparseSol sparseRhs < 1e-10) "sparse lu solve"
    let luSparseSol2 = sparseLu.Solve(sparseRhs2)
    check (maxResidual denseSparseA luSparseSol2 sparseRhs2 < 1e-10) "sparse lu repeated solve"
    let luSparseArr = sparseLu.Solve(sparseRhsMat.ToArray())
    check (luSparseArr.GetLength(0) = 4 && near luSparseArr.[0, 1] luSparseSol2.[0] 1e-10)
        "sparse lu 2d rhs"
    sparseLu.Dispose()

    let sparseTall = SparseMatrix.FromDense(tall)
    let sparseQr = ws.SparseQr(sparseTall)
    check (sparseQr.Success && sparseQr.Rows = 4 && sparseQr.Cols = 2) "sparse qr metadata"
    let qSparseSol = sparseQr.Solve([| 1.0; 2.0; 3.0; 4.0 |])
    check (qSparseSol.Length = 2 && near qSparseSol.[0] 1.0 1e-10 && near qSparseSol.[1] 1.0 1e-10)
        "sparse qr least squares"
    let qSparseSol2 = sparseQr.Solve([| 1.0; 1.0; 1.0; 1.0 |])
    check (qSparseSol2.Length = 2 && near qSparseSol2.[0] 1.0 1e-10 && near qSparseSol2.[1] 0.0 1e-10)
        "sparse qr repeated solve"
    let qBMat = LinearAlgebra.array [| [| 1.0 |]; [| 2.0 |]; [| 3.0 |]; [| 4.0 |] |]
    let qSparseMat = sparseQr.Solve(qBMat)
    check (qSparseMat.Rows = 2 && qSparseMat.Cols = 1 && near qSparseMat.[0, 0] 1.0 1e-10
           && near qSparseMat.[1, 0] 1.0 1e-10) "sparse qr matrix rhs"
    let qSparseArr = sparseQr.Solve(qBMat.ToArray())
    check (qSparseArr.GetLength(0) = 2 && near qSparseArr.[1, 0] 1.0 1e-10) "sparse qr 2d rhs"
    throwsJabr (fun () -> sparseQr.Solve([| 1.0; 2.0; 3.0 |]) |> ignore)
        (fun e -> e.Status = 2) "sparse qr wrong rhs length"
    sparseQr.Dispose()

    let sparseLdltFree = LinearAlgebra.sparseLdlt sparseA
    check (maxResidual denseSparseA (sparseLdltFree.Solve(sparseRhs)) sparseRhs < 1e-10)
        "linear algebra sparse ldlt"
    sparseLdltFree.Dispose()
    let sparseCholCheck = LinearAlgebra.sparseCholeskyCheck sparseA true
    check sparseCholCheck.Success "linear algebra sparse cholesky check"
    sparseCholCheck.Dispose()

    let nonSpdSparse = SparseMatrix.FromDense(LinearAlgebra.array [| [| 1.0; 2.0 |]; [| 2.0; 1.0 |] |])
    throwsJabr (fun () -> LinearAlgebra.sparseCholesky nonSpdSparse |> ignore)
        (fun e -> e.IsNotPositiveDefinite) "sparse chol not positive definite"
    let singularSparse = SparseMatrix.FromDense(LinearAlgebra.array [| [| 1.0; 2.0 |]; [| 2.0; 4.0 |] |])
    throwsJabr (fun () -> LinearAlgebra.sparseLdlt singularSparse |> ignore)
        (fun e -> e.IsSingular) "sparse ldlt singular"
    throwsJabr (fun () -> LinearAlgebra.sparseLu singularSparse |> ignore)
        (fun e -> e.IsSingular) "sparse lu singular"
    throwsJabr (fun () -> LinearAlgebra.sparseQr (SparseMatrix.FromDense(wide)) |> ignore)
        (fun e -> e.Status = 2) "sparse qr wide rejected"
    throwsJabr (fun () -> LinearAlgebra.sparseLu (SparseMatrix.FromDense(wide)) |> ignore)
        (fun e -> e.Status = 2) "sparse lu non-square rejected"

    Console.WriteLine("All F# tests passed.")
    0
