# Full Swift example

Build and run the example from the repository root:

```sh
swift run --package-path swift JabrUsage
```

It runs `swift/examples/Usage.swift`:

```swift
import Foundation
import Jabr

do {
    try JabrInfo.load()

    let ws = try Workspace(maxThreads: 2)

    // LinearAlgebra-style API.
    let a = Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    let b = Matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    let c = try ws.mul(a, b)
    print("A * B = [\(c[0, 0]) \(c[0, 1]); \(c[1, 0]) \(c[1, 1])]")

    let spd = Matrix([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
    let chol = try ws.cholesky(spd)
    let solution = try chol.solve([1.0, 2.0, 3.0])
    print("Cholesky solve = \(solution), det = \(chol.det())")

    // NumPy-style API.
    let qr = try NumPy.qr(a.transpose)
    print("QR: Q is \(qr.q.rows)x\(qr.q.cols), R is \(qr.r.rows)x\(qr.r.cols)")

    // Eigen and singular value decompositions.
    let eig = try ws.eigenSym(spd) // real ascending eigenvalues
    print("eigenvalues = \(eig.values())")
    let svd = try ws.svd(a) // thin: U 2x2, S length 2, Vt 2x3
    print("singular values = \(svd.S()), rank = \(try NumPy.matrixRank(a))")
    print("f64 available:", try JabrInfo.hasType("f64"))
} catch {
    fatalError("Jabr Swift example failed: \(error)")
}
```
