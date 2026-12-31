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
    print("f64 available:", try JabrInfo.hasType("f64"))
} catch {
    fatalError("Jabr Swift example failed: \(error)")
}
```
