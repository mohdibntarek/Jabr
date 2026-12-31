# Full Mojo example

Run the complete example from the repository root:

```sh
python3 mojo/run.py mojo/examples/usage.mojo
```

It runs the contents of `mojo/examples/usage.mojo`:

```mojo
from jabr import Workspace, array, jabr_has_type, load


def main() raises:
    load()
    var ws = Workspace(2)

    var a = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var b = array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    var c = ws.mul(a, b)
    print("A * B =", c[0, 0], c[0, 1], c[1, 0], c[1, 1])

    var spd = array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
    var chol = ws.cholesky(spd)
    var solution = chol.solve_vec([1.0, 2.0, 3.0])
    print("Cholesky solve =", solution[0], solution[1], solution[2], "det =", chol.det())
    print("f64 available:", jabr_has_type("f64"))

    var qr = ws.qr(a, False)
    print("QR shapes:", qr.q().rows, qr.q().cols, qr.r().rows, qr.r().cols)

    var eig = ws.eigen_sym(spd)
    var w = eig.values()
    print("Symmetric eigenvalues =", w[0], w[1], w[2])
    var svd = ws.svd(a)
    var s = svd.s()
    print("Singular values =", s[0], s[1], "U:", svd.u().rows, "x", svd.u().cols)
```
