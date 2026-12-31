# Full Java example

The complete runnable example is `java/examples/jabr/examples/Usage.java`.

```java
package jabr.examples;

import java.util.Arrays;
import jabr.Jabr;
import jabr.Matrix;
import jabr.NumPy;
import jabr.Workspace;

public final class Usage {
    public static void main(String[] args) {
        Jabr.load();
        try (Workspace ws = new Workspace(2)) {
            Matrix a = Matrix.array(new double[][] {{1, 2, 3}, {4, 5, 6}});
            Matrix b = Matrix.array(new double[][] {{1, 0}, {0, 1}, {1, 1}});
            Matrix c = ws.mul(a, b);
            System.out.println("A * B = " + c);

            Matrix spd = Matrix.array(new double[][] {
                {4, 1, 0}, {1, 4, 1}, {0, 1, 4}
            });
            var chol = ws.cholesky(spd);
            double[] solution = chol.solve(new double[] {1, 2, 3});
            System.out.println("Cholesky solve = " + Arrays.toString(solution));
            System.out.println("det = " + chol.det());

            Matrix[] qr = NumPy.qr(a.transpose());
            System.out.println("QR shapes: Q=" + qr[0].rows() + "x" + qr[0].cols()
                    + ", R=" + qr[1].rows() + "x" + qr[1].cols());

            var eig = ws.eigenSym(spd); // real ascending eigenvalues
            System.out.println("eigenvalues = " + Arrays.toString(eig.values()));
            var svd = ws.svd(a); // thin: U 2x2, S length 2, Vt 2x3
            System.out.println("singular values = " + Arrays.toString(svd.S())
                    + ", rank = " + NumPy.matrixRank(a));
            System.out.println("f64 available: " + Jabr.hasType("f64"));
        }
    }
}
```
