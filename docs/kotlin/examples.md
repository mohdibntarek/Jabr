# Full Kotlin example

The Kotlin API uses the Java wrapper classes; this complete example exercises
both syntax styles. Build the wrapper classes first (see the
[Kotlin quick start](index.md)):

```sh
mkdir -p java-build
javac --release 22 -d java-build $(find java/src -name '*.java')
```

Save as `Usage.kt`:

```kotlin
import jabr.Jabr
import jabr.Matrix
import jabr.NumPy
import jabr.Workspace

fun main() {
    Jabr.load()
    Workspace(2).use { ws ->
        val a = Matrix.array(arrayOf(
            doubleArrayOf(1.0, 2.0, 3.0),
            doubleArrayOf(4.0, 5.0, 6.0)
        ))
        val b = Matrix.array(arrayOf(
            doubleArrayOf(1.0, 0.0),
            doubleArrayOf(0.0, 1.0),
            doubleArrayOf(1.0, 1.0)
        ))
        println("A * B = ${ws.mul(a, b)}")

        // Dense factorization object.
        val spd = Matrix.array(arrayOf(
            doubleArrayOf(4.0, 1.0, 0.0),
            doubleArrayOf(1.0, 4.0, 1.0),
            doubleArrayOf(0.0, 1.0, 4.0)
        ))
        val chol = ws.cholesky(spd)
        val solution = chol.solve(doubleArrayOf(1.0, 2.0, 3.0))
        println("Cholesky solve = ${solution.contentToString()}")
        println("det = ${chol.det()}")

        // NumPy-style API.
        val qr = NumPy.qr(a.transpose())
        println("QR shapes: Q=${qr[0].rows()}x${qr[0].cols()}, R=${qr[1].rows()}x${qr[1].cols()}")

        // Eigen and singular value decompositions.
        val eig = ws.eigenSym(spd)
        println("eigenvalues = ${eig.values().contentToString()}")
        val svd = ws.svd(a)
        println("singular values = ${svd.S().contentToString()}, rank = ${NumPy.matrixRank(a)}")
        println("f64 available: ${Jabr.hasType("f64")}")
    }
}
```

Compile and run with FFM native access:

```sh
kotlinc -cp java-build Usage.kt -include-runtime -d usage.jar
java --enable-native-access=ALL-UNNAMED -cp "java-build:usage.jar" UsageKt
```
