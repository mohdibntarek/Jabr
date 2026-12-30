# NumPy-style API (F#)

Module `NumPy` provides `zeros`, `ones`, `eye`, `array`, `array2D`,
`matmul`, `matmulVec`, `dotMat`, `dot`, `vdot`, `outer`, `normVec`, `normMat`,
`trace`, `solve`, `solveVec`, `inv`, `det`, `slogdet`, `cholesky`,
`choleskyUpper`, `qr`, `qrPivoted`, `lu`, `lq`, `ldlt`, `solveTriangular` and
`solveTriangularVec`. `qr`/`lu` return tuples; `slogdet` returns
`(sign, logabsdet)`. Pivots and permutations are 0-based.
