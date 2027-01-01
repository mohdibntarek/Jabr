# Sparse factorization benchmark summary

Single-thread median factorization time in milliseconds (lower is better). All solve residuals were checked; unsupported/error entries are shown as —. SuiteSparse = CHOLMOD/UMFPACK/SPQR; MUMPS = sequential MUMPS 5.9.2; Eigen = Eigen 3.4 sparse module; faer = faer 0.24.4; SMF = smf 0.3.4. For `conv2d` Cholesky/LDLT, the matrix is non-symmetric and symmetric-only factorizations use one triangle (the residual is not small); those rows are excluded from the ratio statistics.

| case | factor | Jabr Julia | Jabr Zig | SuiteSparse | MUMPS | Eigen | faer | SMF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lap2d_60 | chol | 0.7793 | 0.5649 | 1.920 | 1.962 | 1.727 | 2.008 | 1.621 |
| lap2d_60 | ldlt | 0.8913 | 0.5948 | 2.610 | 2.458 | 1.739 | 1.974 | 1.657 |
| lap2d_60 | lu | 3.203 | 2.155 | 3.600 | 2.869 | 5.041 | 8.938 | — |
| lap2d_60 | qr | 3.195 | 3.746 | 7.419 | — | — | 5.985 | — |
| lap2d_120 | chol | 3.977 | 2.798 | 7.045 | 46.54 | 7.942 | 11.24 | 6.019 |
| lap2d_120 | ldlt | 4.499 | 2.996 | 17.76 | 42.46 | 8.040 | 11.41 | 6.732 |
| lap2d_120 | lu | 15.02 | 12.44 | 17.70 | 44.33 | 25.17 | 19.79 | — |
| lap2d_120 | qr | 27.21 | 24.57 | 49.29 | — | — | 44.26 | — |
| lap2d_100 | qr | 12.75 | 14.92 | 24.14 | — | — | 21.88 | — |
| lap3d_16 | chol | 3.706 | 2.753 | 5.545 | 7.231 | 16.56 | 5.612 | 5.351 |
| lap3d_16 | ldlt | 4.103 | 2.799 | 24.94 | 7.989 | 17.19 | 5.710 | 5.735 |
| lap3d_16 | lu | 9.208 | 14.50 | 11.75 | 9.260 | 46.22 | 24.43 | — |
| lap3d_20 | chol | 12.51 | 9.471 | 15.01 | 19.18 | 71.73 | 15.01 | 15.19 |
| lap3d_20 | ldlt | 16.23 | 10.19 | 123.7 | 20.10 | 79.13 | 15.29 | 18.44 |
| lap3d_20 | lu | 38.81 | 48.36 | 46.79 | 62.75 | 179.9 | 80.48 | — |
| conv2d_60 | chol | — | 0.5733 | — | 1.883 | 1.819 | 2.098 | 1.586 |
| conv2d_60 | ldlt | — | 0.5856 | — | 2.191 | 1.813 | 1.934 | 1.632 |
| conv2d_60 | lu | 6.630 | 2.191 | 3.552 | 2.736 | 5.236 | 9.055 | — |
| conv2d_60 | qr | 3.062 | 3.610 | 7.131 | — | — | 6.089 | — |
| elastic_16 | chol | 0.2322 | 0.1423 | 0.7337 | 0.8437 | 0.5268 | 0.4790 | 0.3273 |
| elastic_16 | ldlt | 0.2227 | 0.1465 | 0.8966 | 0.8961 | 0.4366 | 0.5010 | 0.4411 |
| elastic_20 | chol | 0.3670 | 0.2120 | 1.014 | 1.373 | 0.7429 | 0.8750 | 0.5891 |
| elastic_20 | ldlt | 0.3783 | 0.2332 | 1.370 | 1.608 | 0.7306 | 0.8290 | 0.8587 |
| kkt_10 | ldlt | 0.0151 | 0.0119 | 0.0984 | 0.1751 | 0.0327 | 0.0360 | 0.0728 |
| kkt_10 | lu | 0.0848 | 0.0486 | 0.2029 | 0.2078 | 0.1048 | 0.1080 | — |
| kkt_10 | qr | 0.1074 | 0.0475 | 0.2198 | — | 0.2042 | 0.1270 | — |
| kkt_20 | ldlt | 0.1281 | 0.0488 | 0.4349 | 0.7334 | 0.1852 | 0.2270 | 0.3117 |
| kkt_20 | lu | 0.5771 | 0.2606 | 0.6880 | 0.8094 | 0.7906 | 0.8470 | — |
| kkt_20 | qr | 0.2694 | 0.3227 | 0.9970 | — | 6.806 | 1.488 | — |
| random_200 | lu | 0.2303 | 0.2231 | 0.6050 | 0.5842 | 0.4636 | 0.6470 | — |
| random_200 | qr | 0.2499 | 0.2709 | 0.6848 | — | 1.142 | 0.5140 | — |
| random_500 | lu | 1.011 | 0.8598 | 1.921 | 1.976 | 2.644 | 1.396 | — |
| random_500 | qr | 1.539 | 2.061 | 2.813 | — | 13.36 | 2.994 | — |
| block_256 | lu | 0.0475 | 0.0187 | 0.1595 | 0.1907 | 0.0540 | 0.0500 | — |
| dense_180 | chol | 0.1455 | 0.1687 | 0.5972 | 0.5119 | 0.8855 | 0.2760 | 0.2876 |
| dense_200 | chol | 0.1480 | 0.2029 | 0.6955 | 0.6251 | 1.089 | 0.3630 | 0.3704 |
| dense_200 | ldlt | 0.1576 | 0.2099 | 1.625 | 0.7672 | 1.095 | 0.3540 | 0.3831 |
| dense_200 | lu | 0.2380 | 0.1970 | 1.058 | 0.8953 | 0.6099 | 0.5920 | — |
| dense_200 | qr | 0.4373 | 0.6784 | 1.488 | — | 2.266 | 1.223 | — |
| tall_200 | qr | 0.0203 | 0.0172 | 0.1053 | — | 0.0196 | 0.0510 | — |
| wide_200 | qr | 0.0264 | 0.0233 | 0.1062 | — | 0.2936 | — | — |

## Head-to-head ratios and wins

| engine | valid cases | faster than best external | median time / best external | geomean time / best external |
|---|---:|---:|---:|---:|
| Jabr Julia | 39 | 35/39 | 0.623x | 0.632x |
| Jabr Zig | 39 | 37/39 | 0.515x | 0.505x |

Per-engine wins (Jabr Zig faster than that engine on valid cases):

| external engine | Zig faster | median Zig / engine |
|---|---:|---:|
| suitesparse | 37/39 | 0.294x |
| mumps | 27/28 | 0.284x |
| eigen | 35/35 | 0.314x |
| faer | 38/38 | 0.412x |
| smf | 17/17 | 0.445x |

## Symmetric Cholesky/LDLT suite (SMF comparison)

| case | factor | Jabr Julia | Jabr Zig | SMF |
|---|---|---:|---:|---:|
| lap2d_20 | chol | 0.0674 | 0.0345 | 0.0654 |
| lap2d_60 | chol | 0.9795 | 0.5274 | 1.567 |
| lap2d_120 | chol | 3.941 | 2.649 | 6.660 |
| lap3d_12 | chol | 0.9980 | 0.6200 | 1.813 |
| lap3d_16 | chol | 3.858 | 2.664 | 5.530 |
| lap3d_20 | chol | 13.00 | 9.476 | 17.02 |
| elastic_8 | chol | 0.0427 | 0.0345 | 0.0450 |
| elastic_16 | chol | 0.2491 | 0.1314 | 0.3087 |
| elastic_20 | chol | 0.3870 | 0.2141 | 0.5913 |
| dense_180 | chol | 0.1589 | 0.1731 | 0.3170 |
| dense_200 | chol | 0.1569 | 0.2090 | 0.3987 |
| lap2d_20 | ldlt | 0.0657 | 0.0335 | 0.0859 |
| lap2d_60 | ldlt | 0.9139 | 0.5691 | 1.638 |
| lap2d_120 | ldlt | 4.766 | 2.825 | 6.385 |
| lap3d_12 | ldlt | 0.9652 | 0.6486 | 1.927 |
| lap3d_16 | ldlt | 3.977 | 2.806 | 5.773 |
| lap3d_20 | ldlt | 16.96 | 10.02 | 16.38 |
| elastic_8 | ldlt | 0.0370 | 0.0320 | 0.0696 |
| elastic_16 | ldlt | 0.2352 | 0.1371 | 0.4384 |
| elastic_20 | ldlt | 0.3862 | 0.2298 | 0.8644 |
| kkt_10 | ldlt | 0.0158 | 0.0116 | 0.0684 |
| kkt_20 | ldlt | 0.1359 | 0.0526 | 0.3066 |
| denseindef_120 | ldlt | 0.1518 | 0.0846 | 0.1348 |
| dense_180 | ldlt | 0.1630 | 0.1787 | 0.2854 |
| dense_200 | ldlt | 0.1585 | 0.2492 | 0.3745 |

## Residual audit

Validated residuals (square and wide solves: ||A x - b|| / ||b||; tall QR: least-squares residual).

| engine | ok rows | max residual (non-conv2d symmetric factor) |
|---|---:|---:|
| julia | 39 | 7.084e-01 |
| zig | 41 | 7.084e-01 |
| suitesparse | 39 | 7.084e-01 |
| mumps | 30 | 3.641e-13 |
| eigen | 37 | 7.084e-01 |
| faer | 40 | 7.084e-01 |
| smf | 19 | 2.594e-13 |
