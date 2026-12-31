# Sparse factorization benchmark summary

Single-thread median factorization time in milliseconds (lower is better). All solve residuals were checked; unsupported/error entries are shown as —. SuiteSparse = CHOLMOD/UMFPACK/SPQR; MUMPS = sequential MUMPS 5.9.2; Eigen = Eigen 3.4 sparse module; faer = faer 0.24.4; SMF = smf 0.3.4. For `conv2d` Cholesky/LDLT, the matrix is non-symmetric and symmetric-only factorizations use one triangle (the residual is not small); those rows are excluded from the ratio statistics.

| case | factor | Jabr Julia | Jabr Zig | SuiteSparse | MUMPS | Eigen | faer | SMF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lap2d_60 | chol | 0.7964 | 0.6172 | 1.920 | 1.962 | 1.727 | 2.008 | 1.621 |
| lap2d_60 | ldlt | 1.028 | 0.6195 | 2.610 | 2.458 | 1.739 | 1.974 | 1.657 |
| lap2d_60 | lu | 3.663 | 2.197 | 3.600 | 2.869 | 5.041 | 8.938 | — |
| lap2d_60 | qr | 2.985 | 3.961 | 7.419 | — | — | 5.985 | — |
| lap2d_120 | chol | 3.994 | 2.808 | 7.045 | 46.54 | 7.942 | 11.24 | 6.019 |
| lap2d_120 | ldlt | 4.525 | 2.922 | 17.76 | 42.46 | 8.040 | 11.41 | 6.732 |
| lap2d_120 | lu | 13.68 | 12.19 | 17.70 | 44.33 | 25.17 | 19.79 | — |
| lap2d_120 | qr | 27.91 | 24.61 | 49.29 | — | — | 44.26 | — |
| lap2d_100 | qr | 12.83 | 14.49 | 24.14 | — | — | 21.88 | — |
| lap3d_16 | chol | 3.566 | 2.706 | 5.545 | 7.231 | 16.56 | 5.612 | 5.351 |
| lap3d_16 | ldlt | 5.223 | 2.902 | 24.94 | 7.989 | 17.19 | 5.710 | 5.735 |
| lap3d_16 | lu | 8.978 | 13.96 | 11.75 | 9.260 | 46.22 | 24.43 | — |
| lap3d_20 | chol | 12.48 | 9.511 | 15.01 | 19.18 | 71.73 | 15.01 | 15.19 |
| lap3d_20 | ldlt | 19.91 | 10.08 | 123.7 | 20.10 | 79.13 | 15.29 | 18.44 |
| lap3d_20 | lu | 37.86 | 62.99 | 46.79 | 62.75 | 179.9 | 80.48 | — |
| conv2d_60 | chol | 0.8691 | 0.5521 | — | 1.883 | 1.819 | 2.098 | 1.586 |
| conv2d_60 | ldlt | 1.126 | 0.5925 | — | 2.191 | 1.813 | 1.934 | 1.632 |
| conv2d_60 | lu | 6.159 | 2.128 | 3.552 | 2.736 | 5.236 | 9.055 | — |
| conv2d_60 | qr | 3.035 | 3.610 | 7.131 | — | — | 6.089 | — |
| elastic_16 | chol | 0.2483 | 0.1317 | 0.7337 | 0.8437 | 0.5268 | 0.4790 | 0.3273 |
| elastic_16 | ldlt | 0.2463 | 0.1330 | 0.8966 | 0.8961 | 0.4366 | 0.5010 | 0.4411 |
| elastic_20 | chol | 0.3736 | 0.2245 | 1.014 | 1.373 | 0.7429 | 0.8750 | 0.5891 |
| elastic_20 | ldlt | 0.4561 | 0.2294 | 1.370 | 1.608 | 0.7306 | 0.8290 | 0.8587 |
| kkt_10 | ldlt | 0.0152 | 0.0114 | 0.0984 | 0.1751 | 0.0327 | 0.0360 | 0.0728 |
| kkt_10 | lu | 0.0883 | 0.0588 | 0.2029 | 0.2078 | 0.1048 | 0.1080 | — |
| kkt_10 | qr | 0.0805 | 0.0508 | 0.2198 | — | 0.2042 | 0.1270 | — |
| kkt_20 | ldlt | 0.1056 | 0.0463 | 0.4349 | 0.7334 | 0.1852 | 0.2270 | 0.3117 |
| kkt_20 | lu | 0.5973 | 0.3712 | 0.6880 | 0.8094 | 0.7906 | 0.8470 | — |
| kkt_20 | qr | 0.2856 | 0.3282 | 0.9970 | — | 6.806 | 1.488 | — |
| random_200 | lu | 0.2494 | 0.2172 | 0.6050 | 0.5842 | 0.4636 | 0.6470 | — |
| random_200 | qr | 0.2280 | 0.2683 | 0.6848 | — | 1.142 | 0.5140 | — |
| random_500 | lu | 1.026 | 0.8743 | 1.921 | 1.976 | 2.644 | 1.396 | — |
| random_500 | qr | 1.498 | 2.025 | 2.813 | — | 13.36 | 2.994 | — |
| block_256 | lu | 0.0411 | 0.0443 | 0.1595 | 0.1907 | 0.0540 | 0.0500 | — |
| dense_180 | chol | 0.1299 | 0.1614 | 0.5972 | 0.5119 | 0.8855 | 0.2760 | 0.2876 |
| dense_200 | chol | 0.1585 | 0.2184 | 0.6955 | 0.6251 | 1.089 | 0.3630 | 0.3704 |
| dense_200 | ldlt | 0.4435 | 0.2253 | 1.625 | 0.7672 | 1.095 | 0.3540 | 0.3831 |
| dense_200 | lu | 0.2796 | 0.2238 | 1.058 | 0.8953 | 0.6099 | 0.5920 | — |
| dense_200 | qr | 0.4309 | 0.7142 | 1.488 | — | 2.266 | 1.223 | — |
| tall_200 | qr | 0.0219 | 0.0166 | 0.1053 | — | 0.0196 | 0.0510 | — |
| wide_200 | qr | 0.0234 | 0.0181 | 0.1062 | — | 0.2936 | — | — |

## Head-to-head ratios and wins

| engine | valid cases | faster than best external | median time / best external | geomean time / best external |
|---|---:|---:|---:|---:|
| Jabr Julia | 39 | 34/39 | 0.634x | 0.655x |
| Jabr Zig | 39 | 37/39 | 0.556x | 0.526x |

Per-engine wins (Jabr Zig faster than that engine on valid cases):

| external engine | Zig faster | median Zig / engine |
|---|---:|---:|
| suitesparse | 37/39 | 0.321x |
| mumps | 26/28 | 0.304x |
| eigen | 35/35 | 0.314x |
| faer | 38/38 | 0.495x |
| smf | 17/17 | 0.434x |

## Symmetric Cholesky/LDLT suite (SMF comparison)

| case | factor | Jabr Julia | Jabr Zig | SMF |
|---|---|---:|---:|---:|
| lap2d_20 | chol | 0.0697 | 0.0336 | 0.0654 |
| lap2d_60 | chol | 0.8040 | 0.5641 | 1.567 |
| lap2d_120 | chol | 3.828 | 2.733 | 6.660 |
| lap3d_12 | chol | 0.8701 | 0.7331 | 1.813 |
| lap3d_16 | chol | 3.492 | 2.734 | 5.530 |
| lap3d_20 | chol | 12.68 | 9.589 | 17.02 |
| elastic_8 | chol | 0.0538 | 0.0314 | 0.0450 |
| elastic_16 | chol | 0.2559 | 0.1260 | 0.3087 |
| elastic_20 | chol | 0.6290 | 0.2237 | 0.5913 |
| dense_180 | chol | 0.1505 | 0.1661 | 0.3170 |
| dense_200 | chol | 0.1540 | 0.1941 | 0.3987 |
| lap2d_20 | ldlt | 0.0613 | 0.0358 | 0.0859 |
| lap2d_60 | ldlt | 0.9598 | 0.5673 | 1.638 |
| lap2d_120 | ldlt | 4.953 | 2.815 | 6.385 |
| lap3d_12 | ldlt | 1.155 | 0.6543 | 1.927 |
| lap3d_16 | ldlt | 5.273 | 2.799 | 5.773 |
| lap3d_20 | ldlt | 19.94 | 10.17 | 16.38 |
| elastic_8 | ldlt | 0.0479 | 0.0325 | 0.0696 |
| elastic_16 | ldlt | 0.2291 | 0.1430 | 0.4384 |
| elastic_20 | ldlt | 0.3966 | 0.2200 | 0.8644 |
| kkt_10 | ldlt | 0.0169 | 0.0126 | 0.0684 |
| kkt_20 | ldlt | 0.0936 | 0.0610 | 0.3066 |
| denseindef_120 | ldlt | 0.1510 | 0.0800 | 0.1348 |
| dense_180 | ldlt | 0.3298 | 0.1729 | 0.2854 |
| dense_200 | ldlt | 0.4010 | 0.2178 | 0.3745 |

## Residual audit

Validated residuals (square and wide solves: ||A x - b|| / ||b||; tall QR: least-squares residual).

| engine | ok rows | max residual (non-conv2d symmetric factor) |
|---|---:|---:|
| julia | 41 | 7.084e-01 |
| zig | 41 | 7.084e-01 |
| suitesparse | 39 | 7.084e-01 |
| mumps | 30 | 3.641e-13 |
| eigen | 37 | 7.084e-01 |
| faer | 40 | 7.084e-01 |
| smf | 19 | 2.594e-13 |
