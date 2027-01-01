# Sparse factorization benchmark summary

Single-thread median factorization time in milliseconds (lower is better). All solve residuals were checked; unsupported/error entries are shown as —. SuiteSparse = CHOLMOD/UMFPACK/SPQR; MUMPS = sequential MUMPS 5.9.2; Eigen = Eigen 3.4 sparse module; faer = faer 0.24.4; SMF = smf 0.3.4. For `conv2d` Cholesky/LDLT, the matrix is non-symmetric and symmetric-only factorizations use one triangle (the residual is not small); those rows are excluded from the ratio statistics.

| case | factor | Jabr Julia | Jabr Zig | SuiteSparse | MUMPS | Eigen | faer | SMF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lap2d_60 | chol | 0.8548 | 0.5225 | 1.920 | 1.962 | 1.727 | 2.008 | 1.621 |
| lap2d_60 | ldlt | 0.8899 | 0.5647 | 2.610 | 2.458 | 1.739 | 1.974 | 1.657 |
| lap2d_60 | lu | 2.856 | 2.307 | 3.600 | 2.869 | 5.041 | 8.938 | — |
| lap2d_60 | qr | 3.507 | 3.846 | 7.419 | — | — | 5.985 | — |
| lap2d_120 | chol | 4.016 | 2.609 | 7.045 | 46.54 | 7.942 | 11.24 | 6.019 |
| lap2d_120 | ldlt | 4.765 | 2.840 | 17.76 | 42.46 | 8.040 | 11.41 | 6.732 |
| lap2d_120 | lu | 16.07 | 13.17 | 17.70 | 44.33 | 25.17 | 19.79 | — |
| lap2d_120 | qr | 27.78 | 25.26 | 49.29 | — | — | 44.26 | — |
| lap2d_100 | qr | 13.02 | 15.11 | 24.14 | — | — | 21.88 | — |
| lap3d_16 | chol | 3.528 | 2.618 | 5.545 | 7.231 | 16.56 | 5.612 | 5.351 |
| lap3d_16 | ldlt | 3.945 | 2.789 | 24.94 | 7.989 | 17.19 | 5.710 | 5.735 |
| lap3d_16 | lu | 9.501 | 16.12 | 11.75 | 9.260 | 46.22 | 24.43 | — |
| lap3d_20 | chol | 12.75 | 9.777 | 15.01 | 19.18 | 71.73 | 15.01 | 15.19 |
| lap3d_20 | ldlt | 16.15 | 9.874 | 123.7 | 20.10 | 79.13 | 15.29 | 18.44 |
| lap3d_20 | lu | 39.56 | 48.14 | 46.79 | 62.75 | 179.9 | 80.48 | — |
| conv2d_60 | chol | — | 0.5565 | — | 1.883 | 1.819 | 2.098 | 1.586 |
| conv2d_60 | ldlt | — | 0.5815 | — | 2.191 | 1.813 | 1.934 | 1.632 |
| conv2d_60 | lu | 6.501 | 2.299 | 3.552 | 2.736 | 5.236 | 9.055 | — |
| conv2d_60 | qr | 2.929 | 3.675 | 7.131 | — | — | 6.089 | — |
| elastic_16 | chol | 0.2870 | 0.1270 | 0.7337 | 0.8437 | 0.5268 | 0.4790 | 0.3273 |
| elastic_16 | ldlt | 0.2348 | 0.1336 | 0.8966 | 0.8961 | 0.4366 | 0.5010 | 0.4411 |
| elastic_20 | chol | 0.3736 | 0.2095 | 1.014 | 1.373 | 0.7429 | 0.8750 | 0.5891 |
| elastic_20 | ldlt | 0.4032 | 0.2275 | 1.370 | 1.608 | 0.7306 | 0.8290 | 0.8587 |
| kkt_10 | ldlt | 0.0163 | 0.0138 | 0.0984 | 0.1751 | 0.0327 | 0.0360 | 0.0728 |
| kkt_10 | lu | 0.0872 | 0.0500 | 0.2029 | 0.2078 | 0.1048 | 0.1080 | — |
| kkt_10 | qr | 0.0840 | 0.0516 | 0.2198 | — | 0.2042 | 0.1270 | — |
| kkt_20 | ldlt | 0.1111 | 0.0489 | 0.4349 | 0.7334 | 0.1852 | 0.2270 | 0.3117 |
| kkt_20 | lu | 0.5688 | 0.2970 | 0.6880 | 0.8094 | 0.7906 | 0.8470 | — |
| kkt_20 | qr | 0.3022 | 0.3406 | 0.9970 | — | 6.806 | 1.488 | — |
| random_200 | lu | 0.2457 | 0.2595 | 0.6050 | 0.5842 | 0.4636 | 0.6470 | — |
| random_200 | qr | 0.2573 | 0.2763 | 0.6848 | — | 1.142 | 0.5140 | — |
| random_500 | lu | 1.032 | 1.037 | 1.921 | 1.976 | 2.644 | 1.396 | — |
| random_500 | qr | 1.519 | 2.198 | 2.813 | — | 13.36 | 2.994 | — |
| block_256 | lu | 0.0435 | 0.0200 | 0.1595 | 0.1907 | 0.0540 | 0.0500 | — |
| dense_180 | chol | 0.1453 | 0.1703 | 0.5972 | 0.5119 | 0.8855 | 0.2760 | 0.2876 |
| dense_200 | chol | 0.1568 | 0.2149 | 0.6955 | 0.6251 | 1.089 | 0.3630 | 0.3704 |
| dense_200 | ldlt | 0.1633 | 0.2333 | 1.625 | 0.7672 | 1.095 | 0.3540 | 0.3831 |
| dense_200 | lu | 0.2533 | 0.2045 | 1.058 | 0.8953 | 0.6099 | 0.5920 | — |
| dense_200 | qr | 0.4649 | 0.7648 | 1.488 | — | 2.266 | 1.223 | — |
| tall_200 | qr | 0.0206 | 0.0203 | 0.1053 | — | 0.0196 | 0.0510 | — |
| wide_200 | qr | 0.0248 | 0.0209 | 0.1062 | — | 0.2936 | — | — |

## Head-to-head ratios and wins

| engine | valid cases | faster than best external | median time / best external | geomean time / best external |
|---|---:|---:|---:|---:|
| Jabr Julia | 39 | 35/39 | 0.628x | 0.640x |
| Jabr Zig | 39 | 36/39 | 0.537x | 0.520x |

Per-engine wins (Jabr Zig faster than that engine on valid cases):

| external engine | Zig faster | median Zig / engine |
|---|---:|---:|
| suitesparse | 37/39 | 0.309x |
| mumps | 27/28 | 0.301x |
| eigen | 34/35 | 0.306x |
| faer | 38/38 | 0.435x |
| smf | 17/17 | 0.422x |

## Symmetric Cholesky/LDLT suite (SMF comparison)

| case | factor | Jabr Julia | Jabr Zig | SMF |
|---|---|---:|---:|---:|
| lap2d_20 | chol | 0.0643 | 0.0449 | 0.0654 |
| lap2d_60 | chol | 0.7738 | 0.6416 | 1.567 |
| lap2d_120 | chol | 4.187 | 2.688 | 6.660 |
| lap3d_12 | chol | 0.9560 | 0.6028 | 1.813 |
| lap3d_16 | chol | 3.535 | 2.684 | 5.530 |
| lap3d_20 | chol | 12.61 | 9.785 | 17.02 |
| elastic_8 | chol | 0.0421 | 0.0324 | 0.0450 |
| elastic_16 | chol | 0.2672 | 0.1317 | 0.3087 |
| elastic_20 | chol | 0.5967 | 0.2097 | 0.5913 |
| dense_180 | chol | 0.1534 | 0.1811 | 0.3170 |
| dense_200 | chol | 0.1652 | 0.2162 | 0.3987 |
| lap2d_20 | ldlt | 0.0552 | 0.0398 | 0.0859 |
| lap2d_60 | ldlt | 0.8712 | 0.5817 | 1.638 |
| lap2d_120 | ldlt | 5.148 | 2.774 | 6.385 |
| lap3d_12 | ldlt | 1.095 | 0.6414 | 1.927 |
| lap3d_16 | ldlt | 4.072 | 2.839 | 5.773 |
| lap3d_20 | ldlt | 15.90 | 10.21 | 16.38 |
| elastic_8 | ldlt | 0.0406 | 0.0344 | 0.0696 |
| elastic_16 | ldlt | 0.2293 | 0.1402 | 0.4384 |
| elastic_20 | ldlt | 0.3948 | 0.2339 | 0.8644 |
| kkt_10 | ldlt | 0.0156 | 0.0116 | 0.0684 |
| kkt_20 | ldlt | 0.0999 | 0.0506 | 0.3066 |
| denseindef_120 | ldlt | 0.1451 | 0.0863 | 0.1348 |
| dense_180 | ldlt | 0.1856 | 0.1815 | 0.2854 |
| dense_200 | ldlt | 0.1882 | 0.2113 | 0.3745 |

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
