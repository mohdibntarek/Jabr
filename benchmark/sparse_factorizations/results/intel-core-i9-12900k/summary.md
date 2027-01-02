# Sparse factorization benchmark summary

Median factorization time in milliseconds (lower is better) by thread count. All solve residuals were checked; unsupported/error entries are shown as —. Engines with only a single-threaded path are recorded at 1 thread and shown as — elsewhere. SuiteSparse = CHOLMOD/UMFPACK/SPQR; MUMPS = sequential MUMPS 5.9.2; Eigen = Eigen 3.4 sparse module; faer = faer 0.24.4; SMF = smf 0.3.4. For `conv2d` Cholesky/LDLT, the matrix is non-symmetric and symmetric-only factorizations use one triangle (the residual is not small); those rows are excluded from the ratio statistics.

## 1 thread

| case | factor | Jabr Julia | Jabr Zig | SuiteSparse | MUMPS | Eigen | faer | SMF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lap2d_60 | chol | 0.7977 | 0.5261 | 1.985 | 1.962 | 1.789 | 1.981 | 1.570 |
| lap2d_60 | ldlt | 0.7232 | 0.5581 | 2.565 | 2.458 | 1.701 | 1.906 | 1.626 |
| lap2d_60 | lu | 2.712 | 2.230 | 3.457 | 2.869 | 4.827 | 9.283 | — |
| lap2d_60 | qr | 3.019 | 3.745 | 7.138 | — | — | 6.036 | — |
| lap2d_120 | chol | 3.631 | 2.612 | 7.096 | 46.54 | 8.677 | 11.32 | 6.076 |
| lap2d_120 | ldlt | 4.080 | 2.794 | 19.64 | 42.46 | 7.801 | 11.77 | 6.417 |
| lap2d_120 | lu | 14.46 | 13.05 | 17.16 | 44.33 | 24.98 | 19.07 | — |
| lap2d_120 | qr | 21.58 | 23.46 | 49.04 | — | — | 43.78 | — |
| lap2d_100 | qr | 11.95 | 15.04 | 23.11 | — | — | 21.08 | — |
| lap3d_16 | chol | 3.525 | 2.666 | 5.419 | 7.231 | 16.48 | 5.508 | 5.311 |
| lap3d_16 | ldlt | 3.950 | 2.819 | 23.99 | 7.989 | 16.70 | 5.698 | 5.759 |
| lap3d_16 | lu | 8.880 | 15.27 | 12.19 | 9.260 | 48.16 | 25.04 | — |
| lap3d_20 | chol | 13.43 | 9.614 | 14.81 | 19.18 | 68.98 | 15.12 | 14.95 |
| lap3d_20 | ldlt | 16.47 | 9.798 | 121.2 | 20.10 | 74.14 | 15.19 | 16.65 |
| lap3d_20 | lu | 36.71 | 46.75 | 46.56 | 62.75 | 174.9 | 84.01 | — |
| conv2d_60 | chol | — | 0.5445 | — | 1.883 | 1.729 | 1.917 | 1.560 |
| conv2d_60 | ldlt | — | 0.5789 | — | 2.191 | 1.565 | 1.904 | 1.621 |
| conv2d_60 | lu | 6.276 | 2.325 | 3.701 | 2.736 | 4.892 | 9.054 | — |
| conv2d_60 | qr | 3.285 | 3.614 | 7.079 | — | — | 6.028 | — |
| elastic_16 | chol | 0.2342 | 0.1370 | 0.6308 | 0.8437 | 0.3921 | 0.4680 | 0.2997 |
| elastic_16 | ldlt | 0.1965 | 0.1304 | 0.8406 | 0.8961 | 0.3946 | 0.4900 | 0.4226 |
| elastic_20 | chol | 0.3706 | 0.2124 | 1.001 | 1.373 | 0.7508 | 0.8270 | 0.5757 |
| elastic_20 | ldlt | 0.3799 | 0.2227 | 1.295 | 1.608 | 0.7296 | 0.8270 | 0.8375 |
| kkt_10 | ldlt | 0.0138 | 0.0114 | 0.1318 | 0.1751 | 0.0300 | 0.0410 | 0.0639 |
| kkt_10 | lu | 0.0748 | 0.0374 | 0.1844 | 0.2078 | 0.0979 | 0.1140 | — |
| kkt_10 | qr | 0.0793 | 0.0498 | 0.2104 | — | 0.1937 | 0.1280 | — |
| kkt_20 | ldlt | 0.0927 | 0.0488 | 0.4294 | 0.7334 | 0.1707 | 0.2220 | 0.3085 |
| kkt_20 | lu | 0.5673 | 0.2894 | 0.6528 | 0.8094 | 0.7135 | 0.8400 | — |
| kkt_20 | qr | 0.2508 | 0.3181 | 0.9962 | — | 6.657 | 1.507 | — |
| random_200 | lu | 0.2266 | 0.2566 | 0.5974 | 0.5842 | 0.4384 | 0.6330 | — |
| random_200 | qr | 0.2159 | 0.2626 | 0.6608 | — | 1.058 | 0.4990 | — |
| random_500 | lu | 0.9449 | 0.9766 | 1.874 | 1.976 | 2.588 | 1.409 | — |
| random_500 | qr | 1.448 | 2.032 | 2.724 | — | 13.03 | 2.782 | — |
| block_256 | lu | 0.0513 | 0.0204 | 0.1549 | 0.1907 | 0.0590 | 0.0490 | — |
| dense_180 | chol | 0.1541 | 0.1678 | 0.5473 | 0.5119 | — | 0.2730 | 0.2766 |
| dense_200 | chol | 0.1556 | 0.2072 | 0.6288 | 0.6251 | — | 0.3400 | 0.3534 |
| dense_200 | ldlt | 0.1706 | 0.2184 | 1.538 | 0.7672 | — | 0.3470 | 0.4073 |
| dense_200 | lu | 0.2370 | 0.2079 | 0.9962 | 0.8953 | — | 0.5630 | — |
| dense_200 | qr | 0.3994 | 0.6802 | 1.277 | — | — | 1.114 | — |
| tall_200 | qr | 0.0207 | 0.0131 | 0.1039 | — | 0.0167 | 0.0500 | — |
| wide_200 | qr | 0.0222 | 0.0180 | 0.1001 | — | 0.2873 | — | — |

### Head-to-head ratios and wins (1 thread)

| engine | valid cases | faster than best external | median time / best external | geomean time / best external |
|---|---:|---:|---:|---:|
| Jabr Julia | 39 | 35/39 | 0.567x | 0.616x |
| Jabr Zig | 39 | 37/39 | 0.526x | 0.513x |

Per-engine wins (Jabr Zig faster than that engine on valid cases, 1 thread):

| external engine | Zig faster | median Zig / engine |
|---|---:|---:|
| suitesparse | 37/39 | 0.319x |
| mumps | 27/28 | 0.290x |
| eigen | 30/30 | 0.311x |
| faer | 38/38 | 0.411x |
| smf | 17/17 | 0.435x |

## 4 threads

| case | factor | Jabr Julia | Jabr Zig | SuiteSparse | MUMPS | Eigen | faer | SMF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lap2d_60 | chol | 2.184 | — | 1.971 | — | — | 1.943 | 1.829 |
| lap2d_60 | ldlt | 0.8079 | — | 2.601 | — | — | 1.959 | 1.722 |
| lap2d_60 | lu | 24.74 | — | 4.842 | — | — | 8.890 | — |
| lap2d_60 | qr | 3.091 | — | 9.451 | — | — | 37.65 | — |
| lap2d_120 | chol | 59.22 | — | 7.503 | — | — | 11.24 | 4.877 |
| lap2d_120 | ldlt | 4.273 | — | 21.07 | — | — | 10.89 | 5.193 |
| lap2d_120 | lu | 12.71 | — | 24.88 | — | — | 38.03 | — |
| lap2d_120 | qr | 24.07 | — | 66.32 | — | — | 269.6 | — |
| lap2d_100 | qr | 11.65 | — | 23.82 | — | — | 157.9 | — |
| lap3d_16 | chol | 27.94 | — | 6.511 | — | — | 14.20 | 4.591 |
| lap3d_16 | ldlt | 3.927 | — | 23.96 | — | — | 14.23 | 4.726 |
| lap3d_16 | lu | 7.861 | — | 11.63 | — | — | 49.32 | — |
| lap3d_20 | chol | 43.71 | — | 17.00 | — | — | 32.91 | 11.03 |
| lap3d_20 | ldlt | 16.92 | — | 134.9 | — | — | 33.17 | 12.43 |
| lap3d_20 | lu | 27.85 | — | 40.95 | — | — | 122.0 | — |
| conv2d_60 | chol | — | — | — | — | — | 1.936 | 1.531 |
| conv2d_60 | ldlt | — | — | — | — | — | 2.021 | 1.594 |
| conv2d_60 | lu | 6.569 | — | 3.587 | — | — | 8.546 | — |
| conv2d_60 | qr | 2.816 | — | 9.654 | — | — | 36.47 | — |
| elastic_16 | chol | 0.3221 | — | 0.6743 | — | — | 0.4910 | 0.3097 |
| elastic_16 | ldlt | 0.2199 | — | 1.024 | — | — | 0.4880 | 0.4397 |
| elastic_20 | chol | 0.3506 | — | 1.384 | — | — | 0.8660 | 0.6060 |
| elastic_20 | ldlt | 0.3632 | — | 1.387 | — | — | 0.8590 | 0.9051 |
| kkt_10 | ldlt | 0.0182 | — | 0.0972 | — | — | 0.0320 | 0.0692 |
| kkt_10 | lu | 0.0735 | — | 0.1955 | — | — | 0.1160 | — |
| kkt_10 | qr | 0.0710 | — | 0.2224 | — | — | 0.1270 | — |
| kkt_20 | ldlt | 0.0748 | — | 0.4237 | — | — | 0.2210 | 0.3163 |
| kkt_20 | lu | 0.5412 | — | 0.6999 | — | — | 0.8760 | — |
| kkt_20 | qr | 0.2522 | — | 1.002 | — | — | 1.530 | — |
| random_200 | lu | 0.2299 | — | 0.6418 | — | — | 0.6460 | — |
| random_200 | qr | 0.2080 | — | 0.7056 | — | — | 4.357 | — |
| random_500 | lu | 0.9277 | — | 1.962 | — | — | 4.810 | — |
| random_500 | qr | 1.325 | — | 3.365 | — | — | 28.26 | — |
| block_256 | lu | 0.0407 | — | 0.1978 | — | — | 0.0510 | — |
| dense_180 | chol | 0.1507 | — | 0.6140 | — | — | 0.8360 | 0.2916 |
| dense_200 | chol | 0.1602 | — | 0.7321 | — | — | 0.6440 | 0.3495 |
| dense_200 | ldlt | 0.4213 | — | 1.626 | — | — | 0.6290 | 0.3854 |
| dense_200 | lu | 0.2309 | — | 1.067 | — | — | 1.421 | — |
| dense_200 | qr | 0.3818 | — | 1.409 | — | — | 19.48 | — |
| tall_200 | qr | 0.0206 | — | 0.1076 | — | — | 0.0510 | — |
| wide_200 | qr | 0.0299 | — | 0.1088 | — | — | — | — |

### Head-to-head ratios and wins (4 threads)

| engine | valid cases | faster than best external | median time / best external | geomean time / best external |
|---|---:|---:|---:|---:|
| Jabr Julia | 39 | 30/39 | 0.517x | 0.678x |

## Symmetric Cholesky/LDLT suite (SMF comparison)

### 1 thread

| case | factor | Jabr Julia | Jabr Zig | SMF |
|---|---|---:|---:|---:|
| lap2d_20 | chol | 0.0621 | 0.0391 | 0.0645 |
| lap2d_60 | chol | 0.7991 | 0.5178 | 1.552 |
| lap2d_120 | chol | 3.831 | 2.617 | 7.051 |
| lap3d_12 | chol | 0.8989 | 0.5918 | 1.799 |
| lap3d_16 | chol | 3.703 | 2.749 | 5.428 |
| lap3d_20 | chol | 12.44 | 9.400 | 17.20 |
| elastic_8 | chol | 0.0386 | 0.0293 | 0.0444 |
| elastic_16 | chol | 0.2357 | 0.1325 | 0.2976 |
| elastic_20 | chol | 0.3484 | 0.2225 | 0.5791 |
| dense_180 | chol | 0.1544 | 0.1713 | 0.2776 |
| dense_200 | chol | 0.1559 | 0.2119 | 0.3430 |
| lap2d_20 | ldlt | 0.0516 | 0.0343 | 0.0879 |
| lap2d_60 | ldlt | 0.7288 | 0.5545 | 1.690 |
| lap2d_120 | ldlt | 4.745 | 2.795 | 6.395 |
| lap3d_12 | ldlt | 1.010 | 0.6334 | 2.024 |
| lap3d_16 | ldlt | 3.853 | 2.789 | 5.774 |
| lap3d_20 | ldlt | 15.87 | 10.07 | 19.78 |
| elastic_8 | ldlt | 0.0372 | 0.0291 | 0.0697 |
| elastic_16 | ldlt | 0.1957 | 0.1320 | 0.4353 |
| elastic_20 | ldlt | 0.3593 | 0.2199 | 0.8685 |
| kkt_10 | ldlt | 0.0138 | 0.0107 | 0.0757 |
| kkt_20 | ldlt | 0.0916 | 0.0527 | 0.3162 |
| denseindef_120 | ldlt | 0.1442 | 0.0821 | 0.1328 |
| dense_180 | ldlt | 0.1447 | 0.1705 | 0.3386 |
| dense_200 | ldlt | 0.1560 | 0.2082 | 0.3979 |

### 4 threads

| case | factor | Jabr Julia | Jabr Zig | SMF |
|---|---|---:|---:|---:|
| lap2d_20 | chol | 0.0581 | — | 0.0663 |
| lap2d_60 | chol | 1.986 | — | 1.595 |
| lap2d_120 | chol | 57.28 | — | 4.861 |
| lap3d_12 | chol | 3.135 | — | 1.855 |
| lap3d_16 | chol | 27.63 | — | 4.397 |
| lap3d_20 | chol | 42.59 | — | 11.19 |
| elastic_8 | chol | 0.0596 | — | 0.0457 |
| elastic_16 | chol | 0.2463 | — | 0.3017 |
| elastic_20 | chol | 0.3622 | — | 0.5870 |
| dense_180 | chol | 0.1996 | — | 0.2904 |
| dense_200 | chol | 0.1549 | — | 0.3554 |
| lap2d_20 | ldlt | 0.0616 | — | 0.0852 |
| lap2d_60 | ldlt | 0.6988 | — | 1.753 |
| lap2d_120 | ldlt | 4.166 | — | 5.134 |
| lap3d_12 | ldlt | 0.9511 | — | 2.065 |
| lap3d_16 | ldlt | 3.775 | — | 4.833 |
| lap3d_20 | ldlt | 16.85 | — | 12.58 |
| elastic_8 | ldlt | 0.0391 | — | 0.0696 |
| elastic_16 | ldlt | 0.2155 | — | 0.4449 |
| elastic_20 | ldlt | 0.3714 | — | 0.9120 |
| kkt_10 | ldlt | 0.0190 | — | 0.0742 |
| kkt_20 | ldlt | 0.0688 | — | 0.3267 |
| denseindef_120 | ldlt | 0.1408 | — | 0.1570 |
| dense_180 | ldlt | 0.2852 | — | 0.3393 |
| dense_200 | ldlt | 0.3564 | — | 0.4265 |

## Residual audit

Validated residuals (square and wide solves: ||A x - b|| / ||b||; tall QR: least-squares residual).

| engine | threads | ok rows | max residual (non-conv2d symmetric factor) |
|---|---:|---:|---:|
| julia | 1 | 39 | 7.084e-01 |
| julia | 4 | 39 | 7.084e-01 |
| zig | 1 | 41 | 7.084e-01 |
| suitesparse | 1 | 39 | 7.084e-01 |
| suitesparse | 4 | 39 | 7.084e-01 |
| mumps | 1 | 30 | 3.641e-13 |
| eigen | 1 | 32 | 7.084e-01 |
| faer | 1 | 40 | 7.084e-01 |
| faer | 4 | 40 | 7.084e-01 |
| smf | 1 | 19 | 2.594e-13 |
| smf | 4 | 19 | 2.569e-13 |
