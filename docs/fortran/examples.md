# Full Fortran example

Build and run the complete example from the repository root:

```sh
cmake -S fortran -B fortran-build
cmake --build fortran-build -j2
./fortran-build/jabr_fortran_example
```

It runs `fortran/examples/usage.f90`:

```fortran
program jabr_usage
  use, intrinsic :: iso_c_binding, only: c_double
  use jabr
  implicit none

  type(workspace) :: ws
  real(c_double), allocatable :: a(:,:), b(:,:), spd(:,:), solution(:)
  type(cholesky_factor) :: chol
  type(sym_eigen_factor) :: eig
  type(svd_factor) :: svd

  call ws%init(2)

  a = reshape([1.0_c_double, 4.0_c_double, 2.0_c_double, &
               5.0_c_double, 3.0_c_double, 6.0_c_double], [2, 3])
  b = reshape([1.0_c_double, 0.0_c_double, 1.0_c_double, &
               0.0_c_double, 1.0_c_double, 1.0_c_double], [3, 2])
  print *, "A * B =", ws%mul(a, b)

  spd = reshape([4.0_c_double, 1.0_c_double, 0.0_c_double, &
                 1.0_c_double, 4.0_c_double, 1.0_c_double, &
                 0.0_c_double, 1.0_c_double, 4.0_c_double], [3, 3])
  chol = ws%cholesky(spd)
  solution = chol%solve([1.0_c_double, 2.0_c_double, 3.0_c_double])
  print *, "Cholesky solve =", solution
  print *, "det =", chol%det()

  eig = ws%eigen_sym(spd)
  print *, "eigenvalues =", eig%values()
  svd = ws%svd(a)
  print *, "singular values =", svd%s(), "U shape =", shape(svd%u())
  print *, "f64 available:", jabr_has_type("f64")

  call ws%destroy()
end program jabr_usage
```
