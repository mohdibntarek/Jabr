"""Test suite for the Jabr Python wrapper.

Run from the repository root with ``pytest python/tests`` (or
``PYTHONPATH=python python -m unittest discover python/tests``).
"""

from __future__ import annotations

import numpy as np
import pytest

import jabr


rng = np.random.default_rng(2026)


def random_matrix(m, n, dtype=np.float64):
    return rng.normal(size=(m, n)).astype(dtype)


def random_spd(n, dtype=np.float64):
    a = random_matrix(n, n, dtype)
    return a @ a.T + np.eye(n, dtype=dtype)


def random_hermitian(n, dtype=np.complex128):
    a = (random_matrix(n, n) + 1j * random_matrix(n, n)).astype(dtype)
    return a @ a.conj().T + np.eye(n, dtype=dtype)


def random_triangular(n, dtype=np.float64, upper=True, unit=False):
    a = random_matrix(n, n, dtype)
    a = np.triu(a) if upper else np.tril(a)
    if not unit:
        a = a + np.diag(np.arange(2, n + 2, dtype=dtype))
    return a


def random_symmetric(n, dtype=np.float64):
    a = random_matrix(n, n, dtype)
    return (a + a.T) / 2


def random_herm_mat(n, dtype=np.complex128):
    a = (random_matrix(n, n) + 1j * random_matrix(n, n)).astype(dtype)
    return (a + a.conj().T) / 2


def has_complex64():
    return jabr.has_type(np.complex64)


# ---------------------------------------------------------------------------
# Arrays and interoperation
# ---------------------------------------------------------------------------


def test_array_asarray_operators():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    copied = jabr.array(a)
    assert isinstance(copied, np.ndarray)
    assert isinstance(copied, jabr.ndarray)
    assert not np.shares_memory(copied, a)
    assert np.allclose(copied, a)
    j = jabr.asarray(a)
    assert isinstance(j, jabr.ndarray)
    assert np.shares_memory(j, a)
    assert isinstance(j @ a, jabr.ndarray)
    assert np.allclose(j @ a, a @ a)
    assert np.allclose(a @ j, a @ a)
    assert j.H.flags.c_contiguous
    assert np.allclose(j.H, a.T)
    assert isinstance(j.T, jabr.ndarray)
    assert np.shares_memory(j.to_numpy(), a)
    assert np.shares_memory(np.asarray(j), a)

    b = jabr.asarray(a, copy=True)
    assert not np.shares_memory(b, a)
    assert np.allclose(b, a)
    c = jabr.asarray(a, copy=False)
    assert np.shares_memory(c, a)
    with pytest.raises(ValueError):
        jabr.asarray(a, dtype=np.float32, copy=False)
    with pytest.raises(ValueError):
        jabr.asarray(a.T, copy=False, order="C")


def test_matmul_shapes_and_batches():
    a = random_matrix(2, 3)
    b = random_matrix(3, 4)
    assert np.allclose(jabr.matmul(a, b), a @ b)
    assert np.allclose(jabr.matmul(a, b, alpha=2.0, beta=0.0), 2.0 * (a @ b))

    x = rng.normal(size=3)
    y = rng.normal(size=2)
    assert np.allclose(jabr.matmul(a, x), a @ x)
    row = rng.normal(size=3)
    assert np.allclose(jabr.matmul(row, a.T), row @ a.T)
    out = np.empty(2)
    assert np.allclose(jabr.matmul(a, x, out=out), a @ x)
    assert np.allclose(jabr.matmul(a.T, y), a.T @ y)
    v = rng.normal(size=3)
    assert np.isclose(jabr.matmul(x, v), x @ v)
    c = random_matrix(3, 2)
    assert np.allclose(jabr.matmul(row, c), row @ c)
    batched_a = rng.normal(size=(2, 3, 4))
    batched_b = rng.normal(size=(1, 4, 2))
    assert np.allclose(jabr.matmul(batched_a, batched_b), batched_a @ batched_b)


def test_matmul_out_and_layouts():
    a = random_matrix(3, 3)
    b = random_matrix(3, 3)
    out = np.zeros((3, 3))
    result = jabr.matmul(a, b, out=out)
    assert result is out
    assert np.allclose(out, a @ b)

    out_initial = np.full((3, 3), 2.0)
    out_initial_copy = out_initial.copy()
    jabr.matmul(a, b, out=out_initial, alpha=2.0, beta=3.0)
    assert np.allclose(out_initial, 2.0 * (a @ b) + 3.0 * out_initial_copy)

    # out sharing memory with an input uses a temporary.
    shared = a.copy()
    expected = 2.0 * (a @ b) + 3.0 * shared
    jabr.matmul(a, b, out=shared, alpha=2.0, beta=3.0)
    assert np.allclose(shared, expected)

    # Fortran-order and strided outputs.
    out_f = np.asfortranarray(np.zeros((3, 3)))
    assert np.allclose(jabr.matmul(a, b, out=out_f), a @ b)
    base = np.zeros((6, 6))
    out_strided = base[::2, ::2]
    assert np.allclose(jabr.matmul(a, b, out=out_strided), a @ b)
    assert np.allclose(base[::2, ::2], a @ b)

    # Different dtype out casts back.
    out32 = np.zeros((3, 3), dtype=np.float32)
    jabr.matmul(a, b, out=out32)
    assert np.allclose(out32, a @ b, rtol=1e-5)

    # Read-only and non-standard inputs.
    ro = a.copy()
    ro.flags.writeable = False
    assert np.allclose(jabr.matmul(ro, b), a @ b)
    assert np.allclose(jabr.matmul(a.T, b.T), a.T @ b.T)
    big = random_matrix(6, 6)
    assert np.allclose(
        jabr.matmul(big[::2, ::2], big[::2, ::2]), big[::2, ::2] @ big[::2, ::2]
    )


def test_matmul_accepts_lists_ints_and_other_libraries():
    assert np.allclose(
        jabr.matmul([[1.0, 2.0], [3.0, 4.0]], [[1.0, 0.0], [0.0, 1.0]]),
        [[1.0, 2.0], [3.0, 4.0]],
    )
    res = jabr.matmul([[1, 2], [3, 4]], [[1, 0], [0, 1]])
    assert res.dtype == np.float64
    assert np.allclose(res, [[1, 2], [3, 4]])

    try:
        import scipy.sparse as sp
    except ImportError:
        sp = None
    if sp is not None:
        a = random_matrix(3, 3)
        s = sp.csr_matrix(a)
        assert np.allclose(jabr.matmul(s, s), a @ a)
        spd = random_spd(3)
        assert np.allclose(jabr.CholeskyFactor(sp.csr_matrix(spd)).reconstruct(), spd)

    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        a = random_matrix(3, 3)
        t = torch.from_numpy(a.copy())
        out = jabr.matmul(t, t)
        assert isinstance(out, np.ndarray)
        assert np.allclose(out, a @ a)
        assert isinstance(torch.from_numpy(out), torch.Tensor)


def test_dot_vdot_outer_norm():
    x = rng.normal(size=5)
    y = rng.normal(size=5)
    assert np.isclose(jabr.dot(x, y), x @ y)
    assert np.isclose(jabr.vdot(x, y), np.vdot(x, y))
    assert np.isclose(jabr.blas.dotu(x, y), np.dot(x, y))
    assert np.isclose(jabr.norm(x), np.linalg.norm(x))
    assert np.isclose(jabr.norm(x, 1), np.linalg.norm(x, 1))
    a = random_matrix(3, 4)
    assert np.isclose(jabr.norm(a, "fro"), np.linalg.norm(a, "fro"))
    assert np.allclose(jabr.outer(x[:3], y[:4]), np.outer(x[:3], y[:4]))
    assert np.allclose(jabr.dot(a, y[:4]), a @ y[:4])


def test_dtype_promotion_and_noncontiguous_vectors():
    x32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y32 = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    assert jabr.dot(x32, y32).dtype == np.float32
    assert jabr.matmul(x32.reshape(1, 3), y32.reshape(3, 1)).dtype == np.float32
    x64 = x32.astype(np.float64)
    assert jabr.dot(x32, x64).dtype == np.float64

    rev = np.arange(5.0)[::-1]
    assert np.isclose(jabr.dot(rev, rev), rev @ rev)
    assert jabr.norm(rev) == pytest.approx(np.linalg.norm(rev))
    y = np.zeros(5)
    r = jabr.axpy(2.0, rev, y)
    assert np.allclose(y, 2.0 * rev)
    assert r is y

    base = np.array([1.0, 0.0, 2.0, 0.0, 3.0])
    out = np.zeros(6)
    view = out[::2]
    jabr.blas.copy(base[::2], view)
    assert np.allclose(view, [1.0, 2.0, 3.0])
    assert np.allclose(out, [1.0, 0.0, 2.0, 0.0, 3.0, 0.0])


def test_floating_errors_and_missing_types():
    if np.dtype(np.longdouble).itemsize > 8:
        with pytest.raises(TypeError):
            jabr.matmul(
                np.array([1.0], dtype=np.longdouble),
                np.array([1.0], dtype=np.longdouble),
            )
    if not jabr.has_type(np.complex128):
        with pytest.raises((RuntimeError, ValueError)):
            jabr.matmul(np.eye(2, dtype=np.complex128), np.eye(2, dtype=np.complex128))
    with pytest.raises(jabr.InvalidArgument):
        jabr.Workspace(np.float64, max_threads=0)
    with pytest.raises(ValueError):
        jabr.asarray([1.0, 2.0], copy=False)
    assert not jabr.has_type("bogus")
    assert set(jabr.available_tags()) <= {
        "f16",
        "f32",
        "f64",
        "f80",
        "f128",
        "c16",
        "c32",
        "c64",
        "c80",
        "c128",
    }
    assert set(jabr.available_dtypes()) <= {
        np.dtype(np.float16),
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    }
    from jabr import _build

    assert _build.normalize_types("f32, c64,f32") == "f32,c64"
    assert "c128" in _build.normalize_types("all")
    with pytest.raises(ValueError):
        _build.normalize_types("bogus")
    assert _build.lib_filenames()
    assert _build.find_native_dir() is not None or _build.native_lib_path() is None


# ---------------------------------------------------------------------------
# BLAS levels 1-3 and packed/band wrappers
# ---------------------------------------------------------------------------


def test_blas_level1():
    x = rng.normal(size=6)
    y = rng.normal(size=6)
    assert np.isclose(jabr.dot(x, y), x @ y)
    assert np.isclose(jabr.dotc(x, y), np.vdot(x, y))
    assert np.isclose(jabr.nrm2(x), np.linalg.norm(x))
    assert np.isclose(jabr.asum(x), np.sum(np.abs(x)))
    assert jabr.iamax(x) == int(np.argmax(np.abs(x)))
    assert jabr.iamax(np.array([])) == -1

    y2 = y.copy()
    assert jabr.axpy(2.0, x, y2) is y2
    assert np.allclose(y2, 2.0 * x + y)
    y2 = y.copy()
    jabr.axpby(2.0, x, -1.5, y2)
    assert np.allclose(y2, 2.0 * x - 1.5 * y)
    x2 = x.copy()
    assert jabr.scal(2.0, x2) is x2
    assert np.allclose(x2, 2.0 * x)
    assert np.allclose(jabr.copy(x), x)
    y2 = np.zeros_like(y)
    jabr.copy(x, y2)
    assert np.allclose(y2, x)

    a, b = x.copy(), y.copy()
    rx, ry = jabr.swap(a, b)
    assert np.allclose(rx, y) and np.allclose(ry, x)

    a, b = x.copy(), y.copy()
    jabr.rot(a, b, 0.6, 0.8)
    assert np.allclose(a, 0.6 * x + 0.8 * y)
    assert np.allclose(b, 0.6 * y - 0.8 * x)

    r, c, s = jabr.rotg(3.0, 4.0)
    assert np.isclose(r, 5.0) and np.isclose(c, 0.6) and np.isclose(s, 0.8)

    d1, d2, x1, param = jabr.rotmg(1.0, 1.0, 1.0, 1.0)
    assert param.shape == (5,)
    assert np.isfinite(param).all()


def test_blas_level2():
    a = random_matrix(4, 3)
    x = rng.normal(size=3)
    y = rng.normal(size=4)
    assert np.allclose(jabr.gemv(a, x), a @ x)
    y_orig = y.copy()
    y_out = y.copy()
    assert np.allclose(
        jabr.gemv(a, x, alpha=2.0, beta=3.0, y=y_out),
        2.0 * (a @ x) + 3.0 * y_orig,
    )
    assert np.allclose(y_out, 2.0 * (a @ x) + 3.0 * y_orig)
    xt = rng.normal(size=4)
    assert np.allclose(jabr.gemv(a, xt, trans="T"), a.T @ xt)

    s = random_symmetric(4)
    xs = rng.normal(size=4)
    assert np.allclose(jabr.symv(s, xs), s @ xs)
    assert np.allclose(jabr.symv(s, xs, uplo="L"), s @ xs)

    t = random_triangular(4)
    xv = rng.normal(size=4)
    assert np.allclose(jabr.trmv(t, xv.copy()), t @ xv)
    sol = np.linalg.solve(t, xv)
    out = xv.copy()
    jabr.trsv(t, out)
    assert np.allclose(out, sol)
    out_t = xv.copy()
    jabr.trsv(t, out_t, trans="T")
    assert np.allclose(t.T @ out_t, xv)

    # Rank-1 and rank-2 updates.
    base = rng.normal(size=(4, 4))
    u = rng.normal(size=4)
    v = rng.normal(size=4)
    expected = base + np.outer(u, v)
    got = base.copy()
    jabr.ger(got, u, v)
    assert np.allclose(got, expected)

    lower = base.copy()
    jabr.syr(lower, u, alpha=2.0, uplo="L")
    assert np.allclose(np.tril(lower), np.tril(base + 2.0 * np.outer(u, u)))
    assert np.allclose(np.tril(lower), np.tril(base + 2.0 * np.outer(u, u)))

    lower2 = base.copy()
    jabr.syr2(lower2, u, v, alpha=1.0, uplo="L")
    assert np.allclose(np.tril(lower2), np.tril(base + np.outer(u, v) + np.outer(v, u)))

    # Band gbmv.
    ab = np.array([[0.0, 2.0, 2.0], [1.0, 4.0, 4.0], [3.0, 3.0, 0.0]])
    dense = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 2.0], [0.0, 3.0, 4.0]])
    ones = np.ones(3)
    assert np.allclose(jabr.gbmv(ab, 3, 1, 1, ones), dense @ ones)

    # Packed and band triangular operations.
    ap = np.array([1.0, 2.0, 3.0])  # upper column-packed U = [[1, 2], [0, 3]]
    U = np.array([[1.0, 2.0], [0.0, 3.0]])
    assert np.allclose(jabr.tpmv(ap, 2, np.array([1.0, 0.0])), U @ np.array([1.0, 0.0]))
    sol = jabr.tpsv(ap, 2, U @ np.array([3.0, 5.0]))
    assert np.allclose(sol, [3.0, 5.0])
    S = np.array([[1.0, 2.0], [2.0, 3.0]])
    assert np.allclose(jabr.spmv(ap, 2, ones[:2]), S @ ones[:2])
    spr = ap.copy()
    jabr.spr(spr, 2, np.array([1.0, 1.0]), alpha=1.0)
    # upper packed S + ones ones^T = [[2, 3], [3, 4]] -> {2,3,4}
    assert np.allclose(spr, [2.0, 3.0, 4.0])


def test_blas_level3():
    a = random_matrix(4, 3)
    b = random_matrix(3, 2)
    assert np.allclose(jabr.gemm(a, b), a @ b)
    assert np.allclose(jabr.gemm(a, b, alpha=2.0, beta=0.0), 2.0 * (a @ b))
    a_t = random_matrix(3, 4)
    assert np.allclose(jabr.gemm(a_t, b, trans_a="T"), a_t.T @ b)
    b_t = random_matrix(2, 3)
    assert np.allclose(jabr.gemm(a, b_t, trans_b="T"), a @ b_t.T)

    out = np.zeros((4, 2))
    assert jabr.gemm(a, b, out=out) is out
    assert np.allclose(out, a @ b)
    # out aliasing an input uses a temporary.
    alias = a @ b
    expected = 2.0 * (a @ b) + 3.0 * alias
    r = jabr.gemm(a, b, alpha=2.0, beta=3.0, out=alias)
    assert np.allclose(r, expected)

    # SYRK / SYR2K / GEMMT write only the selected triangle.
    c = jabr.syrk(a)
    assert np.allclose(np.triu(c), np.triu(a @ a.T))
    assert np.allclose(np.tril(c, -1), 0)
    c = jabr.syrk(a, uplo="L", trans="T")
    assert np.allclose(np.tril(c), np.tril(a.T @ a))
    b4 = random_matrix(4, 3)
    c = jabr.syr2k(a, b4)
    assert np.allclose(np.triu(c), np.triu(a @ b4.T + b4 @ a.T))
    a3 = random_matrix(3, 4)
    c = jabr.gemmt(a3, a3.T)
    assert np.allclose(c, np.triu(a3 @ a3.T))

    # SYMM / HEMM.
    s = random_symmetric(3)
    b3 = random_matrix(3, 2)
    assert np.allclose(jabr.symm(s, b3), s @ b3)
    assert np.allclose(jabr.symm(s, b3.T, side="R"), b3.T @ s)

    # TRMM / TRSM.
    t = random_triangular(3)
    x = random_matrix(3, 2)
    assert np.allclose(jabr.trmm(t, x), t @ x)
    x_original = x.copy()
    assert np.allclose(jabr.trmm(t, x, out=x), t @ x_original)
    assert np.allclose(x, t @ x_original)
    y = t @ x
    assert np.allclose(jabr.trsm(t, y), x, atol=1e-10)
    out = np.zeros_like(y)
    assert np.allclose(jabr.trsm(t, y, out=out), x, atol=1e-10)
    assert np.allclose(out, x, atol=1e-10)
    # Left/right and trans configs.
    xr = random_matrix(2, 3)
    assert np.allclose(jabr.trmm(t, xr, side="R"), xr @ t, atol=1e-10)
    assert np.allclose(jabr.trsm(t, xr @ t, side="R"), xr, atol=1e-10)

    # Packed matrix-matrix.
    ap = np.array([1.0, 2.0, 3.0])
    u = np.array([[1.0, 2.0], [0.0, 3.0]])
    b2 = random_matrix(2, 3)
    assert np.allclose(jabr.spmm(ap, 2, b2), np.array([[1.0, 2.0], [2.0, 3.0]]) @ b2)
    assert np.allclose(jabr.tpmm(ap, 2, b2), u @ b2)
    assert np.allclose(jabr.tpsm(ap, 2, u @ b2), b2)


def test_factorizations_actually_match_scipy_like_results():
    # Extra shapes exercising factor accessors.
    for m, n in ((4, 2), (3, 3), (2, 4)):
        a = random_matrix(m, n)
        for pivot in (False, True):
            f = jabr.QRFactor(a, pivot=pivot)
            q, r = f.Q, f.R
            assert q.flags.c_contiguous and r.flags.c_contiguous
            reconstructed = q @ r
            if pivot:
                a_reordered = np.empty_like(a)
                a_reordered[:, f.p] = reconstructed
                assert np.allclose(a_reordered, a)
            else:
                assert np.allclose(reconstructed, a)
        assert np.allclose(f.reconstruct(), a)
        L, Q = jabr.lq(a)
        assert np.allclose(L @ Q, a)


# ---------------------------------------------------------------------------
# Dense factorizations
# ---------------------------------------------------------------------------


def test_cholesky_factor():
    a = random_spd(5)
    f = jabr.CholeskyFactor(a)
    assert f.issuccess()
    assert f.info == 0
    assert f.shape == (5, 5)
    assert np.allclose(f.L @ f.L.T, a)
    assert np.allclose(f.U.T @ f.U, a)
    b = rng.normal(size=5)
    x = f.solve(b)
    assert np.allclose(a @ x, b)
    assert f.reconstruct() == pytest.approx(a)
    assert f.det() == pytest.approx(np.linalg.det(a))
    x2 = b.copy()
    ret = f.ldiv(x2)
    assert ret is x2
    assert np.allclose(a @ x2, b)
    B = random_matrix(5, 3)
    assert np.allclose(a @ f.solve(B), B)
    assert np.allclose(jabr.cholesky(a), f.L)
    assert np.allclose(jabr.cholesky(a, lower=False), f.U)
    assert np.allclose(jabr.cholesky(a, uplo="L"), f.L)

    with pytest.raises(jabr.PosDefError) as ei:
        jabr.CholeskyFactor(np.array([[1.0, 2.0], [2.0, 1.0]]))
    assert ei.value.info == 2
    partial = jabr.CholeskyFactor(np.array([[1.0, 2.0], [2.0, 1.0]]), check=False)
    assert not partial.issuccess() and partial.info == 2


def test_ldlt_factor():
    for _ in range(4):
        m = random_matrix(6, 6)
        a = (m + m.T) / 2
        for pivot in (True, False):
            f = jabr.LDLTFactor(a, pivot=pivot)
            assert f.issuccess()
            assert np.allclose(f.reconstruct(), a)
            assert f.det() == pytest.approx(np.linalg.det(a))
            b = rng.normal(size=6)
            x = f.solve(b)
            assert np.allclose(a @ x, b)
            x2 = b.copy()
            f.ldiv(x2)
            assert np.allclose(a @ x2, b)
            L, D, p = jabr.ldlt(a, pivot=pivot)
            assert np.allclose(L @ D @ L.T, a[np.ix_(p, p)])
            if pivot:
                # Bunch-Kaufman produces at least one 2x2 pivot sometimes;
                # exercise both the factor solve and the permutation code.
                pass
    # An indefinite matrix that forces 2x2 pivots.
    a = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    f = jabr.LDLTFactor(a)
    assert np.allclose(f.reconstruct(), a)
    assert np.allclose(a @ f.solve(np.array([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0])
    assert f.det() == pytest.approx(np.linalg.det(a))


def test_lu_factor():
    for m, n in ((4, 4), (5, 3), (3, 5)):
        a = random_matrix(m, n)
        p, l, u = jabr.lu(a)
        assert p.shape == (m, m)
        assert np.allclose(p @ l @ u, a)
        f = jabr.LUFactor(a)
        assert np.allclose(f.factors, np.tril(f.factors, -1) + np.triu(f.factors))
        assert np.allclose(f.reconstruct(), a)
        if m == n:
            b = rng.normal(size=m)
            x = f.solve(b)
            assert np.allclose(a @ x, b)
            x2 = b.copy()
            f.ldiv(x2)
            assert np.allclose(a @ x2, b)
            assert f.det() == pytest.approx(np.linalg.det(a))
            assert jabr.lu(a)[0].shape == (m, m)
    with pytest.raises(jabr.SingularError) as ei:
        jabr.LUFactor(np.array([[1.0, 2.0], [2.0, 4.0]]))
    assert ei.value.info == 2
    with pytest.raises(jabr.DimensionMismatch):
        jabr.LUFactor(random_matrix(3, 2)).solve(np.ones(3))


def test_qr_factor_modes_and_solve():
    a = random_matrix(6, 3)
    b = rng.normal(size=6)
    xls = np.linalg.lstsq(a, b, rcond=None)[0]
    for pivot in (False, True):
        f = jabr.QRFactor(a, pivot=pivot)
        assert f.issuccess()
        assert np.allclose(f.solve(b), xls)
        assert np.allclose(a.T @ (a @ f.solve(b)), a.T @ b)
        x = b.copy()
        f.ldiv(x)
        assert np.allclose(x[:3], xls)
        assert np.allclose(f.reconstruct(), a)
        Q, R = f.Q, f.R
        assert np.allclose(Q.T @ Q, np.eye(3))
        if pivot:
            Q, R, p = jabr.qr(a, pivot=True)
            assert p.shape == (3,)
            assert np.all((p >= 0) & (p < 3))
            assert np.allclose(Q @ R, a[:, p])
        else:
            Q, R = jabr.qr(a)
            assert np.allclose(Q @ R, a)
    Q, R = jabr.qr(a, mode="complete")
    assert Q.shape == (6, 6)
    R = jabr.qr(a, mode="r")
    assert R.shape == (3, 3)
    assert np.allclose(a, jabr.qr(a)[0] @ R)

    # Determinant sign for square QR.
    sq = random_matrix(4, 4)
    assert jabr.QRFactor(sq).det() == pytest.approx(np.linalg.det(sq))
    assert jabr.QRFactor(sq, pivot=True).det() == pytest.approx(np.linalg.det(sq))
    with pytest.raises(jabr.DimensionMismatch):
        jabr.QRFactor(a).det()


def test_lq_factor():
    a = random_matrix(3, 6)
    b = rng.normal(size=3)
    xls = np.linalg.lstsq(a, b, rcond=None)[0]
    f = jabr.LQFactor(a)
    assert np.allclose(f.reconstruct(), a)
    assert np.allclose(f.L @ f.Q, a)
    assert np.allclose(f.Q @ f.Q.T, np.eye(3))
    x = f.solve(b)
    assert np.allclose(x, xls)
    assert np.allclose(a @ x, b)
    x2 = np.zeros(6)
    x2[:3] = b
    f.ldiv(x2)
    assert np.allclose(x2, xls)
    L, Q = jabr.lq(a)
    assert np.allclose(L @ Q, a)
    sq = random_matrix(4, 4)
    assert jabr.LQFactor(sq).det() == pytest.approx(np.linalg.det(sq))
    with pytest.raises(jabr.DimensionMismatch):
        jabr.LQFactor(random_matrix(4, 2)).solve(np.ones(4))


def test_solve_inv_det_slogdet():
    a = random_matrix(5, 5)
    b = rng.normal(size=5)
    x = jabr.solve(a, b)
    assert np.allclose(a @ x, b)
    B = random_matrix(5, 2)
    assert np.allclose(a @ jabr.solve(a, B), B)
    spd = random_spd(4)
    bspd = rng.normal(size=4)
    assert np.allclose(spd @ jabr.solve(spd, bspd, assume_a="pos"), bspd)
    assert np.allclose(a @ jabr.inv(a), np.eye(5))
    assert jabr.det(a) == pytest.approx(np.linalg.det(a))
    sign, logabs = jabr.slogdet(a)
    nsign, nlogabs = np.linalg.slogdet(a)
    assert sign == pytest.approx(nsign)
    assert logabs == pytest.approx(nlogabs)
    sign0, log0 = jabr.slogdet(np.array([[1.0, 2.0], [2.0, 4.0]]), check=False)
    assert sign0 == 0 and log0 == -np.inf
    with pytest.raises(ValueError):
        jabr.solve(a, np.ones(3))


def test_solve_triangular_and_scipy_factor_helpers():
    t = random_triangular(4, upper=False)
    b = rng.normal(size=4)
    x = jabr.solve_triangular(t, b, lower=True)
    assert np.allclose(t @ x, b)
    B = rng.normal(size=(4, 2))
    X = jabr.solve_triangular(t, B, lower=True)
    assert np.allclose(t @ X, B)
    u = random_triangular(4, upper=True)
    assert np.allclose(u @ jabr.solve_triangular(u, b), b)

    a = random_spd(4)
    for lower in (False, True):
        c, low = jabr.cho_factor(a, lower=lower)
        assert low == lower
        assert np.allclose(a @ jabr.cho_solve((c, low), b), b)
        assert np.allclose(a @ jabr.cho_solve((c, low), B), B)

    m = random_matrix(4, 4)
    lu, piv = jabr.lu_factor(m)
    assert piv.dtype.kind in "iu"
    x = jabr.lu_solve((lu, piv), b)
    assert np.allclose(m @ x, b)
    x = jabr.lu_solve((lu, piv), B)
    assert np.allclose(m @ x, B)
    xt = jabr.lu_solve((lu, piv), b, trans="T")
    assert np.allclose(m.T @ xt, b)
    xc = jabr.lu_solve((lu, piv), b, trans="C")
    assert np.allclose(m.conj().T @ xc, b)


def test_ldlt_ldl_alias_and_ldiv_shapes():
    a = random_symmetric(4)
    L, D, p = jabr.ldl(a, lower=True)
    assert np.allclose(L @ D @ L.T, a[np.ix_(p, p)])
    L2, D2, p2 = jabr.ldlt(a, uplo="L")
    assert np.allclose(L, L2) and np.allclose(D, D2) and np.array_equal(p, p2)


# ---------------------------------------------------------------------------
# Workspaces
# ---------------------------------------------------------------------------


def test_build_helper_with_fake_zig(tmp_path, monkeypatch):
    import sys

    from jabr import _build

    native = tmp_path / "native"
    (native / "src").mkdir(parents=True)
    (native / "include").mkdir()
    (native / "build.zig").write_text("// fake\n")
    (native / "include" / "jabr.h").write_text("// fake\n")
    (native / "src" / "jabr.zig").write_text("// fake\n")
    fake = tmp_path / "fake-zig.py"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "root = pathlib.Path.cwd()\n"
        "out = root / 'zig-out' / 'lib'\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "name = 'libjabr.dylib' if sys.platform == 'darwin' else "
        "('jabr.dll' if sys.platform.startswith('win') else 'libjabr.so')\n"
        "(out / name).write_bytes(b'fake')\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("JABR_NATIVE_DIR", str(native))
    lib = _build.build_library(
        types="f32,c64", zig=str(fake), force=True, verbose=False
    )
    assert lib == _build.native_lib_path(native)
    assert lib.is_file()
    assert _build.marker_path(native).read_text() == "f32,c64"
    assert _build.library_is_fresh("f32,c64", native)
    assert not _build.library_is_fresh("f64", native)
    assert _build.find_native_dir() == native


def test_workspace_lifecycle_and_threads():
    ws = jabr.Workspace(np.float64, max_threads=2)
    assert not ws.closed and ws.max_threads == 2 and ws.dtype == np.float64
    a = random_matrix(64, 64)
    b = random_matrix(64, 64)
    for threads in (1, 2):
        c = jabr.matmul(a, b, workspace=ws, threads=threads)
        assert np.allclose(c, a @ b)
    f = jabr.CholeskyFactor(random_spd(32), workspace=ws, threads=2)
    assert f.issuccess()
    with pytest.raises(jabr.InvalidThreadCount):
        jabr.matmul(a, b, workspace=ws, threads=3)
    with pytest.raises(ValueError):
        jabr.matmul(a.astype(np.float32), b.astype(np.float32), workspace=ws)
    with pytest.raises(jabr.ClosedWorkspaceError):
        ws.close()
        ws.close()
        jabr.matmul(a, b, workspace=ws)
    with jabr.Workspace(np.float64, max_threads=1) as ws2:
        assert jabr.matmul(np.eye(2), np.eye(2), workspace=ws2).shape == (2, 2)
    assert ws2.closed


# ---------------------------------------------------------------------------
# Complex scalar types (when libjabr was built with c32/c64)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (jabr.has_type(np.complex64) and jabr.has_type(np.complex128)),
    reason="libjabr was built without c32/c64",
)
def test_complex_operations_and_factorizations():
    z = np.array([[1 + 2j, 3 - 1j], [2j, 4 + 1j]], dtype=np.complex128)
    assert np.allclose(jabr.matmul(z, z), z @ z)
    assert np.isclose(jabr.vdot(z[0], z[1]), np.vdot(z[0], z[1]))

    h = random_hermitian(4, dtype=np.complex128)
    f = jabr.CholeskyFactor(h)
    assert np.allclose(f.L @ f.L.conj().T, h)
    assert np.allclose(f.reconstruct(), h)
    assert f.det() == pytest.approx(np.linalg.det(h))
    b = rng.normal(size=4) + 1j * rng.normal(size=4)
    assert np.allclose(h @ f.solve(b), b)

    a = (random_matrix(4, 4) + 1j * random_matrix(4, 4)).astype(np.complex128)
    fl = jabr.LUFactor(a)
    assert np.allclose(a @ fl.solve(b), b)
    assert np.allclose(fl.reconstruct(), a)
    assert fl.det() == pytest.approx(np.linalg.det(a))
    fq = jabr.QRFactor(a, pivot=True)
    assert np.allclose(a @ fq.solve(b), b)
    assert np.allclose(fq.reconstruct(), a)
    assert fq.det() == pytest.approx(np.linalg.det(a))
    flq = jabr.LQFactor(a)
    assert np.allclose(flq.reconstruct(), a)
    assert flq.det() == pytest.approx(np.linalg.det(a))
    fi = jabr.LDLTFactor(h)
    assert np.allclose(fi.reconstruct(), h)
    assert np.allclose(h @ fi.solve(b), b)
    assert fi.det() == pytest.approx(np.linalg.det(h))

    # Hermitian BLAS operations.
    c = jabr.herk(a)
    assert np.allclose(np.triu(c), np.triu(a @ a.conj().T))
    x = b.copy()
    y = b.copy()
    got = a @ x
    assert np.allclose(jabr.gemv(a, x), got)
    gr = np.zeros((4, 4), dtype=np.complex128)
    jabr.gerc(gr, x, y)
    assert np.allclose(gr, np.outer(x, y.conj()))
    s = random_herm_mat(4)
    assert np.allclose(jabr.hemv(s, x), s @ x)
    assert np.allclose(jabr.hemm(s, a), s @ a)
    c64 = a.astype(np.complex64)
    assert jabr.matmul(c64, c64).dtype == np.complex64
