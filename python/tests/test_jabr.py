"""Test suite for the Jabr Python wrapper.

Run from the repository root with ``pytest python/tests`` (or
``PYTHONPATH=python python -m unittest discover python/tests``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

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

    # out sharing memory with an input would need a temporary: an error.
    shared = a.copy()
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        jabr.matmul(shared, b, out=shared, alpha=2.0, beta=3.0)

    # Fortran-order and row-strided (leading dimension) outputs are written
    # directly; a doubly-strided output cannot be described and raises.
    out_f = np.asfortranarray(np.zeros((3, 3)))
    assert jabr.matmul(a, b, out=out_f) is out_f
    assert np.allclose(out_f, a @ b)
    base = np.zeros((6, 6))
    out_ld = base[::2, :3]
    jabr.matmul(a, b, out=out_ld)
    assert np.allclose(base[::2, :3], a @ b)
    out_ld_t = base[::2, :3].T
    jabr.matmul(a, b, out=out_ld_t)
    assert np.allclose(base[::2, :3].T, a @ b)
    with pytest.raises(jabr.InvalidArgument, match="np.ascontiguousarray"):
        jabr.matmul(a, b, out=np.zeros((6, 6))[::2, ::2])

    # out must have exactly the result dtype (no same_kind narrowing).
    out32 = np.zeros((3, 3), dtype=np.float32)
    with pytest.raises(jabr.InvalidArgument, match="dtype float32"):
        jabr.matmul(a, b, out=out32)
    assert not out32.any()

    # Read-only and describable non-standard inputs.
    ro = a.copy()
    ro.flags.writeable = False
    assert np.allclose(jabr.matmul(ro, b), a @ b)
    assert np.allclose(jabr.matmul(a.T, b.T), a.T @ b.T)
    big = random_matrix(6, 6)
    assert np.allclose(
        jabr.matmul(big[::2, :3], big[:3, :3].T), big[::2, :3] @ big[:3, :3].T
    )
    # Doubly-strided, negative-stride and broadcast matrices need a copy.
    for bad in (
        big[::2, ::2][:3, :3],
        big[:3, :3][::-1],
        np.broadcast_to(a[0], (3, 3)),
    ):
        with pytest.raises(jabr.InvalidArgument, match="cannot\\s+describe"):
            jabr.matmul(bad, b)
    assert np.allclose(
        jabr.matmul(np.ascontiguousarray(big[::2, ::2]), b), big[::2, ::2] @ b
    )
    # Non-native byte order and misaligned data raise with the fix-up.
    with pytest.raises(jabr.InvalidArgument, match="newbyteorder"):
        jabr.matmul(a.astype(">f8"), b)
    raw = np.zeros(9 * 8 + 1, dtype=np.uint8)
    mis = raw[1:].view(np.float64).reshape(3, 3)
    with pytest.raises(jabr.InvalidArgument, match="aligned"):
        jabr.matmul(mis, b)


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
    ld = np.dtype(np.longdouble)
    if ld.itemsize > 8:
        if jabr.has_type(np.longdouble):
            A = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=ld)
            C = jabr.matmul(A, A)
            assert C.dtype == ld
            assert np.allclose(C.astype(np.float64), [[17.0, 7.0], [7.0, 10.0]])
            F = jabr.CholeskyFactor(A)
            assert np.allclose(F.reconstruct().astype(np.float64), A.astype(np.float64))
        else:
            with pytest.raises((TypeError, RuntimeError)):
                jabr.matmul(np.array([1.0], dtype=ld), np.array([1.0], dtype=ld))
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
    from jabr import _build, _lib

    assert set(jabr.available_dtypes()) <= set(_lib.SUPPORTED_DTYPES)

    assert _build.DEFAULT_TYPES == "all"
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


def test_packed_rank_updates_reject_promoting_inplace_ap():
    # An in-place packed update cannot reach the caller's array through a
    # promoted copy, so a dtype mismatch is an error, not a lost update.
    x64 = np.array([1.0, 2.0])
    for call in (
        lambda ap: jabr.spr(ap, 2, x64, alpha=1.0),
        lambda ap: jabr.spr2(ap, 2, x64, x64, alpha=1.0),
        lambda ap: jabr.spr(ap, 2, np.array([1.0, 2.0], dtype=np.float32), alpha=1j),
    ):
        ap = jabr.array([1.0, 2.0, 3.0], dtype="f32")
        with pytest.raises(jabr.InvalidArgument, match="updated in place"):
            call(ap)
        assert np.array_equal(ap, [1.0, 2.0, 3.0])
    # Matching dtypes update in place; lists have no caller storage to update.
    ap = np.array([1.0, 2.0, 3.0])
    jabr.spr2(ap, 2, x64, x64, alpha=1.0)
    assert np.allclose(ap, [3.0, 6.0, 11.0])
    out = jabr.spr([1.0, 2.0, 3.0], 2, x64, alpha=1.0)
    assert np.allclose(out, [2.0, 4.0, 7.0])


def test_inplace_blas_operands_reject_dtype_change():
    # A promoted result used to be narrowed back into the caller's array with
    # np.copyto (f64 into f32, complex into real, float into int).
    x64 = np.array([1.0, 2.0])

    def f32():
        return np.zeros(2, dtype=np.float32)

    def m32():
        return np.zeros((2, 2), dtype=np.float32)

    cases = [
        (f32, lambda v: jabr.blas.axpy(1.0, x64, v)),
        (f32, lambda v: jabr.blas.axpby(1.0, x64, 1.0, v)),
        (f32, lambda v: jabr.blas.copy(x64, v)),
        (f32, lambda v: jabr.blas.swap(x64.copy(), v)),
        (f32, lambda v: jabr.blas.gemv(np.eye(2), x64, y=v, beta=1.0)),
        (f32, lambda v: jabr.blas.symv(np.eye(2), x64, y=v)),
        (f32, lambda v: jabr.blas.trmv(np.eye(2), v)),
        (f32, lambda v: jabr.blas.trsv(np.eye(2), v)),
        (f32, lambda v: jabr.blas.tpmv(np.ones(3), 2, v)),
        (lambda: np.ones(2), lambda v: jabr.blas.scal(1j, v)),
        (lambda: np.arange(2), lambda v: jabr.blas.axpy(1.0, x64, v)),
        (lambda: np.ones(2).astype(">f8"), lambda v: jabr.blas.scal(2.0, v)),
        (m32, lambda a: jabr.blas.ger(a, x64, x64)),
        (m32, lambda a: jabr.blas.syr(a, x64)),
        (m32, lambda a: jabr.blas.syr2(a, x64, x64)),
        (lambda: np.zeros((2, 2)), lambda a: jabr.blas.ger(a, x64, x64, alpha=1j)),
    ]
    for make, call in cases:
        arr = make()
        before = arr.copy()
        with pytest.raises(jabr.InvalidArgument, match="updated in place|newbyteorder"):
            call(arr)
        assert np.array_equal(arr, before)
    # Matching dtypes (including describable strided views) update the
    # caller's storage; a doubly-strided view cannot be described and raises
    # instead of being updated through a hidden copy.
    a = np.zeros((4, 4))
    jabr.blas.ger(a[::2, :2], x64, x64)
    assert np.array_equal(a[::2, :2], np.outer(x64, x64))
    with pytest.raises(jabr.InvalidArgument, match="copy the result back"):
        jabr.blas.ger(a[::2, ::2], x64, x64)
    y = np.zeros(4, dtype=np.float32)
    jabr.blas.axpy(2.0, np.ones(2, dtype=np.float32), y[::-2])
    assert np.array_equal(y, [0.0, 2.0, 0.0, 2.0])
    # Lists are not caller storage: a new array at the promoted dtype.
    out = jabr.blas.syr([[0, 0], [0, 0]], x64)
    assert out.dtype == np.float64 and np.allclose(out, [[1, 2], [0, 4]])
    assert np.allclose(jabr.blas.scal(1j, [1.0, 2.0]), [1j, 2j])
    assert np.allclose(jabr.blas.spr([0, 0, 0], 2, x64), [1, 2, 4])
    # rotm works in the vectors' own dtype (it used to promote to float64).
    x32 = np.array([1.0, 2.0], dtype=np.float32)
    y32 = np.array([3.0, 4.0], dtype=np.float32)
    jabr.blas.rotm(x32, y32, [-1.0, 0.5, 0.1, 0.2, 0.3])
    assert np.allclose(x32, [1.1, 1.8]) and np.allclose(y32, [1.0, 1.4])


def test_matmul_vector_beta_and_numpy_complex_alpha():
    # beta * out was dropped for matrix @ vector and vector @ vector, so
    # mul(c, A, x, beta=1) overwrote c; vector @ matrix rejected beta.
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    x = np.array([1.0, 1.0])
    out = np.array([10.0, 20.0])
    assert jabr.matmul(A, x, out=out, beta=1.0) is out
    assert np.allclose(out, A @ x + [10.0, 20.0])
    out = np.array([10.0, 20.0])
    jabr.matmul(x, A, out=out, alpha=3.0, beta=2.0)
    assert np.allclose(out, 3 * (x @ A) + [20.0, 40.0])
    c = np.array([10.0, 20.0])
    jabr.mul(c, A, x, beta=1.0)
    assert np.allclose(c, [13.0, 27.0])
    s = np.array(5.0)
    jabr.matmul(x, x, out=s, beta=1.0)
    assert s == 7.0
    # A NumPy complex64 alpha is not a Python complex; its imaginary part was
    # discarded (with a ComplexWarning), giving zeros.
    alpha = np.complex64(1j)
    assert np.allclose(jabr.matmul(A, x, alpha=alpha), (A @ x) * 1j)
    assert np.allclose(jabr.matmul(A, A, alpha=alpha), (A @ A) * 1j)
    assert np.allclose(
        jabr.matmul(jabr.Triangular(A), x, alpha=alpha), (np.triu(A) @ x) * 1j
    )


def test_inplace_solves_reject_dtype_change():
    # In-place solves worked in the factor's dtype and narrowed the solution
    # back into x (float64 into float32; complex into real for sparse ldiv).
    A = np.array([[2.0, 1.0], [0.0, 4.0]])
    calls = [
        lambda b: jabr.ldiv(A, b),
        lambda b: jabr.ldiv(jabr.Triangular(A), b),
        lambda b: jabr.rdiv(b, A),
        lambda b: jabr.LUFactor(A).ldiv(b),
        lambda b: jabr.CholeskyFactor(A.T @ A).ldiv(b),
        lambda b: jabr.SparseLUFactor(jabr.as_sparse_csc(A + 1j * np.eye(2))).ldiv(b),
    ]
    for call in calls:
        b = np.array([1.0, 2.0], dtype=np.float32)
        with pytest.raises(jabr.InvalidArgument, match="updated in place"):
            call(b)
        assert np.array_equal(b, [1.0, 2.0])
    # A list cannot be solved in place (the unchanged list was returned).
    with pytest.raises(TypeError, match="in place"):
        jabr.LUFactor(A).ldiv([1.0, 2.0])
    # Matching dtypes solve in place; a float32 triangular view with a Python
    # alpha stays float32 (the scaling used to promote to float64).
    b = np.array([1.0, 2.0])
    jabr.LUFactor(A).ldiv(b)
    assert np.allclose(b, np.linalg.solve(A, [1.0, 2.0]))
    b32 = np.array([1.0, 2.0], dtype=np.float32)
    jabr.ldiv(jabr.Triangular(A.astype(np.float32)), b32, alpha=2.0)
    assert np.allclose(b32, 2 * np.linalg.solve(A, [1.0, 2.0]))
    # A complex solution is never written into a real out.
    F = jabr.SparseLUFactor(jabr.as_sparse_csc(A + 1j * np.eye(2)))
    with pytest.raises(jabr.InvalidArgument, match="never casts"):
        F.ldiv(np.array([1.0 + 0j, 2.0]), out=np.zeros(2))


def test_assume_a_sym_is_complex_symmetric():
    # assume_a="sym" factored a complex symmetric matrix as Hermitian.
    S = np.array([[2, 1 + 1j], [1 + 1j, 3]])
    H = np.array([[2, 1 + 1j], [1 - 1j, 3]])
    b = np.array([1, 2j])
    for lower in (False, True):
        assert np.allclose(
            jabr.solve(S, b, assume_a="sym", lower=lower), np.linalg.solve(S, b)
        )
        assert np.allclose(
            jabr.solve(H, b, assume_a="her", lower=lower), np.linalg.solve(H, b)
        )
    assert np.allclose(
        jabr.factorize(S, assume_a="symmetric").solve(b), np.linalg.solve(S, b)
    )
    assert np.allclose(jabr.solve(H, b, assume_a="ldlt"), np.linalg.solve(H, b))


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


def test_structured_views_and_packed_dispatch():
    rng_local = np.random.default_rng(11)
    A = rng_local.normal(size=(4, 4))
    S = A + A.T
    x = rng_local.normal(size=4)
    B = rng_local.normal(size=(4, 3))
    for uplo in ("U", "L"):
        sym = jabr.Symmetric(S, uplo=uplo)
        assert np.allclose(sym.to_numpy(), S)
        assert np.allclose(sym @ x, S @ x)
        assert np.allclose(x @ sym, x @ S)
        assert np.allclose(sym @ B, S @ B)
        assert np.allclose(B.T @ sym, B.T @ S)
        assert np.allclose(jabr.matmul(sym, B, alpha=2.0), 2.0 * (S @ B))
        out = np.zeros_like(B)
        assert jabr.matmul(sym, B, out=out) is out
        assert np.allclose(out, S @ B)
        # Cholesky and LDLT accept the structured view and read only its triangle.
        spd = S @ S.T + 4.0 * np.eye(4)
        SPD = spd + spd.T
        sym_spd = jabr.Symmetric(SPD, uplo=uplo)
        assert np.allclose(jabr.CholeskyFactor(sym_spd).reconstruct(), SPD, atol=1e-10)
        assert np.allclose(jabr.LDLTFactor(sym_spd).reconstruct(), SPD, atol=1e-10)
        assert np.allclose(jabr.solve(sym_spd, x), np.linalg.solve(SPD, x))
        assert jabr.LinearAlgebra.isposdef(sym_spd)

    T = np.triu(rng_local.normal(size=(4, 4))) + np.diag([2.0, 3.0, 4.0, 5.0])
    views = [
        jabr.UpperTriangular(T),
        jabr.LowerTriangular(T.T),
        jabr.UpperTriangular(T, unit_diagonal=True),
        jabr.UpperTriangular(T).T,
        jabr.UpperTriangular(T).H,
    ]
    for view in views:
        dense = view.to_numpy()
        assert np.allclose(view @ B, dense @ B)
        assert np.allclose(B.T @ view, B.T @ dense)
        assert np.allclose(view @ x, dense @ x)
        assert np.allclose(x @ view, x @ dense)
        assert np.allclose(jabr.solve(view, dense @ x), x, atol=1e-10)
        assert np.allclose(jabr.solve_triangular(view, dense @ x), x, atol=1e-10)

    # Packed symmetric/Hermitian and triangular storage + dispatch.
    SPD = A @ A.T + 4.0 * np.eye(4)
    for uplo in ("U", "L"):
        P = jabr.PackedSymmetric(SPD, uplo=uplo)
        assert P.shape == (4, 4)
        assert np.allclose(P.to_numpy(), SPD)
        assert np.allclose(P @ x, SPD @ x)
        assert np.allclose(x @ P, x @ SPD)
        assert np.allclose(P @ B, SPD @ B)
        assert np.allclose(B.T @ P, B.T @ SPD)
        assert np.allclose(jabr.CholeskyFactor(P).reconstruct(), SPD, atol=1e-10)
        assert np.allclose(jabr.solve(P, x), np.linalg.solve(SPD, x))
        raw = np.asarray(P.to_numpy())
        packed = jabr.PackedSymmetric(raw, n=4, uplo=uplo)
        assert np.allclose(packed.to_numpy(), SPD)
    U = np.triu(rng_local.normal(size=(4, 4))) + np.diag([2.0, 3.0, 4.0, 5.0])
    for uplo in ("U", "L"):
        base = U if uplo == "U" else np.tril(U.T) + np.diag([2.0, 3.0, 4.0, 5.0])
        PT = jabr.PackedTriangular(base, n=4, uplo=uplo)
        dense = PT.to_numpy()
        assert np.allclose(PT @ B, dense @ B)
        assert np.allclose(x @ PT, x @ dense)
        assert np.allclose(jabr.solve(PT, dense @ x), x, atol=1e-10)
        assert np.allclose(jabr.solve(PT, dense @ B), B, atol=1e-10)
        PT_unit = jabr.PackedTriangular(base, n=4, uplo=uplo, unit_diagonal=True)
        dense_unit = PT_unit.to_numpy()
        assert np.all(np.diag(dense_unit) == 1)

    # Structured outputs preserve beta and cast back safely.
    sym = jabr.Symmetric(S)
    out = np.ones_like(B)
    initial = out.copy()
    res = jabr.matmul(sym, B, out=out, alpha=2.0, beta=3.0)
    assert res is out
    assert np.allclose(out, 2.0 * (S @ B) + 3.0 * initial)
    with pytest.raises(TypeError):
        jabr.CholeskyFactor(jabr.UpperTriangular(T))


def test_inplace_mul_ldiv_rdiv_and_right_solves():
    rng_local = np.random.default_rng(12)
    A = rng_local.normal(size=(4, 4))
    B = rng_local.normal(size=(4, 3))
    C = rng_local.normal(size=(4, 3))
    initial = C.copy()
    assert jabr.mul(C, A, B, alpha=2.0, beta=3.0) is C
    assert np.allclose(C, 2.0 * (A @ B) + 3.0 * initial)

    x = rng_local.normal(size=4)
    x_orig = x.copy()
    assert jabr.ldiv(A, x) is x
    assert np.allclose(A @ x, x_orig)
    x = x_orig.copy()
    out = np.zeros_like(x)
    assert jabr.ldiv(A, x, out=out) is out
    assert np.allclose(A @ out, x_orig)
    assert np.allclose(x, x_orig)
    expected = 2.0 * np.linalg.solve(A, x_orig)
    assert np.allclose(jabr.ldiv(A, x_orig, alpha=2.0), expected)

    T = np.triu(A) + np.diag([2.0, 3.0, 4.0, 5.0])
    x = x_orig.copy()
    assert np.allclose(
        jabr.ldiv(jabr.UpperTriangular(T), x), np.linalg.solve(T, x_orig)
    )

    X = rng_local.normal(size=(3, 4))
    X_orig = X.copy()
    assert jabr.rdiv(X, A) is X
    assert np.allclose(X @ A, X_orig)
    X = X_orig.copy()
    out = np.zeros_like(X)
    assert jabr.rdiv(X, A, out=out) is out
    assert np.allclose(out @ A, X_orig)
    assert np.allclose(X, X_orig)
    X = X_orig.copy()
    assert np.allclose(jabr.rdiv(X, A.T), X_orig @ np.linalg.inv(A.T))
    X = X_orig.copy()
    assert np.allclose(jabr.rdiv(X, A.conj().T), X_orig @ np.linalg.inv(A.conj().T))
    X = X_orig.copy()
    assert np.allclose(jabr.rdiv(X, jabr.UpperTriangular(T)), X_orig @ np.linalg.inv(T))
    X = X_orig.copy()
    assert np.allclose(
        jabr.rdiv(X, jabr.UpperTriangular(T), trans="T"),
        X_orig @ np.linalg.inv(T.T),
    )
    v = rng_local.normal(size=4)
    v0 = v.copy()
    assert np.allclose(jabr.rdiv(v, T), v0 @ np.linalg.inv(T))


def test_factor_parity_and_transposed_solves():
    rng_local = np.random.default_rng(13)
    A = rng_local.normal(size=(4, 4))
    SPD = A @ A.T + 4.0 * np.eye(4)
    b = rng_local.normal(size=4)
    B = rng_local.normal(size=(4, 2))
    Fchol = jabr.CholeskyFactor(SPD)
    Flu = jabr.LUFactor(A)
    Flq = jabr.LQFactor(A)
    Fqr = jabr.QRFactor(A)
    Fldlt = jabr.bunchkaufman(SPD)
    assert isinstance(Fldlt, jabr.LDLTFactor)
    for F in (Fchol, Flu, Flq, Fqr, Fldlt):
        A_dense = F.reconstruct()
        for trans, op in (("N", A_dense), ("T", A_dense.T), ("C", A_dense.conj().T)):
            x = F.solve(b, trans=trans)
            assert np.allclose(op @ x, b, atol=1e-10), (type(F).__name__, trans)
            X = F.solve(B, trans=trans)
            assert np.allclose(op @ X, B, atol=1e-10), (type(F).__name__, trans)
        out = np.zeros_like(b)
        assert F.ldiv(b, out=out) is out
        assert np.allclose(A_dense @ out, b, atol=1e-10)
        X = b.copy()
        assert F.ldiv(X, trans="T") is X
        assert np.allclose(A_dense.T @ X, b, atol=1e-10)

    # factorize chooses a factor object based on structure.
    assert isinstance(jabr.factorize(A), jabr.LUFactor)
    assert isinstance(jabr.factorize(SPD, assume_a="pos"), jabr.CholeskyFactor)
    assert isinstance(jabr.factorize(jabr.Symmetric(SPD)), jabr.LDLTFactor)
    tri = jabr.UpperTriangular(np.triu(A) + 4 * np.eye(4))
    Ftri = jabr.factorize(tri)
    assert isinstance(Ftri, jabr.TriangularFactor)
    x = Ftri.solve(tri @ b)
    assert np.allclose(x, b)
    assert np.isclose(Ftri.det(), np.linalg.det(tri.to_numpy()))
    out = np.zeros_like(b)
    assert Ftri.ldiv(tri @ b, out=out) is out
    assert np.allclose(out, b)

    # logabsdet/logdet match Julia conventions; logdet rejects negative real det.
    sign, logabs = jabr.slogdet(A)
    la_logabs, la_sign = jabr.logabsdet(A)
    assert np.isclose(la_logabs, logabs)
    assert np.allclose(la_sign, sign)
    spd_logabs, _ = jabr.logabsdet(SPD)
    assert np.isclose(jabr.logdet(SPD), spd_logabs)
    with pytest.raises(ValueError):
        jabr.logdet(np.diag([-1.0, 2.0, 3.0, 4.0]))
    logabs_c, sign_c = jabr.logabsdet(jabr.Symmetric(SPD))
    assert np.isclose(logabs_c, spd_logabs)
    assert np.isclose(sign_c, 1.0)


def test_more_norms_and_julia_linear_algebra_api():
    rng_local = np.random.default_rng(14)
    v = rng_local.normal(size=5)
    for p in (1, 2, 3, 0.5, np.inf, -np.inf, 0):
        assert np.isclose(jabr.norm(v, p), np.linalg.norm(v, p))
    A = rng_local.normal(size=(4, 4))
    for p in (None, "fro", 1, -1, np.inf, -np.inf):
        assert np.isclose(jabr.norm(A, p), np.linalg.norm(A, p))
    for p in (2, -2, "nuc"):
        assert np.isclose(jabr.norm(A, p), np.linalg.norm(A, p))
    assert np.allclose(jabr.norm(A, axis=0), np.linalg.norm(A, axis=0))
    assert np.allclose(jabr.norm(A, ord=1, axis=1), np.linalg.norm(A, ord=1, axis=1))
    assert np.allclose(jabr.norm(A, ord="fro", axis=(0, 1)), np.linalg.norm(A, "fro"))
    assert np.isclose(jabr.norm(A, ord=1, axis=(0, 1)), np.linalg.norm(A, 1))
    assert np.isclose(jabr.opnorm(A, 1), np.linalg.norm(A, 1))
    assert np.isclose(jabr.opnorm(A, np.inf), np.linalg.norm(A, np.inf))
    assert np.isclose(jabr.opnorm(A), np.linalg.norm(A, 2))
    # Integer inputs give floating norms (no truncation), like NumPy.
    Ai = np.array([[1, 2], [3, 4]])
    for p in (None, 2, -2, "nuc"):
        assert np.isclose(jabr.norm(Ai, p), np.linalg.norm(Ai, p))
    assert np.isclose(jabr.opnorm(Ai), np.linalg.norm(Ai, 2))
    assert np.allclose(
        jabr.norm(Ai[None], 2, axis=(1, 2)), np.linalg.norm(Ai[None], 2, axis=(1, 2))
    )
    assert np.isclose(jabr.norm(np.array([3, 4]), 2), 5.0)
    i8 = np.array([[12, 1]], dtype=np.int8)[None]
    assert np.allclose(jabr.norm(i8, axis=(1, 2)), np.linalg.norm(i8, axis=(1, 2)))
    assert np.isclose(
        jabr.norm(np.array([1, 2]), -1), np.linalg.norm(np.array([1, 2]), -1)
    )
    assert jabr.norm(np.array([[-128]], dtype=np.int8), 1) == 128.0
    assert isinstance(jabr.norm(np.int64(-3)), float) and jabr.norm(np.int64(-3)) == 3.0
    B3 = rng_local.normal(size=(2, 3, 4))
    for p in (1, -1, np.inf, -np.inf):
        for ax in ((1, 2), (2, 1), (0, 2)):
            for kd in (False, True):
                got = jabr.norm(B3, p, axis=ax, keepdims=kd)
                want = np.linalg.norm(B3, p, axis=ax, keepdims=kd)
                assert got.shape == want.shape and np.allclose(got, want)
        assert np.ndim(jabr.norm(A, p, axis=(0, 1))) == 0
    with pytest.raises(np.exceptions.AxisError):
        jabr.norm(np.array([3.0, 4.0]), axis=1)
    obj = np.array([1 + 1j, 2], dtype=object)
    assert np.isclose(jabr.norm(obj, 1), np.linalg.norm(obj, 1))
    T3 = rng_local.normal(size=(2, 2, 3))
    assert np.isclose(jabr.norm(T3), np.linalg.norm(T3))
    assert jabr.norm(T3, keepdims=True).shape == np.linalg.norm(T3, keepdims=True).shape
    with pytest.raises(ValueError):
        jabr.norm(T3, 1)
    assert np.array_equal(jabr.matrix_rank(np.ones((2, 2, 2))), [1, 1])
    assert jabr.cond(np.zeros((2, 2))) == np.inf
    assert jabr.cond(np.array([[1.0, 0.0], [0.0, 0.0]]), 1) == np.inf
    assert jabr.cond(np.zeros((2, 2)), -2) == np.inf
    tiny = np.diag([1.0, 1e-13])
    assert np.allclose(jabr.pinv(tiny), np.linalg.pinv(tiny))
    kd = jabr.norm(np.array([3.0, 4.0]), axis=0, keepdims=True)
    assert kd.shape == (1,) and np.isclose(kd[0], 5.0)
    assert np.allclose(jabr.normalize(v), v / np.linalg.norm(v))
    assert np.isclose(jabr.tr(A), np.trace(A))

    LA = jabr.LinearAlgebra
    M = LA.Matrix(A)
    B = LA.Matrix(rng_local.normal(size=(4, 3)))
    assert isinstance(M, jabr.ndarray)
    assert isinstance(M * B, LA.Matrix)
    assert np.allclose(M * B, A @ B)
    assert np.allclose(M @ B, A @ B)
    assert np.allclose(M * 2, 2 * A)
    assert np.allclose(2 * M, 2 * A)
    x = rng_local.normal(size=4)
    assert np.allclose(M * x, A @ x)
    assert np.allclose(x @ M, x @ A)
    X = rng_local.normal(size=(3, 4))
    assert np.allclose(M.T, A.T)
    assert np.allclose(M.H, A.conj().T)
    assert np.allclose(M / A, np.eye(4), atol=1e-10)
    # Julia-style factor constructors return factor objects.
    assert isinstance(
        LA.cholesky(jabr.Symmetric(A @ A.T + 4 * np.eye(4))), jabr.CholeskyFactor
    )
    assert isinstance(LA.lu(A), jabr.LUFactor)
    assert isinstance(LA.qr(A), jabr.QRFactor)
    assert isinstance(LA.ldlt(A + 4 * np.eye(4)), jabr.LDLTFactor)
    assert isinstance(LA.bunchkaufman(A + 4 * np.eye(4)), jabr.LDLTFactor)
    assert isinstance(LA.lq(A), jabr.LQFactor)
    # Julia dot conjugates its first argument.
    z = np.array([1 + 2j, 3 - 1j])
    w = np.array([2 - 1j, 4 + 2j])
    if jabr.has_type(np.complex128):
        assert np.isclose(LA.dot(z, w), np.vdot(z, w))
    # lmul/rmul and in-place helpers.
    B1 = B.copy()
    # A general matrix would need a hidden temporary: an error. A triangular
    # view multiplies in place (TRMM) and a scalar scales in place.
    with pytest.raises(jabr.InvalidArgument, match="temporary"):
        LA.lmul(M, B1)
    U = jabr.UpperTriangular(np.triu(A))
    assert LA.lmul(U, B1) is B1
    assert np.allclose(B1, np.triu(A) @ B.to_numpy())
    B3 = B.to_numpy().T.copy()
    assert LA.rmul(B3, U) is B3
    assert np.allclose(B3, B.to_numpy().T @ np.triu(A))
    with pytest.raises(jabr.InvalidArgument, match="narrows"):
        LA.rmul(B.to_numpy().copy(), 1j)
    B2 = LA.Matrix(B.to_numpy() * 2)
    assert np.allclose(LA.rmul(B2, 0.5), B.to_numpy())
    assert LA.issymmetric(jabr.Symmetric(A + A.T))
    assert LA.ishermitian(jabr.Hermitian(A + A.conj().T))
    assert LA.istriu(jabr.UpperTriangular(np.triu(A)))
    assert LA.istril(jabr.LowerTriangular(np.tril(A)))
    assert LA.isdiag(np.diag(np.diag(A)))
    assert LA.isposdef(LA.Matrix(A @ A.T + 4 * np.eye(4)))
    assert not LA.isposdef(-np.eye(4))


# ---------------------------------------------------------------------------
# Workspaces
# ---------------------------------------------------------------------------


def test_qr_transposed_and_conjugate_solves():
    A = np.array([[1 + 1j, 2], [3, 4 - 1j]])
    b = np.array([1 + 0j, 0.5j])
    for pivot in (False, True):
        F = jabr.QRFactor(A, pivot=pivot)
        for trans, M in (("N", A), ("T", A.T), ("C", A.conj().T), ("J", A.conj())):
            assert np.allclose(F.solve(b, trans=trans), np.linalg.solve(M, b))
            x = b.copy()
            F.ldiv(x, trans=trans)
            assert np.allclose(x, np.linalg.solve(M, b))
    R = np.array([[1.0, 2.0], [3.0, 4.0]])
    G = jabr.QRFactor(R, pivot=True)
    assert np.allclose(G.solve(np.array([1.0, 2.0]), trans="T"), [1.0, 0.0])
    assert np.allclose(G.solve(np.array([1.0, 2.0]), trans="C"), [1.0, 0.0])
    B = np.array([[1.0, 0.0], [2.0, 1.0]])
    assert np.allclose(G.solve(B, trans="T"), np.linalg.solve(R.T, B))
    # Conjugate-only least squares on a tall complex matrix.
    T = np.array([[1 + 1j, 2], [3, 4 - 1j], [0.5, 1j]])
    c = np.array([1.0, 2.0j, -1.0])
    for pivot in (False, True):
        got = jabr.QRFactor(T, pivot=pivot).solve(c, trans="J")
        want = np.linalg.lstsq(T.conj(), c, rcond=None)[0]
        assert np.allclose(got, want)


def test_build_helper_with_fake_zig(tmp_path, monkeypatch):
    import sys

    from jabr import _build

    native = tmp_path / "native"
    (native / "src").mkdir(parents=True)
    (native / "include").mkdir()
    (native / "build.zig").write_text("// fake\n")
    (native / "include" / "jabr.h").write_text("// fake\n")
    (native / "src" / "jabr.zig").write_text("// fake\n")
    # Any Zig project with a build.zig is not Jabr's native/ directory.
    assert not _build.is_native_dir(native)
    (native / "src" / "capi.zig").write_text("// fake\n")
    assert _build.is_native_dir(native)
    script = tmp_path / "fake-zig.py"
    # Like `zig build lib`: the library goes to zig-out/lib (Windows DLLs to
    # zig-out/bin) and the -Dtypes record always to zig-out/lib.
    script.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "root = pathlib.Path.cwd()\n"
        "out = root / 'zig-out' / 'lib'\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "win = sys.platform.startswith('win')\n"
        "libdir = root / 'zig-out' / ('bin' if win else 'lib')\n"
        "libdir.mkdir(parents=True, exist_ok=True)\n"
        "name = 'libjabr.dylib' if sys.platform == 'darwin' else "
        "('jabr.dll' if win else 'libjabr.so')\n"
        "(libdir / name).write_bytes(b'fake')\n"
        "types = [a[len('-Dtypes='):] for a in sys.argv if a.startswith('-Dtypes=')]\n"
        "(out / 'libjabr.types').write_text(types[0] if types else 'f32,f64')\n"
    )
    if sys.platform.startswith("win"):
        # Windows cannot launch a .py file directly (WinError 193), whatever its
        # shebang; a .cmd wrapper running the interpreter is directly runnable.
        fake = tmp_path / "fake-zig.cmd"
        fake.write_text(f'@echo off\n"{sys.executable}" "{script}" %*\n')
    else:
        fake = script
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
    # A manual build changes Zig's record, and freshness follows it.
    _build.marker_path(native).write_text("all")
    assert _build.library_is_fresh("all", native)
    # A library with extra types is still fresh; a missing type is not.
    assert _build.library_is_fresh("f32,c64", native)
    _build.marker_path(native).write_text("f32")
    assert not _build.library_is_fresh("f32,c64", native)
    # The same set in another order is the same build.
    _build.marker_path(native).write_text("c64,f32")
    assert _build.library_is_fresh("f32,c64", native)
    # Without force, a narrower build keeps the recorded types (here a
    # fresh superset is reused); force builds exactly the requested set.
    _build.build_library(types="f32", zig=str(fake), force=False, verbose=False)
    assert _build.record_types(_build.marker_path(native)) == {"f32", "c64"}
    _build.build_library(types="f64", zig=str(fake), force=False, verbose=False)
    assert _build.record_types(_build.marker_path(native)) == {"f32", "c64", "f64"}
    _build.build_library(types="f64", zig=str(fake), force=True, verbose=False)
    assert _build.record_types(_build.marker_path(native)) == {"f64"}


def test_native_dir_is_not_searched_in_ancestors(tmp_path, monkeypatch):
    import importlib.util
    import shutil

    from jabr import _build

    def plant(native):
        for rel in ("build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig"):
            (native / rel).parent.mkdir(parents=True, exist_ok=True)
            (native / rel).write_text("// planted\n")

    def find_from(pkg):
        pkg.mkdir(parents=True)
        shutil.copy(_build.__file__, pkg / "_build.py")
        spec = importlib.util.spec_from_file_location("_jabr_copy", pkg / "_build.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.find_native_dir()

    monkeypatch.delenv("JABR_NATIVE_DIR", raising=False)
    # A planted native/ tree in an ancestor of a checkout or an install (e.g.
    # /tmp/native for a package under /tmp) is never picked up.
    plant(tmp_path / "native")
    assert find_from(tmp_path / "repo" / "python" / "jabr") is None
    assert find_from(tmp_path / "site-packages" / "jabr") is None
    # Only repo/native next to repo/python/jabr, exactly.
    plant(tmp_path / "repo" / "native")
    assert find_from(tmp_path / "repo2" / "python" / "jabr") is None
    shutil.rmtree(tmp_path / "repo" / "python")
    if sys.platform.startswith("win"):
        # No owner/ACL check on Windows: discovery needs JABR_NATIVE_DIR.
        with pytest.raises(RuntimeError, match="JABR_NATIVE_DIR"):
            find_from(tmp_path / "repo" / "python" / "jabr")
        return
    assert (
        find_from(tmp_path / "repo" / "python" / "jabr")
        == (tmp_path / "repo" / "native").resolve()
    )


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX permissions")
def test_native_dir_trust_check(tmp_path, monkeypatch):
    import importlib.util
    import shutil

    from jabr import _build

    try:
        _build.require_trusted(tmp_path)
    except RuntimeError as exc:
        pytest.skip(f"the temporary directory is not trusted itself: {exc}")

    def plant(native):
        for rel in ("build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig"):
            (native / rel).parent.mkdir(parents=True, exist_ok=True)
            (native / rel).write_text("// planted\n")

    def load(repo):
        pkg = repo / "python" / "jabr"
        pkg.mkdir(parents=True)
        shutil.copy(_build.__file__, pkg / "_build.py")
        spec = importlib.util.spec_from_file_location("_jabr_copy", pkg / "_build.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def find_from(repo):
        return load(repo).find_native_dir()

    monkeypatch.delenv("JABR_NATIVE_DIR", raising=False)
    # A sibling native/ tree other users can write to is an error, never
    # skipped for another tree.
    bad = tmp_path / "world"
    plant(bad / "native")
    os.chmod(bad / "native", 0o777)
    mod = load(bad)
    with pytest.raises(RuntimeError, match="other users can write to") as err:
        mod.find_native_dir()
    assert "JABR_NATIVE_DIR" in str(err.value) and "JABR_LIB" in str(err.value)
    # An explicit JABR_NATIVE_DIR is used as given.
    monkeypatch.setenv("JABR_NATIVE_DIR", str(bad / "native"))
    assert mod.find_native_dir() == bad / "native"
    monkeypatch.delenv("JABR_NATIVE_DIR")

    # A sticky, world-writable direct parent (such as /tmp/native) is not
    # enough: only directories further up may be sticky.
    sticky = tmp_path / "sticky"
    plant(sticky / "native")
    os.chmod(sticky, 0o1777)
    with pytest.raises(RuntimeError, match="other users can write to"):
        find_from(sticky)
    # ... but a sticky ancestor above the parent is fine.
    plant(sticky / "repo" / "native")
    assert find_from(sticky / "repo") == (sticky / "repo" / "native").resolve()

    # A trusted tree is accepted and resolved, also through a symlink.
    real = tmp_path / "real-native"
    plant(real)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "native").symlink_to(real, target_is_directory=True)
    found = find_from(linked)
    assert found == real.resolve()
    assert not found.is_symlink()

    # The wheel build hook applies the same check to the native/ tree next to
    # python/, but not to the one inside the project it builds.
    pytest.importorskip("setuptools")
    hook = Path(__file__).resolve().parents[1] / "_jabr_build.py"
    spec = importlib.util.spec_from_file_location("_jabr_hook_copy", hook)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (bad / "python").mkdir(exist_ok=True)
    with pytest.raises(RuntimeError, match="other users can write to"):
        mod._native_dir(bad / "python")
    assert mod._native_dir(linked / "python") == real.resolve()
    assert mod._native_dir(bad) == bad / "native"


def test_optional_wide_dtypes():
    ld = np.dtype(np.longdouble)
    if ld.itemsize > 8 and jabr.has_type(np.longdouble):
        A = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=ld)
        b = np.array([1.0, 2.0], dtype=ld)
        C = jabr.matmul(A, A)
        assert C.dtype == ld
        assert np.allclose(C.astype(np.float64), [[17.0, 7.0], [7.0, 10.0]])
        x = jabr.solve(A, b)
        assert x.dtype == ld
        assert np.allclose((A @ x).astype(np.float64), b.astype(np.float64))
        F = jabr.CholeskyFactor(A)
        assert np.allclose(F.reconstruct().astype(np.float64), A.astype(np.float64))
        cl = np.dtype(np.clongdouble)
        if cl != np.dtype(np.complex128) and jabr.has_type(cl):
            H = np.array([[2.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]], dtype=cl)
            bc = np.array([1.0 + 2.0j, 3.0 - 1.0j], dtype=cl)
            assert np.allclose(
                jabr.matmul(H, H).astype(np.complex128),
                H.astype(np.complex128) @ H.astype(np.complex128),
            )
            FH = jabr.CholeskyFactor(H)
            assert np.allclose(
                FH.reconstruct().astype(np.complex128), H.astype(np.complex128)
            )
            xc = FH.solve(bc)
            assert np.allclose((H @ xc).astype(np.complex128), bc.astype(np.complex128))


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

    # Structured Hermitian views and packed Hermitian storage.
    hv = jabr.Hermitian(h, uplo="U")
    bp = b.copy()
    assert np.allclose(hv @ bp, h @ bp)
    assert np.allclose(bp @ hv, bp @ h)
    assert np.allclose(jabr.CholeskyFactor(hv).reconstruct(), h, atol=1e-10)
    assert np.allclose(jabr.solve(hv, bp), np.linalg.solve(h, bp))
    ph = jabr.PackedHermitian(h, uplo="U")
    assert np.allclose(ph.to_numpy(), h)
    assert np.allclose(ph @ bp, h @ bp)
    assert np.allclose(bp @ ph, bp @ h)
    assert np.allclose(jabr.CholeskyFactor(ph).reconstruct(), h, atol=1e-10)

    tc = np.triu(a) + 4.0 * np.eye(4)
    tv = jabr.UpperTriangular(tc)
    for v in (tv, tv.T, tv.H, tv.conj()):
        dense = v.to_numpy()
        assert np.allclose(v @ b, dense @ b)
        assert np.allclose(b @ v, b @ dense)
        assert np.allclose(jabr.solve(v, dense @ b), b, atol=1e-10)
    pt = jabr.PackedTriangular(tc, n=4, uplo="U")
    assert np.allclose(pt.H.to_numpy(), tc.conj().T)
    assert np.allclose(jabr.solve(pt.H, tc.conj().T @ b), b, atol=1e-10)

    # Transposed complex factor solves.
    for F in (
        jabr.CholeskyFactor(h),
        jabr.LUFactor(a),
        jabr.QRFactor(a),
        jabr.LQFactor(a),
        jabr.LDLTFactor(h),
    ):
        Ad = F.reconstruct()
        x = F.solve(b, trans="C")
        assert np.allclose(Ad.conj().T @ x, b, atol=1e-10)
        x = F.solve(b, trans="T")
        assert np.allclose(Ad.T @ x, b, atol=1e-10)
        out = np.zeros_like(b)
        assert F.ldiv(b, out=out) is out
        assert np.allclose(Ad @ out, b, atol=1e-10)

    # In-place left/right solves and Julia-style API with complex data.
    x = b.copy()
    assert np.allclose(jabr.ldiv(a, x), np.linalg.solve(a, b))
    x = b.copy()
    X = np.tile(b, (2, 1))
    X0 = X.copy()
    assert np.allclose(jabr.rdiv(X, a), X0 @ np.linalg.inv(a))
    LA = jabr.LinearAlgebra
    M = LA.Matrix(a)
    assert np.allclose(M * bp, a @ bp)
    assert np.allclose(LA.dot(bp, b), np.vdot(bp, b))
    logabs, sign = jabr.logabsdet(h)
    assert np.isclose(logabs, np.log(np.abs(np.linalg.det(h))))
    assert np.allclose(sign, np.linalg.det(h) / np.abs(np.linalg.det(h)))


def test_eigen_and_svd_numpy_style():
    rng_local = np.random.default_rng(21)
    A = rng_local.normal(size=(5, 5))
    S = A + A.T
    w, V = jabr.eigh(S)
    assert np.allclose(w, np.linalg.eigvalsh(S))
    assert np.allclose(S @ V, V * w)
    assert np.allclose(V.T @ V, np.eye(5))
    assert np.allclose(jabr.eigvalsh(S), np.linalg.eigvalsh(S))
    w, V = jabr.eig(A)
    assert w.dtype == np.complex128 and V.dtype == np.complex128
    assert np.allclose(A @ V, V * w)
    assert np.allclose(
        np.sort_complex(jabr.eigvals(A)), np.sort_complex(np.linalg.eigvals(A))
    )
    B = rng_local.normal(size=(6, 4))
    U, s, Vh = jabr.svd(B)
    assert U.shape == (6, 6) and Vh.shape == (4, 4)
    assert np.allclose(U[:, :4] * s @ Vh, B)
    assert np.allclose(U.T @ U, np.eye(6))
    U, s, Vh = jabr.svd(B, full_matrices=False)
    assert U.shape == (6, 4) and Vh.shape == (4, 4)
    assert np.allclose((U * s) @ Vh, B)
    assert np.allclose(
        jabr.svd(B, compute_uv=False), np.linalg.svd(B, compute_uv=False)
    )
    assert np.allclose(jabr.svdvals(B.T), np.linalg.svd(B, compute_uv=False))
    assert np.isclose(jabr.cond(A), np.linalg.cond(A))
    assert jabr.matrix_rank(B) == 4
    assert np.allclose(jabr.pinv(B), np.linalg.pinv(B))
    stack = np.stack([B, 2 * B])
    assert np.allclose(
        jabr.norm(stack, 2, axis=(1, 2)), np.linalg.norm(stack, 2, axis=(1, 2))
    )
    # Empty inputs.
    assert jabr.eigh(np.zeros((0, 0)))[0].shape == (0,)
    assert jabr.eigvals(np.zeros((0, 0))).shape == (0,)
    assert jabr.svd(np.zeros((0, 3)))[0].shape == (0, 0)


def test_eigen_and_svd_types_and_errors():
    rng_local = np.random.default_rng(22)
    A = rng_local.normal(size=(4, 4))
    S = A + A.T
    assert jabr.eig(A.astype(np.float32))[0].dtype == np.complex64
    assert jabr.eigh(S.astype(np.float32))[0].dtype == np.float32
    assert jabr.eigvalsh(S.astype(np.float16)).dtype == np.float16
    assert jabr.svdvals(A.astype(np.float16)).dtype == np.float16
    # NumPy has no complex float16, so general float16 eigen is an error.
    with pytest.raises(TypeError):
        jabr.eig(A.astype(np.float16))
    with pytest.raises(jabr.DimensionMismatch):
        jabr.eig(rng_local.normal(size=(3, 4)))
    with pytest.raises(TypeError):
        jabr.LinearAlgebra.eigen(S, hermitian=1)
    assert issubclass(jabr.ConvergenceError, jabr.LinAlgError)
    if has_complex64():
        C = random_matrix(4, 4, np.complex128)
        H = C + C.conj().T
        assert np.allclose(jabr.eigvalsh(H), np.linalg.eigvalsh(H))
        w, V = jabr.eig(C)
        assert np.allclose(C @ V, V * w)
        assert np.allclose(jabr.svdvals(C), np.linalg.svd(C, compute_uv=False))


def test_eigen_numpy_parity_details():
    rng_local = np.random.default_rng(23)
    # Real input gives complex outputs even for a real spectrum (NumPy >= 2.6).
    D = np.array([[2.0, 1.0], [0.0, 3.0]])
    w, V = jabr.eig(D)
    assert w.dtype == V.dtype == np.complex128
    assert jabr.eigvals(D).dtype == np.complex128
    assert np.allclose(D @ V, V * w)
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert jabr.eig(R)[0].dtype == np.complex128
    # Exact conjugate pairs, identical between eig and eigvals.
    for _ in range(5):
        A = rng_local.normal(size=(9, 9))
        w = np.asarray(jabr.eig(A)[0])
        assert np.array_equal(w, np.asarray(jabr.eigvals(A)))
        cplx = w[w.imag != 0]
        assert np.array_equal(cplx[0::2], np.conj(cplx[1::2]))
    # Stacked input is decomposed per matrix.
    stack = rng_local.normal(size=(2, 3, 4, 4))
    sym = stack + np.swapaxes(stack, -1, -2)
    w, V = jabr.eigh(sym)
    assert w.shape == (2, 3, 4) and V.shape == (2, 3, 4, 4)
    assert np.allclose(w, np.linalg.eigvalsh(sym))
    assert jabr.eigvalsh(sym).shape == (2, 3, 4)
    U, s, Vh = jabr.svd(stack)
    assert np.allclose(s, np.linalg.svd(stack, compute_uv=False))
    assert np.allclose(U @ (s[..., None] * Vh), stack)
    assert np.allclose(jabr.svdvals(stack), np.linalg.svd(stack, compute_uv=False))
    assert np.allclose(jabr.pinv(stack), np.linalg.pinv(stack))
    assert np.allclose(jabr.cond(stack), np.linalg.cond(stack))
    w = jabr.eigvals(stack)
    assert w.shape == (2, 3, 4)
    nested = [[[2.0, 0.0], [0.0, 3.0]], [[1.0, 1.0], [0.0, 1.0]]]
    assert np.allclose(jabr.eigvals(nested), np.linalg.eigvals(nested))
    assert np.allclose(jabr.pinv(nested), np.linalg.pinv(nested))
    assert np.allclose(jabr.cond(nested), np.linalg.cond(nested))
    assert jabr.pinv(np.zeros((0, 3, 2))).shape == (0, 2, 3)
    # Per-matrix tolerances broadcast against the stack.
    eyes = np.stack([np.eye(3), np.eye(3)])
    assert list(jabr.matrix_rank(eyes, tol=np.array([0.5, 2.0]))) == [3, 0]
    with pytest.raises(ValueError):
        jabr.matrix_rank(np.eye(2), tol=np.nan)
    with pytest.raises(ValueError):
        jabr.pinv(np.eye(2), rcond=np.nan)
    # Empty matrices follow NumPy 2: the largest singular value (a max)
    # starts at 0, the smallest (a min) has no identity.
    assert jabr.norm(np.zeros((0, 3)), 2) == 0
    with pytest.raises(ValueError):
        jabr.norm(np.zeros((0, 3)), -2)
    assert jabr.norm(np.zeros((0, 3)), "nuc") == 0
    # Exact scaling: huge diagonal entries come back exactly.
    d16 = np.diag(np.array([60000.0, 30000.0], dtype=np.float16))
    assert list(jabr.eigvalsh(d16)) == [30000, 60000]
    assert list(jabr.svdvals(np.diag([3e38, 1e38]).astype(np.float32))) == [
        np.float32(3e38),
        np.float32(1e38),
    ]


def test_eigen_and_svd_julia_style():
    LA = jabr.LinearAlgebra
    rng_local = np.random.default_rng(23)
    A = rng_local.normal(size=(4, 4))
    S = A + A.T
    F = LA.eigen(LA.Symmetric(S))
    assert isinstance(F, jabr.EigenFactor) and F.hermitian
    assert np.allclose(F.values, np.linalg.eigvalsh(S))
    assert np.allclose(F.reconstruct(), S)
    values, vectors = F
    assert np.allclose(S @ vectors, vectors * values)
    # A plain matrix uses the general solver unless hermitian=True.
    G = LA.eigen(S)
    assert not G.hermitian and G.values.dtype == np.complex128
    assert LA.eigen(S, hermitian=True).hermitian
    assert np.allclose(LA.eigen(A).reconstruct(), A)
    assert np.allclose(LA.eigvals(LA.Symmetric(S)), np.linalg.eigvalsh(S))
    # A complex Symmetric (non-Hermitian) view cannot use the Hermitian solver.
    Cs = A + 1j * rng_local.normal(size=(4, 4))
    Cs = Cs + Cs.T
    CV = LA.Symmetric(Cs)
    assert not LA.eigen(CV).hermitian
    assert np.allclose(LA.eigen(CV).reconstruct(), Cs)
    with pytest.raises(ValueError, match="non-Hermitian"):
        LA.eigen(CV, hermitian=True)
    with pytest.raises(ValueError, match="non-Hermitian"):
        jabr.eigh(CV)
    for uplo in ("U", "L"):
        P = jabr.PackedSymmetric(S, uplo=uplo)
        assert np.allclose(LA.eigvals(P), np.linalg.eigvalsh(S))
    with pytest.raises(ValueError):
        jabr.EigenFactor(S, hermitian=True, vectors=False).vectors
    B = rng_local.normal(size=(5, 3))
    F = LA.svd(B)
    assert isinstance(F, jabr.SVDFactor) and not F.full
    assert F.U.shape == (5, 3) and F.Vt.shape == (3, 3)
    assert np.allclose(F.reconstruct(), B)
    assert np.allclose(F.V, F.Vt.conj().T)
    U, s, Vt = F
    assert np.allclose((U * s) @ Vt, B)
    assert LA.svd(B, full=True).U.shape == (5, 5)
    assert np.allclose(LA.svdvals(B), np.linalg.svd(B, compute_uv=False))


def test_singular_det_and_real_conjugate_qr_solve():
    S = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert jabr.det(S) == 0
    sign, logabs = jabr.slogdet(S)
    assert sign == 0 and logabs == -np.inf
    # trans="J" on a real tall QR factor is the least-squares solve.
    rng = np.random.default_rng(0)
    A = rng.standard_normal((4, 2))
    b = rng.standard_normal(4)
    F = jabr.factorizations.QRFactor(A)
    x = F.solve(b, trans="J")
    assert x.shape == (2,)
    np.testing.assert_allclose(x, F.solve(b))


def test_slogdet_does_not_overflow_or_underflow():
    for scale in (1e-3, 10.0):
        a = scale * np.eye(400)
        sign, logabs = jabr.linalg.slogdet(a)
        assert sign == 1.0
        assert np.isclose(logabs, 400 * np.log(scale))
    a = np.diag(np.r_[-10.0, np.full(399, 10.0)])
    sign, logabs = jabr.linalg.slogdet(a)
    assert sign == -1.0 and np.isclose(logabs, 400 * np.log(10.0))


def test_complex_singular_logdet_is_complex():
    out = jabr.linalg.logdet(np.zeros((2, 2), dtype=complex))
    assert np.iscomplexobj(out) and np.real(out) == -np.inf


def test_slogdet_infinite_pivot_keeps_sign():
    sign, logabs = jabr.slogdet(np.array([[-np.inf, 0.0], [0.0, 1.0]]))
    assert sign == -1.0 and logabs == np.inf
    sign, logabs = jabr.slogdet(np.array([[complex(np.inf, np.inf), 0], [0, 1]]))
    assert np.isclose(sign, (1 + 1j) / np.sqrt(2)) and logabs == np.inf


def test_slogdet_nan_pivot_wins_over_zero_pivot():
    sign, logabs = jabr.slogdet(np.array([[0.0, 1.0], [0.0, np.nan]]))
    assert np.isnan(sign) and np.isnan(logabs)


def test_slogdet_complex64_large_modulus_does_not_overflow():
    sign, logabs = jabr.slogdet(np.array([[3e38 + 3e38j]], dtype=np.complex64))
    assert np.isclose(sign, (1 + 1j) / np.sqrt(2)) and np.isclose(logabs, 88.94342)


def test_gemm_packed_record_field_strides():
    rec = np.zeros(4, dtype=[("i", "i4"), ("v", "f8", (3,))])
    rec["v"] = np.arange(12.0).reshape(4, 3)
    out = np.zeros(4, dtype=[("i", "i4"), ("v", "f8", (4,))])
    out["i"] = 7
    # Packed record fields are misaligned for float64 and their strides are
    # not whole elements: libjabr cannot read them in place, so this raises
    # instead of computing through hidden copies.
    with pytest.raises(jabr.InvalidArgument, match="aligned|cannot\\s+describe"):
        jabr.blas.gemm(rec["v"], rec["v"].T, out=out["v"])
    assert (out["i"] == 7).all() and not out["v"].any()


def test_gemm_rejects_lossy_out_when_beta_reads_it():
    c = np.full((2, 2), 1 + 1j)
    with pytest.raises(jabr.InvalidArgument, match="dtype complex128"):
        jabr.blas.gemm(np.eye(2), np.eye(2), beta=1, out=c)
    # out must have exactly the result dtype, even when fully overwritten.
    with pytest.raises(jabr.InvalidArgument, match="dtype complex128"):
        jabr.blas.gemm(np.eye(2), 2 * np.eye(2), out=c)
    assert np.all(c == 1 + 1j)
    jabr.blas.gemm(np.eye(2), 2 * np.eye(2), out=c, dtype=np.complex128)
    assert np.allclose(c, 2 * np.eye(2))


def test_gemm_rejects_real_out_for_complex_result_before_running():
    a = np.ones((2, 2), dtype=complex)
    c = np.full((2, 2), 7.0)
    with pytest.raises(jabr.InvalidArgument):
        jabr.blas.gemm(a, a, out=c)
    assert np.all(c == 7.0)


def test_slogdet_zero_and_infinite_pivot_is_nan():
    sign, logabs = jabr.slogdet(np.array([[np.inf, 0.0], [0.0, 0.0]]))
    assert np.isnan(sign) and np.isnan(logabs)


def test_slogdet_zero_and_overflowing_complex_pivot_is_nan():
    # |1.5e308 + 1.5e308j| overflows to Inf although both parts are finite.
    a = np.array([[1.5e308 + 1.5e308j, 0], [0, 0]], dtype=np.complex128)
    sign, logabs = jabr.slogdet(a)
    assert np.isnan(sign) and np.isnan(logabs)


def test_slogdet_overflowing_complex_pivot_keeps_direction():
    # The modulus overflows, but the sign is still (1+1j)/sqrt(2).
    a = np.array([[1.5e308 + 1.5e308j]], dtype=np.complex128)
    sign, logabs = jabr.slogdet(a)
    assert np.isclose(sign, (1 + 1j) / np.sqrt(2))
    assert np.isinf(logabs) and logabs > 0


def test_packed_conj_and_adjoint():
    from jabr.structured import PackedHermitian, PackedSymmetric

    P = PackedSymmetric(np.array([1 + 1j, 2 + 3j, 4 - 1j]), 2)
    dense = np.asarray(P)
    assert np.allclose(np.asarray(P.H), dense.conj().T)
    assert np.allclose(np.asarray(P.conj()), dense.conj())
    Q = PackedHermitian(np.array([1, 2 + 3j, 4 + 0j]), 2)
    assert np.allclose(np.asarray(Q.conj()), np.asarray(Q).conj())
    assert np.allclose(np.asarray(Q.H), np.asarray(Q))
    assert np.allclose(np.asarray(Q.T), np.asarray(Q).T)


def test_dense_symmetric_hermitian_conj():
    A = np.array([[1 + 1j, 2 + 3j], [5, 4 - 1j]])
    S = jabr.Symmetric(A)
    assert isinstance(S.conj(), jabr.Symmetric)
    assert np.allclose(np.asarray(S.conj()), np.asarray(S).conj())
    assert np.allclose(np.asarray(S.H), np.asarray(S).conj().T)
    H = jabr.Hermitian(A)
    assert isinstance(H.T, jabr.Hermitian)
    assert np.allclose(np.asarray(H.conj()), np.asarray(H).conj())
    assert np.allclose(np.asarray(H.T), np.asarray(H).T)
    R = jabr.Symmetric(np.eye(2))
    assert R.conj() is R


def test_lu_solve_rejects_bad_pivots():
    A = np.array([[4.0, 1, 2], [1, 3, 0], [2, 0, 5]])
    b = np.array([1.0, 2, 3])
    lu, piv = jabr.lu_factor(A)
    assert np.allclose(jabr.lu_solve((lu, piv), b), np.linalg.solve(A, b))
    assert np.allclose(jabr.lu_solve((lu, piv), b, trans="T"), np.linalg.solve(A.T, b))
    for bad in ([-1, 1, 2], [0, 1, 3], [1, 0, 2]):
        with pytest.raises(jabr.InvalidArgument):
            jabr.lu_solve((lu, np.array(bad)), b)
    with pytest.raises(jabr.DimensionMismatch):
        jabr.lu_solve((lu, piv[:2]), b)
    with pytest.raises(TypeError):
        jabr.lu_solve((lu, piv.astype(float)), b)
    with pytest.raises(jabr.InvalidArgument):
        jabr.lu_solve((lu, piv), b, trans="X")


def test_lu_solve_empty_and_packed_n():
    from jabr.structured import PackedSymmetric

    x = jabr.lu_solve((np.zeros((0, 0)), []), np.zeros(0))
    assert np.asarray(x).shape == (0,)
    with pytest.raises(TypeError):
        PackedSymmetric(np.arange(6.0), n=2.9)
    assert PackedSymmetric(np.arange(6.0), n=np.int64(3)).n == 3
    with pytest.raises(TypeError):
        PackedSymmetric(np.eye(2), n=2.5)


def test_trmm_out_overlapping_input_view():
    rng = np.random.default_rng(0)
    a = np.triu(rng.standard_normal((3, 3))) + 3 * np.eye(3)
    x = rng.standard_normal((3, 3))
    ref = a @ x
    # A partially overlapping out would need a hidden temporary: an error.
    y = x.copy()
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        jabr.blas.trmm(a, y, uplo="U", out=y.T)
    assert np.array_equal(y, x)
    big = np.zeros((4, 3))
    big[:3] = x
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        jabr.blas.trmm(a, big[:3], uplo="U", out=big[1:4])
    # out=x computes in place (no copy); a transposed out is a valid layout.
    y = x.copy()
    assert jabr.blas.trmm(a, y, uplo="U", out=y) is y
    assert np.allclose(y, ref)
    z = np.zeros((3, 3)).T
    jabr.blas.trmm(a, x, uplo="U", out=z)
    assert np.allclose(z, ref)


def test_isposdef_complex_symmetric_with_real_values():
    from jabr.linearalgebra import isposdef
    from jabr.structured import PackedSymmetric, Symmetric

    assert isposdef(Symmetric(np.eye(3, dtype=complex)))
    assert isposdef(PackedSymmetric(np.eye(3, dtype=complex)))
    assert not isposdef(Symmetric(np.array([[2, 1j], [1j, 3]])))


# ---------------------------------------------------------------------------
# Sparse direct factorizations
# ---------------------------------------------------------------------------


def _sparse_csc_inputs(a, *, include_scipy=True):
    """Return sparse input objects for ``a`` (SciPy when installed + built-in)."""
    rows, cols = a.shape
    rowval = []
    values = []
    colptr = [0]
    for j in range(cols):
        for i in range(rows):
            value = a[i, j]
            if value != 0:
                rowval.append(i)
                values.append(value)
        colptr.append(len(rowval))
    builtin = jabr.SparseCSC(
        np.asarray(values, dtype=a.dtype),
        np.asarray(rowval, dtype=np.intp),
        np.asarray(colptr, dtype=np.intp),
        (rows, cols),
    )
    out = [builtin]
    if include_scipy:
        try:
            import scipy.sparse as sp
        except ImportError:
            sp = None
        if sp is not None:
            zero_copy = sp.csc_matrix(a)
            zero_copy.indices = zero_copy.indices.astype(np.intp)
            zero_copy.indptr = zero_copy.indptr.astype(np.intp)
            out.extend(
                [
                    zero_copy,
                    jabr.as_sparse_csc(sp.csc_matrix(a)),
                    jabr.as_sparse_csc(sp.csr_matrix(a)),
                ]
            )
    return out


def test_sparse_cholesky_and_ldlt():
    A = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
    b = np.array([1.0, -2.0, 3.5])
    # Sparse solves take contiguous columns: 2-D right-hand sides are
    # column-major.
    B = np.asfortranarray(np.column_stack([b, np.array([2.0, 0.5, -1.0])]))
    for source in _sparse_csc_inputs(A):
        F = jabr.SparseCholeskyFactor(source)
        assert isinstance(F, jabr.SparseCholeskyFactor)
        assert isinstance(F, jabr.factorizations.SparseCholeskyFactor)
        assert F.dtype == np.dtype(np.float64)
        assert F.shape == (3, 3)
        assert F.info == 0 and F.issuccess()
        x = F.solve(b)
        assert np.linalg.norm(A @ x - b) < 1e-10
        x_repeat = F.solve(b)
        assert np.allclose(x, x_repeat)
        X = F.solve(B)
        assert X.shape == (3, 2)
        assert np.linalg.norm(A @ X - B) < 1e-10
        v = b.copy()
        assert F.ldiv(v) is v
        assert np.linalg.norm(A @ v - b) < 1e-10
        out = np.empty_like(b)
        assert F.ldiv(b, out=out) is out
        assert np.linalg.norm(A @ out - b) < 1e-10
        F.close()
        assert F.closed
        F.close()
        with pytest.raises(jabr.InvalidArgument):
            F.solve(b)
        with pytest.raises(jabr.InvalidArgument):
            F.ldiv(b.copy())

        FL = jabr.SparseLDLTFactor(source)
        assert isinstance(FL, jabr.factorizations.SparseLDLTFactor)
        assert FL.dtype == np.dtype(np.float64)
        assert FL.shape == (3, 3)
        assert FL.info == 0 and FL.issuccess()
        assert np.linalg.norm(A @ FL.solve(b) - b) < 1e-10
        assert np.allclose(FL.solve(b), FL.solve(b))
        XL = FL.solve(B)
        assert np.linalg.norm(A @ XL - B) < 1e-10
        FL.close()

    # Lower-triangle-only input equals full input; upper-only is rejected.
    L = np.tril(A)
    with jabr.SparseCholeskyFactor(jabr.as_sparse_csc(L)) as F:
        assert np.linalg.norm(A @ F.solve(b) - b) < 1e-10
    with jabr.SparseLDLTFactor(jabr.as_sparse_csc(L)) as F:
        assert np.linalg.norm(A @ F.solve(b) - b) < 1e-10
    with pytest.raises(jabr.InvalidArgument):
        jabr.SparseCholeskyFactor(jabr.as_sparse_csc(np.triu(A)))
    # Indefinite: checked Cholesky fails, unchecked reports info, LDLT solves.
    S = np.array([[4.0, 1.0, 0.0], [1.0, -3.0, 1.0], [0.0, 1.0, 2.0]])
    with pytest.raises(jabr.PosDefError):
        jabr.SparseCholeskyFactor(jabr.as_sparse_csc(S))
    with jabr.SparseCholeskyFactor(jabr.as_sparse_csc(S), check=False) as F:
        assert F.info == 2 and not F.issuccess()
    with jabr.SparseLDLTFactor(jabr.as_sparse_csc(S)) as F:
        assert np.linalg.norm(S @ F.solve(b) - b) < 1e-10

    # check/dtype/workspace/threads keywords and context-manager cleanup.
    ws = jabr.Workspace(np.float64, max_threads=1)
    with jabr.SparseCholeskyFactor(
        jabr.as_sparse_csc(A), check=True, dtype="f64", workspace=ws, threads=1
    ) as F:
        assert np.linalg.norm(A @ F.solve(b) - b) < 1e-10
    assert F.closed
    ws.close()


def test_sparse_lu_and_qr():
    M = np.array([[4.0, 1.0, 2.0], [0.0, 3.0, 1.0], [2.0, 1.0, 5.0]])
    b = np.array([1.0, -2.0, 3.5])
    B = np.asfortranarray(np.column_stack([b, np.array([0.0, 1.0, -1.0])]))
    for source in _sparse_csc_inputs(M):
        F = jabr.SparseLUFactor(source)
        assert isinstance(F, jabr.factorizations.SparseLUFactor)
        assert F.dtype == np.dtype(np.float64)
        assert F.shape == (3, 3)
        assert F.info == 0 and F.issuccess()
        x = F.solve(b)
        assert np.linalg.norm(M @ x - b) < 1e-10
        assert np.allclose(F.solve(b), x)
        X = F.solve(B)
        assert np.linalg.norm(M @ X - B) < 1e-10
        v = b.copy()
        assert F.ldiv(v) is v
        assert np.linalg.norm(M @ v - b) < 1e-10
        with F:
            assert not F.closed
        assert F.closed
        with pytest.raises(jabr.InvalidArgument):
            F.solve(b)

    Q = np.array(
        [
            [1.0, 2.0, 0.0],
            [3.0, 4.0, 1.0],
            [5.0, 6.0, 0.0],
            [7.0, 8.0, 1.0],
            [9.0, 10.0, 0.0],
        ]
    )
    bq = np.array([1.0, -2.0, 3.0, 0.5, -1.0])
    Bq = np.asfortranarray(np.column_stack([bq, np.array([0.0, 1.0, -1.0, 2.0, 0.5])]))
    for source in _sparse_csc_inputs(Q):
        F = jabr.SparseQRFactor(source)
        assert isinstance(F, jabr.factorizations.SparseQRFactor)
        assert F.shape == (5, 3)
        assert F.info == 0 and F.issuccess()
        x = F.solve(bq)
        assert x.shape == (3,)
        assert np.linalg.norm(Q.T @ (Q @ x - bq)) < 1e-10
        assert np.allclose(x, np.linalg.lstsq(Q, bq, rcond=None)[0], atol=1e-10)
        assert np.allclose(F.solve(bq), x)
        X = F.solve(Bq)
        assert X.shape == (3, 2)
        assert np.linalg.norm(Q.T @ (Q @ X - Bq)) < 1e-10
        # The least-squares solution is shorter than b, so solving in place
        # would need a temporary: an error pointing at out=/solve().
        v = bq.copy()
        with pytest.raises(jabr.InvalidArgument, match="out="):
            F.ldiv(v)
        assert np.array_equal(v, bq)
        out = np.zeros_like(bq)
        assert F.ldiv(bq, out=out) is out
        assert np.linalg.norm(Q.T @ (Q @ out[:3] - bq)) < 1e-10
        F.close()

    # Invalid input and invalid factor construction.
    with pytest.raises(jabr.DimensionMismatch):
        jabr.SparseCholeskyFactor(jabr.as_sparse_csc(np.ones((2, 3))))
    with pytest.raises(jabr.DimensionMismatch):
        jabr.SparseLUFactor(jabr.as_sparse_csc(np.ones((3, 2))))
    with pytest.raises(jabr.DimensionMismatch):
        jabr.SparseQRFactor(jabr.as_sparse_csc(np.ones((2, 3))))
    with pytest.raises(jabr.PosDefError):
        jabr.SparseCholeskyFactor(
            jabr.as_sparse_csc(np.array([[1.0, 2.0], [2.0, 1.0]]))
        )
    with pytest.raises(jabr.SingularError):
        jabr.SparseLUFactor(jabr.as_sparse_csc(np.array([[1.0, 2.0], [2.0, 4.0]])))
    with pytest.raises((ValueError, TypeError, jabr.InvalidArgument)):
        jabr.SparseCSC(
            np.array([1.0, 2.0]),
            np.array([0, 2], dtype=np.intp),
            np.array([0, 1, 2], dtype=np.intp),
            (2, 2),
        )
    F = jabr.SparseLUFactor(jabr.as_sparse_csc(M))
    with pytest.raises(ValueError):
        F.solve(np.ones(2))
    with pytest.raises(NotImplementedError):
        F.solve(b, trans="T")
    F.close()


def test_sparse_rhs_layouts_threads_and_lifetime():
    import gc
    import threading

    M = np.array([[4.0, 1.0, 2.0], [0.0, 3.0, 1.0], [2.0, 1.0, 5.0]])
    rng = np.random.default_rng(0)
    W = rng.standard_normal((3, 6))
    F = jabr.SparseLUFactor(jabr.as_sparse_csc(M))
    # Fortran-ordered, column-strided and one-column RHS are passed as-is
    # (the sparse solve ABI takes contiguous columns).
    Wf = np.asfortranarray(W)
    for rhs in (Wf, Wf[:, ::2], Wf[:, :1], Wf[:, 3]):
        assert np.linalg.norm(M @ F.solve(rhs) - rhs) < 1e-10
    assert F.solve(Wf[:, :1]).shape == (3, 1)
    # Row-strided columns would need a copy: an error naming the fix.
    for rhs, hint in ((W, "asfortranarray"), (W[:, 3], "ascontiguousarray")):
        with pytest.raises(jabr.InvalidArgument, match=hint):
            F.solve(rhs)
    assert (
        np.linalg.norm(M @ F.solve(np.ascontiguousarray(W[::-1, 1])) - W[::-1, 1])
        < 1e-10
    )
    target = np.asfortranarray(W.copy())[:, ::2]
    expected = target.copy()
    assert F.ldiv(target) is target
    assert np.linalg.norm(M @ target - expected) < 1e-10

    # Concurrent solves on one factor are serialized and all correct.
    errors = []

    def worker(seed):
        r = np.random.default_rng(seed)
        try:
            for _ in range(200):
                bb = r.standard_normal(3)
                assert np.linalg.norm(M @ F.solve(bb) - bb) < 1e-10
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    F.close()

    # A factor outlives the CSC arrays it was built from.
    S = M @ M.T
    src = jabr.as_sparse_csc(S)
    G = jabr.SparseCholeskyFactor(src)
    del src
    gc.collect()
    bb = np.ones(3)
    assert np.linalg.norm(S @ G.solve(bb) - bb) < 1e-10
    G.close()


def test_sparse_builtin_csc_and_dtypes():
    A = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
    b = np.array([1.0, 2.0, 3.0])
    # SparseCSC wraps exact-typed arrays without copying; non-canonical input
    # is rejected naming canonicalize_csc, which sorts and sums duplicates.
    vals = np.array([4.0, 1.0, 1.0, 4.0, 1.0, 1.0, 4.0])
    rows = np.array([0, 1, 0, 1, 2, 1, 2], dtype=np.intp)
    ptr = np.array([0, 2, 5, 7], dtype=np.intp)
    csc = jabr.SparseCSC(vals, rows, ptr, (3, 3))
    assert csc.data is vals and csc.indices is rows and csc.indptr is ptr
    assert csc.shape == (3, 3) and csc.nnz == 7
    assert np.allclose(csc.toarray(), A)
    assert np.allclose(csc.colptr, csc.indptr)
    assert np.allclose(csc.rowval, csc.indices)
    assert np.allclose(csc.values, csc.data)
    F = jabr.SparseCholeskyFactor(csc, dtype=np.float64)
    assert np.linalg.norm(A @ F.solve(b) - b) < 1e-10
    F.close()
    for bad_rows in ([1, 0, 0, 1, 2, 1, 2], [0, 0, 0, 1, 2, 1, 2]):
        with pytest.raises(jabr.InvalidArgument, match="canonicalize_csc"):
            jabr.SparseCSC(vals, np.array(bad_rows, dtype=np.intp), ptr, (3, 3))
    with pytest.raises(TypeError, match="intp"):
        jabr.SparseCSC(vals, rows.astype(np.int32), ptr, (3, 3))
    with pytest.raises(TypeError, match="NumPy array"):
        jabr.SparseCSC(list(vals), rows, ptr, (3, 3))
    with pytest.raises(TypeError, match="as_sparse_csc"):
        jabr.SparseLUFactor(A)
    raw_rows = [1, 0, 0, 2, 1, 0, 1, 2]
    raw_vals = [1.0, 3.0, 1.0, 1.0, 4.0, 1.0, 1.0, 4.0]
    canon = jabr.canonicalize_csc(raw_vals, raw_rows, [0, 3, 6, 8], (3, 3))
    assert raw_rows[0] == 1 and canon.nnz == 7
    assert np.array_equal(canon.rowval, [0, 1, 0, 1, 2, 1, 2])
    assert np.allclose(canon.toarray(), A)
    with jabr.SparseCholeskyFactor(canon) as Fc:
        assert np.linalg.norm(A @ Fc.solve(b) - b) < 1e-10
    # Integer/boolean duplicates are summed in float64 (no OR, no overflow).
    for vals, total in (([True, True], 2.0), (np.array([100, 100], np.int8), 200.0)):
        summed = jabr.canonicalize_csc(vals, [0, 0], [0, 2], (1, 1))
        assert summed.data.dtype == np.float64 and summed.data[0] == total
    try:
        import scipy.sparse as sp
    except ImportError:
        sp = None
    if sp is not None:
        # Non-canonical SciPy CSC/CSR is rejected (naming the fixes); COO sums.
        raw = (np.array([2.0, 2.0, 5.0]), np.array([0, 0, 1]), np.array([0, 2, 3]))
        for ctor in (sp.csc_matrix, sp.csr_matrix):
            with pytest.raises(jabr.InvalidArgument, match="canonicalize_csc"):
                jabr.as_sparse_csc(ctor(raw, shape=(2, 2)))
            with pytest.raises(TypeError, match="as_sparse_csc"):
                jabr.SparseLUFactor(ctor(raw, shape=(2, 2)))
            with jabr.SparseLUFactor(
                jabr.canonicalize_csc(ctor(raw, shape=(2, 2)))
            ) as Fd:
                assert Fd.shape == (2, 2)
        coo = sp.coo_matrix(
            (np.array([2.0, 2.0, 5.0]), (np.array([0, 0, 1]), np.array([0, 0, 1]))),
            shape=(2, 2),
        )
        with jabr.SparseLUFactor(jabr.as_sparse_csc(coo)) as Fc:
            assert np.allclose(Fc.solve(np.array([4.0, 5.0])), [1.0, 1.0])
    assert np.allclose(jabr.as_sparse_csc(A).toarray(), A)

    if jabr.has_type(np.float32):
        F32 = jabr.SparseCholeskyFactor(jabr.as_sparse_csc(A), dtype=np.float32)
        assert F32.dtype == np.dtype(np.float32)
        x32 = F32.solve(b)
        assert x32.dtype == np.dtype(np.float32)
        assert np.linalg.norm(A @ x32 - b) < 1e-4
        F32.close()

    # Finalizer/cleanup without explicit close does not leak or fail.
    import gc

    for _ in range(4):
        f = jabr.SparseLDLTFactor(jabr.as_sparse_csc(A))
        assert np.allclose(A @ f.solve(b), b)
        del f
        gc.collect()


def test_sparse_empty_and_structural_errors():
    def csc(rows, cols, ptr, idx=(), vals=()):
        return jabr.SparseCSC(
            np.array(vals, dtype=np.float64),
            np.array(idx, dtype=np.intp),
            np.array(ptr, dtype=np.intp),
            (rows, cols),
        )

    kinds = (
        jabr.SparseCholeskyFactor,
        jabr.SparseLDLTFactor,
        jabr.SparseLUFactor,
        jabr.SparseQRFactor,
    )
    for kind in kinds:
        # 0x0: factors, and solves empty vector and 0xk right-hand sides.
        with kind(csc(0, 0, [0])) as F:
            assert F.solve(np.zeros(0)).shape == (0,)
            assert F.solve(np.zeros((0, 3))).shape == (0, 3)
        # nnz == 0 with n > 0 is singular (not positive definite), not a crash.
        err = (
            jabr.PosDefError
            if kind is jabr.SparseCholeskyFactor
            else jabr.SingularError
        )
        with pytest.raises(err):
            kind(csc(2, 2, [0, 0, 0]))
        # A right-hand side with zero columns gives a 2x0 solution.
        with kind(csc(2, 2, [0, 1, 2], [0, 1], [2.0, 3.0])) as F:
            assert F.solve(np.zeros((2, 0))).shape == (2, 0)
    with jabr.SparseQRFactor(csc(3, 0, [0])) as Q:
        assert Q.solve(np.ones(3)).shape == (0,)
    # intp index arrays reach libjabr without a copy.
    from jabr import _capi

    A = csc(2, 2, [0, 1, 2], [0, 1], [2.0, 3.0])
    arg = _capi._SparseArg(A, A.dtype)
    assert np.shares_memory(arg._colptr, A.indptr)
    assert np.shares_memory(arg._rowval, A.indices)
    # NaN/Inf values are rejected by libjabr with InvalidArgument.
    for bad in (np.nan, np.inf, -np.inf):
        for kind in kinds:
            with pytest.raises(jabr.InvalidArgument, match="NaN or Inf"):
                kind(csc(2, 2, [0, 1, 2], [0, 1], [2.0, bad]))
    # Wrong array lengths raise DimensionMismatch (a ValueError subclass).
    with pytest.raises(jabr.DimensionMismatch, match="colptr"):
        csc(2, 2, [0, 1], [0], [1.0])
    with pytest.raises(jabr.DimensionMismatch, match="same length"):
        csc(2, 2, [0, 1, 2], [0, 1], [1.0])
    assert issubclass(jabr.DimensionMismatch, ValueError)


@pytest.mark.skipif(not jabr.has_type(np.complex128), reason="c64 is not built")
def test_sparse_complex_factorizations():
    H = np.array(
        [
            [4.0 + 0.0j, 1.0 - 1.0j, 0.0 + 0.0j],
            [1.0 + 1.0j, 4.0 + 0.0j, 1.0 - 0.5j],
            [0.0 + 0.0j, 1.0 + 0.5j, 4.0 + 0.0j],
        ]
    )
    b = np.array([1.0 + 1.0j, 2.0 - 1.0j, -1.0 + 0.5j])
    for source in _sparse_csc_inputs(H, include_scipy=True):
        F = jabr.SparseCholeskyFactor(source)
        assert F.dtype == np.dtype(np.complex128)
        assert np.linalg.norm(H @ F.solve(b) - b) < 1e-10
        F.close()
        FL = jabr.SparseLDLTFactor(source)
        assert np.linalg.norm(H @ FL.solve(b) - b) < 1e-10
        FL.close()

    G = np.array(
        [
            [2.0 + 1.0j, 1.0, 0.0],
            [1.0j, 3.0 - 1.0j, 1.0],
            [0.0, 1.0 + 2.0j, 4.0],
        ]
    )
    F = jabr.SparseLUFactor(jabr.as_sparse_csc(G))
    assert np.linalg.norm(G @ F.solve(b) - b) < 1e-10
    F.close()
    Q = G.astype(np.complex128)
    Fq = jabr.SparseQRFactor(jabr.as_sparse_csc(Q))
    x = Fq.solve(b)
    assert np.linalg.norm(Q.conj().T @ (Q @ x - b)) < 1e-10
    Fq.close()


def test_zero_copy_layouts_and_errors():
    # Vectors: any nonzero whole-element stride (including negative) is passed
    # to libjabr directly and updated in place.
    y = np.zeros(6)
    jabr.blas.axpy(1.0, np.arange(3.0), y[::-2])
    assert np.array_equal(y, [0.0, 2.0, 0.0, 1.0, 0.0, 0.0])
    # Zero (broadcast) strides, non-native byte order and misaligned vectors
    # raise with the explicit conversion.
    with pytest.raises(jabr.InvalidArgument, match="broadcast"):
        jabr.blas.axpy(1.0, np.broadcast_to(1.0, 3), np.zeros(3))
    with pytest.raises(jabr.InvalidArgument, match="newbyteorder"):
        jabr.dot(np.ones(3).astype(">f8"), np.ones(3))
    raw = np.zeros(3 * 8 + 1, dtype=np.uint8)
    with pytest.raises(jabr.InvalidArgument, match="aligned"):
        jabr.dot(raw[1:].view(np.float64), np.ones(3))
    # Packed storage must be contiguous.
    ap = np.zeros(12)
    with pytest.raises(jabr.InvalidArgument, match="contiguous"):
        jabr.blas.spmv(ap[::2], 3, np.ones(3))
    # vdot flattens without copying, so a non-C-contiguous matrix raises.
    a = np.arange(6.0).reshape(2, 3)
    assert np.isclose(jabr.vdot(a, a), np.vdot(a, a))
    with pytest.raises(jabr.InvalidArgument, match="ascontiguousarray"):
        jabr.vdot(a.T, a.T)
    # The Frobenius norm of a strided matrix reads it in place.
    big = np.arange(36.0).reshape(6, 6)
    assert np.isclose(jabr.norm(big[::2, ::2]), np.linalg.norm(big[::2, ::2]))


def test_out_requires_exact_result_dtype():
    a = np.eye(2)
    for out in (np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2), dtype=complex)):
        with pytest.raises(jabr.InvalidArgument, match="never casts"):
            jabr.mul(out, a, a)
        assert not out.any()
    for out in (np.zeros(2, dtype=np.float32), np.zeros(2).astype(">f8")):
        with pytest.raises(jabr.InvalidArgument, match="never casts"):
            jabr.matmul(a, np.ones(2), out=out)
    with pytest.raises(jabr.InvalidArgument, match="never casts"):
        jabr.outer(np.ones(2), np.ones(2), out=np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(jabr.InvalidArgument, match="never casts"):
        jabr.LUFactor(a).ldiv(np.ones(2), out=np.zeros(2, dtype=np.float32))
    # A matching out is written directly (no temporary).
    c = np.zeros((2, 2))
    assert jabr.mul(c, a, 2 * a) is c
    assert np.array_equal(c, 2 * a)
    v = np.zeros(2)
    assert jabr.matmul(a, np.ones(2), out=v) is v
    assert np.array_equal(v, [1.0, 1.0])


def test_torch_tensors_are_zero_copy_or_rejected():
    torch = pytest.importorskip("torch")
    # CPU tensors are viewed, not copied: in-place updates reach the tensor.
    y = torch.zeros(3, dtype=torch.float64)
    jabr.blas.axpy(2.0, np.ones(3), y)
    assert torch.equal(y, torch.full((3,), 2.0, dtype=torch.float64))
    c = torch.zeros((2, 2), dtype=torch.float64)
    jabr.mul(c, np.eye(2), 3 * np.eye(2))
    assert torch.equal(c, 3 * torch.eye(2, dtype=torch.float64))
    w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        jabr.blas.axpy(1.0, np.ones(3), w)
    assert torch.equal(w.detach(), torch.ones(3, dtype=torch.float64))
    # A lazy conjugate (or negative) view would be materialized by a copy and
    # the update lost: an error naming resolve_conj()/resolve_neg().
    z = torch.zeros(2, dtype=torch.complex128)
    with pytest.raises(jabr.InvalidArgument, match="resolve_conj"):
        jabr.blas.axpy(1.0, np.ones(2, dtype=complex), z.conj())
    with pytest.raises(jabr.InvalidArgument, match="resolve_neg"):
        jabr.dot(torch.ones(2, dtype=torch.complex128).conj().imag, np.ones(2))
    assert np.isclose(
        jabr.dot(
            torch.ones(2, dtype=torch.complex128).conj().resolve_conj(), np.ones(2)
        ),
        2.0,
    )


def test_qr_full_r_shape_and_pivoted_r_mode():
    # #159: full=True gives an m x n R (zero rows below k), conformable with Q.
    a = np.arange(8.0).reshape(4, 2)
    F = jabr.QRFactor(a, full=True)
    assert F.Q.shape == (4, 4) and F.R.shape == (4, 2)
    assert np.allclose(F.Q @ F.R, a)
    assert np.all(F.R[2:] == 0)
    assert jabr.QRFactor(a).R.shape == (2, 2)
    wide = np.arange(6.0).reshape(2, 3)
    assert jabr.QRFactor(wide, full=True).R.shape == (2, 3)
    Q, R = jabr.qr(a, mode="complete")
    assert Q.shape == (4, 4) and R.shape == (4, 2) and np.allclose(Q @ R, a)
    # #183: mode='r' with pivot=True also returns the permutation.
    b = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])
    R, p = jabr.qr(b, mode="r", pivot=True)
    Fp = jabr.QRFactor(b, pivot=True)
    assert np.array_equal(p, Fp.p)
    assert np.allclose(Fp.Q @ R, b[:, p])
    assert jabr.qr(b, mode="r").shape == (3, 3)


def test_complex_alpha_promotes_ldiv_rdiv():
    # #161: a complex alpha promotes a real solve instead of being truncated.
    n, b = np.eye(2), np.array([1.0, 2.0])
    want = np.array([2 + 1j, 4 + 2j])
    for alpha in (2 + 1j, np.complex64(2 + 1j), np.complex128(2 + 1j)):
        out = np.zeros(2, dtype=complex)
        assert jabr.ldiv(n, b.copy(), out=out, alpha=alpha) is out
        assert np.allclose(out, want)
        assert np.allclose(jabr.ldiv(n, [1.0, 2.0], alpha=alpha), want)
        assert np.allclose(jabr.ldiv(n, b.astype(complex), alpha=alpha), want)
        # A real in-place operand cannot hold the promoted result: raise.
        with pytest.raises(jabr.InvalidArgument, match="in place"):
            jabr.ldiv(n, b.copy(), alpha=alpha)
        with pytest.raises(jabr.InvalidArgument, match="in place"):
            jabr.rdiv(n.copy(), n, alpha=alpha)
        out = np.zeros((2, 2), dtype=complex)
        jabr.rdiv(n.copy(), n, out=out, alpha=alpha)
        assert np.allclose(out, (2 + 1j) * n)
        for tri in (jabr.UpperTriangular(n), jabr.Symmetric(n)):
            out = np.zeros((2, 2), dtype=complex)
            jabr.rdiv(n.copy(), tri, out=out, alpha=alpha)
            assert np.allclose(out, (2 + 1j) * n)
            out = np.zeros(2, dtype=complex)
            jabr.ldiv(tri, b.copy(), out=out, alpha=alpha)
            assert np.allclose(out, want)


def test_assume_a_validated_for_structured_inputs():
    # #162: complex symmetric 'sym' uses LDL^T; bogus values always raise.
    ac = np.array([[2.0, 1.0j], [1.0j, 3.0]])
    b = np.array([1.0, 2.0])
    assert np.allclose(ac @ jabr.solve(ac, b, assume_a="sym"), b)
    assert np.allclose(ac @ jabr.factorize(ac, assume_a="sym").solve(b), b)
    for a in (jabr.Symmetric(np.eye(2)), jabr.UpperTriangular(np.eye(2)), np.eye(2)):
        with pytest.raises(ValueError, match="assume_a"):
            jabr.solve(a, b, assume_a="bogus")
        with pytest.raises(ValueError, match="assume_a"):
            jabr.factorize(a, assume_a="bogus")


def test_linearalgebra_matrix_from_list_and_scaling():
    from jabr import LinearAlgebra as LA

    # #163: the documented list-of-lists constructor works.
    A = LA.Matrix([[4.0, 1.0], [1.0, 3.0]])
    assert isinstance(A, LA.Matrix) and np.array_equal(A, [[4.0, 1.0], [1.0, 3.0]])
    # Arrays stay zero-copy.
    base = np.eye(2)
    assert np.shares_memory(LA.Matrix(base), base)
    with pytest.raises(ValueError, match="copy"):
        LA.Matrix(base, dtype=np.float32)
    # #169: scaling never narrows an in-place operand.
    with pytest.raises(jabr.InvalidArgument, match="never narrows"):
        LA.lmul(1j, np.array([1.0, 2.0]))
    with pytest.raises(jabr.InvalidArgument, match="never narrows"):
        LA.rmul(np.array([1.0, 2.0]), 1j)
    with pytest.raises(jabr.InvalidArgument, match="never narrows"):
        LA.lmul(2.5, np.array([1, 2]))


def test_asarray_order_and_zero_d_contracts():
    # #170
    big = np.arange(6.0, dtype=">f8").reshape(2, 3)
    with pytest.raises(ValueError, match="byte order"):
        jabr.asarray(big, copy=False)
    for order in ("C", "F", "A", "K"):
        assert jabr.asarray(2.0, order=order).shape == ()
        assert jabr.asarray(np.float64(2.0), order=order, copy=True).shape == ()
    assert jabr.asarray(2.0).H.shape == ()
    assert jabr.asarray(1 + 2j).H[()] == 1 - 2j
    for copy in (None, True, False):
        with pytest.raises(ValueError, match="order"):
            jabr.asarray(np.eye(2), order="X", copy=copy)
    f = np.asfortranarray(np.arange(6.0).reshape(2, 3))
    c = jabr.asarray(f, order="C")
    assert c.flags.c_contiguous and np.array_equal(c, f)


def test_canonicalize_csc_empty_lists():
    # #171: empty lists are empty index arrays.
    S = jabr.canonicalize_csc([], [], [0], (3, 0))
    assert S.shape == (3, 0) and S.indices.dtype == np.intp
    S = jabr.canonicalize_csc([], [], [0, 0], (2, 1))
    assert S.shape == (2, 1) and S.nnz == 0
    with pytest.raises(TypeError, match="integer dtype"):
        jabr.canonicalize_csc([1.0], [0.0], [0, 1], (2, 1))


def test_norm_empty_reductions_match_numpy():
    # #187
    e = np.array([])
    for ord in (None, 1, 2, 0, 3):
        assert jabr.norm(e, ord) == np.linalg.norm(e, ord)
    with np.errstate(divide="ignore"):
        for ord in (-1, -2, -0.5):
            assert jabr.norm(e, ord) == np.linalg.norm(e, ord) == np.inf
    # NumPy 2: max-type orders start at 0; min-type orders over an empty axis
    # raise (no identity).
    for x, ord in (
        (e, np.inf),
        (np.zeros((0, 3)), np.inf),
        (np.zeros((3, 0)), 1),
        (np.zeros((0, 3)), 1),
        (np.zeros((3, 0)), -np.inf),
        (np.zeros((0, 3)), -1),
        (np.zeros((0, 3)), "nuc"),
    ):
        assert jabr.norm(x, ord) == np.linalg.norm(x, ord) == 0
    for x, ord in (
        (e, -np.inf),
        (np.zeros((0, 3)), -np.inf),
        (np.zeros((3, 0)), -1),
    ):
        with pytest.raises(ValueError):
            np.linalg.norm(x, ord)
        with pytest.raises(ValueError, match="zero-size"):
            jabr.norm(x, ord)
    x = np.zeros((2, 0, 3))
    assert np.array_equal(jabr.norm(x, 1, axis=(1, 2)), [0.0, 0.0])
    with pytest.raises(ValueError, match="zero-size"):
        jabr.norm(x, -np.inf, axis=(1, 2))
    with pytest.raises(ValueError, match="invalid norm order"):
        jabr.norm(e, "fro")


def test_reported_binding_regressions_stay_fixed():
    # #160: NumPy complex scalars / 0-D arrays promote matmul.
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    for alpha in (np.complex64(2 + 1j), np.array(2 + 1j)):
        assert np.allclose(jabr.matmul(a, a, alpha=alpha), (2 + 1j) * (a @ a))
        assert np.allclose(
            jabr.matmul(jabr.Symmetric(a), a, alpha=alpha),
            (2 + 1j) * (np.triu(a) + np.triu(a, 1).T) @ a,
        )
    # #164: rotm rejects complex operands instead of dropping imaginary parts.
    x, y = np.array([1 + 1j, 2 + 0j]), np.array([1 + 0j, 2 + 1j])
    with pytest.raises(TypeError, match="real"):
        jabr.rotm(x, y, np.array([0.0, 1.0, 0.0, 0.0, 0.0]))
    assert np.array_equal(x, [1 + 1j, 2 + 0j])
    # #165: lists return new arrays at the promoted dtype.
    r = jabr.blas.axpy(2.0, [1, 2], [3, 4])
    assert r.dtype == np.float64 and np.array_equal(r, [5.0, 8.0])
    r = jabr.blas.scal(1j, [1.0, 2.0])
    assert r.dtype == np.complex128 and np.array_equal(r, [1j, 2j])
    assert np.array_equal(jabr.blas.gemv(np.eye(2), [1.0, 2.0], y=[0, 0]), [1.0, 2.0])
    # #166: beta applies to out for every vector shape.
    v = np.array([1.0, 2.0])
    out = np.array([10.0, 20.0])
    jabr.matmul(a, v, out=out, beta=2.0)
    assert np.array_equal(out, a @ v + 2 * np.array([10.0, 20.0]))
    s = np.array(99.0)
    jabr.matmul(v, v, out=s, beta=2.0)
    assert s == 203.0
    out = np.ones(2)
    jabr.matmul(v, a, out=out, beta=2.0)
    assert np.array_equal(out, v @ a + 2)
    # #167: a scalar result needs a 0-D out.
    for fn in (jabr.dot, jabr.vdot):
        with pytest.raises(ValueError, match="shape"):
            fn(v, v, out=np.zeros(3))
    # #168: factor ldiv cannot update a list in place.
    for F in (jabr.CholeskyFactor, jabr.LUFactor, jabr.LDLTFactor, jabr.QRFactor):
        with pytest.raises(TypeError, match="list"):
            F(2 * np.eye(2)).ldiv([2.0, 4.0])


def test_round12_numpy_compat_and_cross_binding_rules():
    # Empty spectral norms: ord=2 is a max over no singular values (0, as
    # NumPy 2 and like ord=1/inf); ord=-2 is a min and raises.
    e = np.zeros((0, 0))
    assert jabr.norm(e, 2) == 0 == np.linalg.norm(e, 2)
    with pytest.raises(ValueError):
        jabr.norm(e, -2)
    # cond of an empty matrix raises for every p, as numpy.linalg.cond.
    for p in (None, 2, -2, 1, -1, np.inf, -np.inf, "fro"):
        with pytest.raises(ValueError, match="empty"):
            jabr.cond(e, p)
    # cholesky(upper=True) is NumPy 2's spelling of lower=False.
    P = np.array([[4.0, 2.0], [2.0, 3.0]])
    assert np.allclose(jabr.cholesky(P, upper=True), np.linalg.cholesky(P, upper=True))
    assert np.allclose(jabr.cholesky(P, upper=False), np.linalg.cholesky(P))
    assert np.allclose(jabr.cholesky(P, lower=False), np.linalg.cholesky(P).T)
    with pytest.raises(ValueError, match="contradictory"):
        jabr.cholesky(P, lower=True, upper=True)
    # A transposed solve with a rectangular QR names the real problem.
    with pytest.raises(jabr.DimensionMismatch, match="transposed QR"):
        jabr.QRFactor(np.ones((3, 2))).solve(np.ones(2), trans="T")


def test_round14_options_never_silently_ignored():
    # An explicit real dtype on complex data used to drop the imaginary parts
    # (NumPy only warns); it is a TypeError, as for sparse values and solves.
    C = np.array([[1 + 1j, 2], [3, 4]])
    for call in (
        lambda: jabr.inv(C, dtype=np.float64),
        lambda: jabr.det(C, dtype="float64"),
        lambda: jabr.matmul(C, C, dtype=np.float64),
        lambda: jabr.gemm(C, C, dtype=np.float64),
        lambda: jabr.asarray(C, dtype=np.float64),
        lambda: jabr.array(C, dtype=np.float64),
    ):
        with pytest.raises(TypeError, match="imaginary"):
            call()
    assert jabr.inv(C.real, dtype=np.complex128).dtype == np.complex128
    assert jabr.inv(C.real, dtype=np.float32).dtype == np.float32
    # asarray(copy=False) / __array__(copy=False) cannot densify a structured
    # view or a SciPy sparse matrix without a copy.
    S = jabr.Symmetric(np.eye(3))
    with pytest.raises(ValueError, match="copy"):
        jabr.asarray(S, copy=False)
    with pytest.raises(ValueError, match="copy"):
        np.asarray(S, copy=False)
    assert np.array_equal(np.asarray(S), np.eye(3))
    with pytest.raises(TypeError, match="imaginary"):
        np.asarray(jabr.Hermitian(C + C.conj().T), dtype=np.float64)
    sp = pytest.importorskip("scipy.sparse")
    with pytest.raises(ValueError, match="copy"):
        jabr.asarray(sp.eye(2).tocsc(), copy=False)
    # Accepted-but-ignored keywords were removed: qr(check=) and gemv(threads=).
    with pytest.raises(TypeError):
        jabr.qr(np.eye(2), check=False)
    with pytest.raises(TypeError):
        jabr.gemv(np.eye(2), np.ones(2), threads=2)


def test_round16_inplace_blas_operands_must_not_alias_inputs():
    # libjabr requires outputs not to overlap inputs; gemv(a, x, y=x) used to
    # return zeros silently (the kernel clears y before reading x).
    from jabr import blas

    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    x = np.ones(2)
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        blas.gemv(a, x, y=x)
    assert np.array_equal(x, np.ones(2))
    m = np.arange(9.0).reshape(3, 3)
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        blas.gemv(m, m[0], y=m[1])  # y is a row of the matrix operand
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        blas.trmv(m, m[:, 0])
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        blas.ger(m, m[0], np.ones(3))
    ap = np.arange(6.0)
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        blas.spr(ap, 3, ap[:3])
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        blas.tpmv(ap, 3, ap[3:])
    # Level 1: exactly the same view is fine for elementwise kernels, a
    # shifted (partially overlapping) view is not; rot has two outputs.
    y = np.array([1.0, 2.0])
    assert np.array_equal(blas.axpy(2, y, y), [3.0, 6.0])
    z = np.arange(5.0)
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        blas.axpy(1, z[:4], z[1:])
    with pytest.raises(jabr.InvalidArgument, match="overlaps"):
        blas.rot(y, y, 0.6, 0.8)
    # Interleaved but disjoint views are fine.
    pairs = np.array([1.0, 0.0, 2.0, 0.0])
    blas.gemv(a, pairs[0::2], y=pairs[1::2])
    assert np.array_equal(pairs, [1.0, 5.0, 2.0, 11.0])


def test_round16_blas_sizes_are_validated_integers():
    # int() used to truncate 2.5 and wrap -1 to a huge size_t.
    from jabr import blas

    ab = np.array([[0.0, 2.0], [1.0, 3.0], [4.0, 0.0]])
    assert np.array_equal(blas.gbmv(ab, 2, 1, 1, np.ones(2)), [3.0, 7.0])
    with pytest.raises(ValueError, match="kl must be non-negative"):
        blas.gbmv(ab, 2, -1, 1, np.ones(2))
    with pytest.raises(TypeError, match="m must be an integer"):
        blas.gbmv(ab, 2.5, 1, 1, np.ones(2))
    with pytest.raises(TypeError, match="k must be an integer"):
        blas.sbmv(np.ones((1, 2)), 0.5, np.ones(2))
    with pytest.raises(TypeError, match="n must be an integer"):
        blas.spmv(np.ones(3), 2.0, np.ones(2))
    assert np.array_equal(blas.spmv(np.ones(3), np.int64(2), np.ones(2)), [2.0, 2.0])


def test_round16_solve_triangular_view_options_are_not_ignored():
    # lower/unit_diagonal used to be ignored for triangular views.
    m = np.array([[2.0, 5.0], [1.0, 4.0]])
    lv = jabr.Triangular(m, uplo="L")
    b = np.array([2.0, 5.0])
    assert np.allclose(jabr.solve_triangular(lv, b), [1.0, 1.0])
    assert np.allclose(jabr.solve_triangular(lv, b, lower=True), [1.0, 1.0])
    assert np.allclose(jabr.solve_triangular(lv, b.astype(complex)), [1.0, 1.0])
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        jabr.solve_triangular(lv, b, lower=False)
    # The transpose of a lower view is upper.
    assert np.allclose(jabr.solve_triangular(lv.T, [7.0, 4.0], lower=False), [3.0, 1.0])
    # unit_diagonal=True treats the diagonal as ones; False on a unit view raises.
    assert np.allclose(jabr.solve_triangular(lv, b, unit_diagonal=True), [2.0, 3.0])
    assert not lv.unit_diagonal
    unit = jabr.Triangular(m, uplo="L", unit_diagonal=True)
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        jabr.solve_triangular(unit, b, unit_diagonal=False)
    # Dense input keeps SciPy's defaults (upper, non-unit).
    assert np.allclose(jabr.solve_triangular(m, [7.0, 4.0]), [1.0, 1.0])


def test_round16_implied_flags_are_not_overridden_silently():
    # hemv(hermitian=False) used to compute a Hermitian product anyway, and
    # geru(conj_y=True) a conjugated one.
    from jabr import blas

    a = np.array([[2.0, 1 - 1j], [1 + 1j, 3.0]])
    x = np.array([1.0, 1j])
    assert np.allclose(blas.hemv(a, x), a @ x)
    assert np.allclose(blas.hemv(a, x, hermitian=True), a @ x)
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        blas.hemv(a, x, hermitian=False)
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        blas.geru(np.zeros((2, 2), complex), x, x, conj_y=True)
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        blas.her(np.zeros((2, 2), complex), x, hermitian=False)


def test_round17_blas_reads_structured_views_and_never_updates_copies():
    from jabr import blas

    b = np.array([[2.0, 5.0], [3.0, 7.0]])
    # Triangular kernels used to ignore a view's triangle (the default
    # uplo="U" read the zero upper part of a lower view).
    assert np.allclose(blas.trmv(jabr.Triangular(b, "L"), np.ones(2)), [2.0, 10.0])
    assert np.allclose(
        blas.trsv(jabr.Triangular(b, "U").T, np.ones(2)), [0.5, -1.5 / 7.0]
    )
    assert np.allclose(blas.trmm(jabr.Triangular(b, "L"), np.eye(2)), np.tril(b))
    unit = jabr.Triangular(b, "L", unit_diagonal=True)
    assert np.allclose(blas.trsm(unit, np.eye(2)), [[1.0, 0.0], [-3.0, 1.0]])
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        blas.trmv(jabr.Triangular(b, "L"), np.ones(2), uplo="U")
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        blas.trsm(unit, np.eye(2), diag="N")
    # Dense input keeps the BLAS defaults (upper, non-unit).
    assert np.allclose(blas.trmv(b, np.ones(2)), [7.0, 7.0])
    # symv mirrors a symmetric/Hermitian view the way the view does.
    c = np.array([[2.0, 1 + 1j], [9 + 9j, 3.0]])
    e0 = np.array([1.0, 0.0], dtype=complex)
    assert np.allclose(blas.symv(jabr.Hermitian(c, "U"), e0), [2.0, 1 - 1j])
    assert np.allclose(blas.symv(jabr.Symmetric(c, "U"), e0), [2.0, 1 + 1j])
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        blas.hemv(jabr.Symmetric(c, "U"), e0)
    assert np.allclose(
        blas.symm(jabr.Hermitian(c, "U"), np.eye(2)), [[2, 1 + 1j], [1 - 1j, 3]]
    )
    assert np.allclose(
        blas.symm(jabr.Symmetric(c, "U"), np.eye(2)), [[2, 1 + 1j], [1 + 1j, 3]]
    )
    with pytest.raises(jabr.InvalidArgument, match="contradicts"):
        blas.hemm(jabr.Symmetric(c, "U"), np.eye(2))
    # In-place operands and out= that are structured views used to update a
    # hidden densified copy.
    a = b.copy()
    with pytest.raises(jabr.InvalidArgument, match="hidden copy"):
        blas.ger(jabr.Triangular(a, "L"), np.ones(2), np.ones(2))
    with pytest.raises(jabr.InvalidArgument, match="hidden copy"):
        jabr.matmul(b, b, out=jabr.Symmetric(np.zeros((2, 2))))
    assert np.array_equal(a, b)
    with pytest.raises(jabr.InvalidArgument, match="hidden copy"):
        jabr.linearalgebra.lmul(2.0, jabr.Triangular(a, "L"))
