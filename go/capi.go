package jabr

/*
#cgo CFLAGS: -I${SRCDIR}
#cgo linux LDFLAGS: -ldl
#cgo freebsd LDFLAGS: -ldl
#cgo openbsd LDFLAGS: -ldl
#cgo netbsd LDFLAGS: -ldl
#cgo dragonfly LDFLAGS: -ldl
#include <stdlib.h>
#include "jabr_shim.h"
*/
import "C"

import (
	"errors"
	"unsafe"
)

// matrixDesc and vectorDesc mirror jabr_matrix and jabr_vector from the C
// ABI. They use uintptr for the data field so that Go's cgo pointer checker
// sees pointer-free Go memory when a descriptor is passed to C; callers must
// keep the underlying Go slice alive until the call returns (runtime.KeepAlive).
type matrixDesc struct {
	data   uintptr
	rows   uintptr
	cols   uintptr
	ld     uintptr
	layout int32
}

type vectorDesc struct {
	data   uintptr
	length uintptr
	inc    int
}

// sparseCSCDesc mirrors jabr_sparse_csc from the C ABI (0-based CSC). As with
// matrixDesc, pointers are stored as uintptr so cgo's pointer checker sees a
// pointer-free Go struct; callers keep the SparseCSC and its slices alive.
type sparseCSCDesc struct {
	data   uintptr
	colptr uintptr
	rowval uintptr
	rows   uintptr
	cols   uintptr
	nnz    uintptr
}

func init() {
	if unsafe.Sizeof(matrixDesc{}) != unsafe.Sizeof(C.jabr_matrix{}) ||
		unsafe.Sizeof(vectorDesc{}) != unsafe.Sizeof(C.jabr_vector{}) ||
		unsafe.Sizeof(sparseCSCDesc{}) != unsafe.Sizeof(C.jabr_sparse_csc{}) {
		panic("jabr: internal C ABI descriptor size mismatch")
	}
}

func matPtr(m *matrixDesc) *C.jabr_matrix {
	if m == nil {
		return nil
	}
	return (*C.jabr_matrix)(unsafe.Pointer(m))
}

func vecPtr(v *vectorDesc) *C.jabr_vector {
	if v == nil {
		return nil
	}
	return (*C.jabr_vector)(unsafe.Pointer(v))
}

func cLoadLibrary(path string) error {
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	if C.jabr_go_load(p) != 0 {
		msg := C.GoString(C.jabr_go_last_error())
		if msg == "" {
			msg = "unknown error"
		}
		return errors.New(msg)
	}
	return nil
}

func cVersion() int { return int(C.jabr_go_version()) }

func cUnloadLibrary() { C.jabr_go_unload() }

func cStatusString(status int) string {
	return C.GoString(C.jabr_go_status_string(C.int(status)))
}

func cHasType(name string) bool {
	p := C.CString(name)
	defer C.free(unsafe.Pointer(p))
	return C.jabr_go_has_type(p) != 0
}

func cScalarSize(name string) (int, error) {
	p := C.CString(name)
	defer C.free(unsafe.Pointer(p))
	n := int(C.jabr_go_scalar_size(p))
	if n == 0 {
		return 0, unknownTypeError(name)
	}
	return n, nil
}

func cScalarAlign(name string) (int, error) {
	p := C.CString(name)
	defer C.free(unsafe.Pointer(p))
	n := int(C.jabr_go_scalar_align(p))
	if n == 0 {
		return 0, unknownTypeError(name)
	}
	return n, nil
}

func cWorkspaceCreate(tag int, maxThreads int) (unsafe.Pointer, int) {
	var out *C.jabr_workspace
	status := int(C.jabr_go_workspace_create(C.int(tag), C.size_t(maxThreads), &out))
	return unsafe.Pointer(out), status
}

func cWorkspaceDestroy(tag int, ws unsafe.Pointer) {
	C.jabr_go_workspace_destroy(C.int(tag), (*C.jabr_workspace)(ws))
}

func cWorkspaceMaxThreads(tag int, ws unsafe.Pointer) int {
	return int(C.jabr_go_workspace_max_threads(C.int(tag), (*C.jabr_workspace)(ws)))
}

func cGemm(tag int, ws unsafe.Pointer, c, a *matrixDesc, opA int, b *matrixDesc, opB int, alpha, beta unsafe.Pointer, threads int) int {
	return int(C.jabr_go_gemm(C.int(tag), (*C.jabr_workspace)(ws), matPtr(c), matPtr(a), C.int(opA), matPtr(b), C.int(opB), alpha, beta, C.size_t(threads)))
}

func cRankK(tag int, ws unsafe.Pointer, c *matrixDesc, upper, herm bool, a *matrixDesc, opA int, b *matrixDesc, opB int, alpha, beta unsafe.Pointer, threads int) int {
	return int(C.jabr_go_rankk(C.int(tag), (*C.jabr_workspace)(ws), matPtr(c), boolInt(upper), boolInt(herm), matPtr(a), C.int(opA), matPtr(b), C.int(opB), alpha, beta, C.size_t(threads)))
}

func cSymm(tag int, ws unsafe.Pointer, c, a *matrixDesc, upper, herm, conjA bool, b *matrixDesc, opB int, alpha, beta unsafe.Pointer, sideLeft bool, threads int) int {
	return int(C.jabr_go_symm(C.int(tag), (*C.jabr_workspace)(ws), matPtr(c), matPtr(a), boolInt(upper), boolInt(herm), boolInt(conjA), matPtr(b), C.int(opB), alpha, beta, boolInt(sideLeft), C.size_t(threads)))
}

func cTrmm(tag int, ws unsafe.Pointer, a *matrixDesc, upper bool, opA int, unit bool, x *matrixDesc, alpha unsafe.Pointer, sideLeft bool, threads int) int {
	return int(C.jabr_go_trmm(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), boolInt(upper), C.int(opA), boolInt(unit), matPtr(x), alpha, boolInt(sideLeft), C.size_t(threads)))
}

func cTrsm(tag int, ws unsafe.Pointer, a *matrixDesc, upper bool, opA int, unit bool, x *matrixDesc, alpha unsafe.Pointer, sideLeft bool, threads int) int {
	return int(C.jabr_go_trsm(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), boolInt(upper), C.int(opA), boolInt(unit), matPtr(x), alpha, boolInt(sideLeft), C.size_t(threads)))
}

func cGemmt(tag int, ws unsafe.Pointer, c *matrixDesc, upper bool, a *matrixDesc, opA int, b *matrixDesc, opB int, alpha, beta unsafe.Pointer, threads int) int {
	return int(C.jabr_go_gemmt(C.int(tag), (*C.jabr_workspace)(ws), matPtr(c), boolInt(upper), matPtr(a), C.int(opA), matPtr(b), C.int(opB), alpha, beta, C.size_t(threads)))
}

func cDotu(tag int, x, y *vectorDesc, out unsafe.Pointer) int {
	return int(C.jabr_go_dotu(C.int(tag), vecPtr(x), vecPtr(y), out))
}

func cDotc(tag int, x, y *vectorDesc, out unsafe.Pointer) int {
	return int(C.jabr_go_dotc(C.int(tag), vecPtr(x), vecPtr(y), out))
}

func cNrm2(tag int, x *vectorDesc, out unsafe.Pointer) int {
	return int(C.jabr_go_nrm2(C.int(tag), vecPtr(x), out))
}

func cAsum(tag int, x *vectorDesc, out unsafe.Pointer) int {
	return int(C.jabr_go_asum(C.int(tag), vecPtr(x), out))
}

func cIamax(tag int, x *vectorDesc) (int, int) {
	var out C.size_t
	status := int(C.jabr_go_iamax(C.int(tag), vecPtr(x), &out))
	return int(out), status
}

func cAxpy(tag int, alpha unsafe.Pointer, x, y *vectorDesc) int {
	return int(C.jabr_go_axpy(C.int(tag), alpha, vecPtr(x), vecPtr(y)))
}

func cAxpby(tag int, alpha unsafe.Pointer, x *vectorDesc, beta unsafe.Pointer, y *vectorDesc) int {
	return int(C.jabr_go_axpby(C.int(tag), alpha, vecPtr(x), beta, vecPtr(y)))
}

func cScal(tag int, alpha unsafe.Pointer, x *vectorDesc) int {
	return int(C.jabr_go_scal(C.int(tag), alpha, vecPtr(x)))
}

func cCopy(tag int, x, y *vectorDesc) int {
	return int(C.jabr_go_copy(C.int(tag), vecPtr(x), vecPtr(y)))
}

func cSwap(tag int, x, y *vectorDesc) int {
	return int(C.jabr_go_swap(C.int(tag), vecPtr(x), vecPtr(y)))
}

func cRot(tag int, x, y *vectorDesc, c, s unsafe.Pointer) int {
	return int(C.jabr_go_rot(C.int(tag), vecPtr(x), vecPtr(y), c, s))
}

func cRotg(tag int, a, b, c, s unsafe.Pointer) int {
	return int(C.jabr_go_rotg(C.int(tag), a, b, c, s))
}

func cRotm(tag int, x, y *vectorDesc, param unsafe.Pointer) int {
	return int(C.jabr_go_rotm(C.int(tag), vecPtr(x), vecPtr(y), param))
}

func cRotmg(tag int, d1, d2, x1, y1, param unsafe.Pointer) int {
	return int(C.jabr_go_rotmg(C.int(tag), d1, d2, x1, y1, param))
}

func cGemv(tag int, a *matrixDesc, opA int, x, y *vectorDesc, alpha, beta unsafe.Pointer) int {
	return int(C.jabr_go_gemv(C.int(tag), matPtr(a), C.int(opA), vecPtr(x), vecPtr(y), alpha, beta))
}

func cGbmv(tag int, ab *matrixDesc, m, kl, ku int, opA int, x, y *vectorDesc, alpha, beta unsafe.Pointer) int {
	return int(C.jabr_go_gbmv(C.int(tag), matPtr(ab), C.size_t(m), C.size_t(kl), C.size_t(ku), C.int(opA), vecPtr(x), vecPtr(y), alpha, beta))
}

func cSymv(tag int, a *matrixDesc, upper, herm, conjA bool, x, y *vectorDesc, alpha, beta unsafe.Pointer) int {
	return int(C.jabr_go_symv(C.int(tag), matPtr(a), boolInt(upper), boolInt(herm), boolInt(conjA), vecPtr(x), vecPtr(y), alpha, beta))
}

func cSbmv(tag int, ab *matrixDesc, k int, upper, herm, conjA bool, x, y *vectorDesc, alpha, beta unsafe.Pointer) int {
	return int(C.jabr_go_sbmv(C.int(tag), matPtr(ab), C.size_t(k), boolInt(upper), boolInt(herm), boolInt(conjA), vecPtr(x), vecPtr(y), alpha, beta))
}

func cSpmv(tag int, ap unsafe.Pointer, n int, upper, herm, conjA bool, x, y *vectorDesc, alpha, beta unsafe.Pointer) int {
	return int(C.jabr_go_spmv(C.int(tag), ap, C.size_t(n), boolInt(upper), boolInt(herm), boolInt(conjA), vecPtr(x), vecPtr(y), alpha, beta))
}

func cTrmv(tag int, a *matrixDesc, upper bool, opA int, unit bool, x *vectorDesc) int {
	return int(C.jabr_go_trmv(C.int(tag), matPtr(a), boolInt(upper), C.int(opA), boolInt(unit), vecPtr(x)))
}

func cTrsv(tag int, a *matrixDesc, upper bool, opA int, unit bool, x *vectorDesc) int {
	return int(C.jabr_go_trsv(C.int(tag), matPtr(a), boolInt(upper), C.int(opA), boolInt(unit), vecPtr(x)))
}

func cTbmv(tag int, ab *matrixDesc, k int, upper bool, opA int, unit bool, x *vectorDesc) int {
	return int(C.jabr_go_tbmv(C.int(tag), matPtr(ab), C.size_t(k), boolInt(upper), C.int(opA), boolInt(unit), vecPtr(x)))
}

func cTbsv(tag int, ab *matrixDesc, k int, upper bool, opA int, unit bool, x *vectorDesc) int {
	return int(C.jabr_go_tbsv(C.int(tag), matPtr(ab), C.size_t(k), boolInt(upper), C.int(opA), boolInt(unit), vecPtr(x)))
}

func cTpmv(tag int, ap unsafe.Pointer, n int, upper bool, opA int, unit bool, x *vectorDesc) int {
	return int(C.jabr_go_tpmv(C.int(tag), ap, C.size_t(n), boolInt(upper), C.int(opA), boolInt(unit), vecPtr(x)))
}

func cTpsv(tag int, ap unsafe.Pointer, n int, upper bool, opA int, unit bool, x *vectorDesc) int {
	return int(C.jabr_go_tpsv(C.int(tag), ap, C.size_t(n), boolInt(upper), C.int(opA), boolInt(unit), vecPtr(x)))
}

func cGer(tag int, a *matrixDesc, x, y *vectorDesc, alpha unsafe.Pointer, conjY bool) int {
	return int(C.jabr_go_ger(C.int(tag), matPtr(a), vecPtr(x), vecPtr(y), alpha, boolInt(conjY)))
}

func cSyr(tag int, a *matrixDesc, upper, herm bool, x *vectorDesc, alpha unsafe.Pointer) int {
	return int(C.jabr_go_syr(C.int(tag), matPtr(a), boolInt(upper), boolInt(herm), vecPtr(x), alpha))
}

func cSpr(tag int, ap unsafe.Pointer, n int, upper, herm bool, x *vectorDesc, alpha unsafe.Pointer) int {
	return int(C.jabr_go_spr(C.int(tag), ap, C.size_t(n), boolInt(upper), boolInt(herm), vecPtr(x), alpha))
}

func cSyr2(tag int, a *matrixDesc, upper, herm bool, x, y *vectorDesc, alpha unsafe.Pointer) int {
	return int(C.jabr_go_syr2(C.int(tag), matPtr(a), boolInt(upper), boolInt(herm), vecPtr(x), vecPtr(y), alpha))
}

func cSpr2(tag int, ap unsafe.Pointer, n int, upper, herm bool, x, y *vectorDesc, alpha unsafe.Pointer) int {
	return int(C.jabr_go_spr2(C.int(tag), ap, C.size_t(n), boolInt(upper), boolInt(herm), vecPtr(x), vecPtr(y), alpha))
}

func cSpmm(tag int, ap unsafe.Pointer, n int, upper, herm, conjA bool, b, c *matrixDesc, alpha, beta unsafe.Pointer, sideLeft bool) int {
	return int(C.jabr_go_spmm(C.int(tag), ap, C.size_t(n), boolInt(upper), boolInt(herm), boolInt(conjA), matPtr(b), matPtr(c), alpha, beta, boolInt(sideLeft)))
}

func cTpmm(tag int, ap unsafe.Pointer, n int, upper bool, opA int, unit bool, x *matrixDesc, alpha unsafe.Pointer, sideLeft bool) int {
	return int(C.jabr_go_tpmm(C.int(tag), ap, C.size_t(n), boolInt(upper), C.int(opA), boolInt(unit), matPtr(x), alpha, boolInt(sideLeft)))
}

func cTpsm(tag int, ap unsafe.Pointer, n int, upper bool, opA int, unit bool, x *matrixDesc, alpha unsafe.Pointer, sideLeft bool) int {
	return int(C.jabr_go_tpsm(C.int(tag), ap, C.size_t(n), boolInt(upper), C.int(opA), boolInt(unit), matPtr(x), alpha, boolInt(sideLeft)))
}

func cCholeskyFactor(tag int, ws unsafe.Pointer, a, l *matrixDesc, upper, herm, check bool, threads int) (int, uintptr) {
	var info C.size_t
	status := int(C.jabr_go_cholesky_factor(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), matPtr(l), boolInt(upper), boolInt(herm), boolInt(check), C.size_t(threads), &info))
	return status, uintptr(info)
}

func cLUFactor(tag int, ws unsafe.Pointer, a, out *matrixDesc, piv []uintptr, check bool, threads int) (int, uintptr) {
	var info C.size_t
	var pivPtr *C.size_t
	if len(piv) > 0 {
		pivPtr = (*C.size_t)(unsafe.Pointer(&piv[0]))
	}
	status := int(C.jabr_go_lu_factor_0b(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), matPtr(out), pivPtr, boolInt(check), C.size_t(threads), &info))
	return status, uintptr(info)
}

func cQRFactor(tag int, ws unsafe.Pointer, a, out *matrixDesc, tau unsafe.Pointer, piv []uintptr, pivot bool, threads int) (int, uintptr) {
	var info C.size_t
	var pivPtr *C.size_t
	if len(piv) > 0 {
		pivPtr = (*C.size_t)(unsafe.Pointer(&piv[0]))
	}
	status := int(C.jabr_go_qr_factor_0b(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), matPtr(out), tau, pivPtr, boolInt(pivot), C.size_t(threads), &info))
	return status, uintptr(info)
}

func cLDLTFactor(tag int, ws unsafe.Pointer, a, l, d *matrixDesc, perm []uintptr, block2 []uint8, upper, herm, pivot, check bool, threads int) (int, uintptr) {
	var info C.size_t
	var permPtr *C.size_t
	if len(perm) > 0 {
		permPtr = (*C.size_t)(unsafe.Pointer(&perm[0]))
	}
	var blockPtr *C.uchar
	if len(block2) > 0 {
		blockPtr = (*C.uchar)(unsafe.Pointer(&block2[0]))
	}
	var status int
	if pivot {
		status = int(C.jabr_go_ldlt_factor_0b(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), matPtr(l), matPtr(d), permPtr, blockPtr, boolInt(upper), boolInt(herm), boolInt(check), C.size_t(threads), &info))
	} else {
		status = int(C.jabr_go_ldlt_unpivoted_factor_0b(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), matPtr(l), matPtr(d), permPtr, blockPtr, boolInt(upper), boolInt(herm), boolInt(check), C.size_t(threads), &info))
	}
	return status, uintptr(info)
}

func cEigenSym(tag int, ws unsafe.Pointer, a *matrixDesc, values unsafe.Pointer, vectors *matrixDesc, upper bool, threads int) (int, uintptr) {
	var info C.size_t
	status := int(C.jabr_go_eigen_sym(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), values, matPtr(vectors), boolInt(upper), 1, C.size_t(threads), &info))
	return status, uintptr(info)
}

func cEigenGeneral(tag int, ws unsafe.Pointer, a *matrixDesc, values unsafe.Pointer, vectors *matrixDesc, threads int) (int, uintptr) {
	var info C.size_t
	status := int(C.jabr_go_eigen_general(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), values, matPtr(vectors), C.size_t(threads), &info))
	return status, uintptr(info)
}

func cSVDFactor(tag int, ws unsafe.Pointer, a, u *matrixDesc, s unsafe.Pointer, vt *matrixDesc, full bool, threads int) (int, uintptr) {
	var info C.size_t
	status := int(C.jabr_go_svd_factor(C.int(tag), (*C.jabr_workspace)(ws), matPtr(a), matPtr(u), s, matPtr(vt), boolInt(full), C.size_t(threads), &info))
	return status, uintptr(info)
}

func sparseCSCPtr(a *sparseCSCDesc) *C.jabr_sparse_csc {
	if a == nil {
		return nil
	}
	return (*C.jabr_sparse_csc)(unsafe.Pointer(a))
}

func cSparseCholeskyFactor(tag int, a *sparseCSCDesc, check bool) (int, unsafe.Pointer, uintptr) {
	var out *C.jabr_sparse_factor
	var info C.size_t
	status := int(C.jabr_go_sparse_cholesky_factor(C.int(tag), sparseCSCPtr(a), boolInt(check), &out, &info))
	return status, unsafe.Pointer(out), uintptr(info)
}

func cSparseLDLTFactor(tag int, a *sparseCSCDesc) (int, unsafe.Pointer, uintptr) {
	var out *C.jabr_sparse_factor
	var info C.size_t
	status := int(C.jabr_go_sparse_ldlt_factor(C.int(tag), sparseCSCPtr(a), &out, &info))
	return status, unsafe.Pointer(out), uintptr(info)
}

func cSparseLUFactor(tag int, a *sparseCSCDesc) (int, unsafe.Pointer, uintptr) {
	var out *C.jabr_sparse_factor
	var info C.size_t
	status := int(C.jabr_go_sparse_lu_factor(C.int(tag), sparseCSCPtr(a), &out, &info))
	return status, unsafe.Pointer(out), uintptr(info)
}

func cSparseQRFactor(tag int, a *sparseCSCDesc) (int, unsafe.Pointer, uintptr) {
	var out *C.jabr_sparse_factor
	var info C.size_t
	status := int(C.jabr_go_sparse_qr_factor(C.int(tag), sparseCSCPtr(a), &out, &info))
	return status, unsafe.Pointer(out), uintptr(info)
}

func cSparseFactorSolve(tag int, factor, b, x unsafe.Pointer) int {
	return int(C.jabr_go_sparse_factor_solve(C.int(tag), factor, b, x))
}

func cSparseFactorFree(tag int, factor unsafe.Pointer) {
	C.jabr_go_sparse_factor_free(C.int(tag), factor)
}

func boolInt(b bool) C.int {
	if b {
		return 1
	}
	return 0
}
