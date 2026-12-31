package jabr

import (
	"errors"
	"fmt"
)

// Status is a jabr_status code returned by the C ABI.
type Status int

const (
	StatusOK                  Status = 0
	StatusOutOfMemory         Status = 1
	StatusDimensionMismatch   Status = 2
	StatusInvalidThreadCount  Status = 3
	StatusInvalidArgument     Status = 4
	StatusSingular            Status = 5
	StatusNotPositiveDefinite Status = 6
	StatusNoConvergence       Status = 7
)

func (s Status) String() string {
	switch s {
	case StatusOK:
		return "ok"
	case StatusOutOfMemory:
		return "out of memory"
	case StatusDimensionMismatch:
		return "dimension mismatch"
	case StatusInvalidThreadCount:
		return "invalid thread count"
	case StatusInvalidArgument:
		return "invalid argument"
	case StatusSingular:
		return "singular matrix"
	case StatusNotPositiveDefinite:
		return "matrix is not positive definite"
	case StatusNoConvergence:
		return "iteration did not converge"
	default:
		return fmt.Sprintf("unknown status %d", int(s))
	}
}

// Error is returned when libjabr reports a non-OK status or a wrapper check
// fails. Info is the 1-based pivot position reported by a factorization on
// StatusSingular or StatusNotPositiveDefinite (0 otherwise).
type Error struct {
	Op     string
	Status Status
	Info   int
	Err    error
}

func (e *Error) Error() string {
	msg := "jabr"
	if e.Op != "" {
		msg += "." + e.Op
	}
	msg += ": " + e.Status.String()
	if e.Info != 0 {
		// For StatusNoConvergence the info value is not a pivot.
		if e.Status == StatusNoConvergence {
			msg += fmt.Sprintf(" (info %d)", e.Info)
		} else {
			msg += fmt.Sprintf(" at pivot %d", e.Info)
		}
	}
	if e.Err != nil {
		msg += ": " + e.Err.Error()
	}
	return msg
}

func (e *Error) Unwrap() error { return e.Err }

func statusError(op string, status int, info int) error {
	if status == 0 {
		return nil
	}
	return &Error{Op: op, Status: Status(status), Info: info}
}

func wrapError(op string, err error) error {
	if err == nil {
		return nil
	}
	return &Error{Op: op, Status: StatusInvalidArgument, Err: err}
}

func unknownTypeError(name string) error {
	return fmt.Errorf("unknown scalar type %q (valid tags: f16, f32, f64, f80, f128, c16, c32, c64, c80, c128)", name)
}

// ClosedError reports that a Workspace has been closed.
var ClosedError = errors.New("jabr: workspace is closed")

// ClosedFactorError reports that a sparse factorization has been closed.
var ClosedFactorError = errors.New("jabr: factor is closed")

var (
	errNilMatrix    = errors.New("matrix is nil")
	errNegativeSize = errors.New("negative size")
	errAliased      = errors.New("output overlaps an input")
	errPackedShort  = errors.New("packed storage slice is too short")
	errRealOnly     = errors.New("operation is only defined for real scalar types")
	errDimension    = errors.New("dimension mismatch")
	errSquare       = errors.New("matrix must be square")
	errRowsGE       = errors.New("operation requires rows >= cols")
	errRowsLE       = errors.New("operation requires rows <= cols")
	errNoVectors    = errors.New("vectors were not computed")
)

// IsSingular reports whether err is a singular-matrix factorization error.
func IsSingular(err error) bool {
	var e *Error
	return errors.As(err, &e) && e.Status == StatusSingular
}

// IsNotPositiveDefinite reports whether err is a Cholesky failure.
func IsNotPositiveDefinite(err error) bool {
	var e *Error
	return errors.As(err, &e) && e.Status == StatusNotPositiveDefinite
}

// IsNoConvergence reports whether err is an eigenvalue/SVD iteration failure.
func IsNoConvergence(err error) bool {
	var e *Error
	return errors.As(err, &e) && e.Status == StatusNoConvergence
}
