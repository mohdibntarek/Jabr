package jabr;

/** BLAS operation flag for transpose/conjugate variants. */
public enum Op {
    N(0), T(1), J(2), C(3);
    final int code;
    Op(int code) { this.code = code; }
}
