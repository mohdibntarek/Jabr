package jabr;

/** Error raised by libjabr or the Java wrapper. */
public class JabrException extends RuntimeException {
    public final int status;
    public final long info;

    public JabrException(String message) {
        this(message, 4, 0);
    }

    public JabrException(String message, int status, long info) {
        super(message);
        this.status = status;
        this.info = info;
    }

    public JabrException(String message, Throwable cause) {
        super(message, cause);
        this.status = 4;
        this.info = 0;
    }

    public boolean isSingular() {
        return status == 5;
    }

    public boolean isNotPositiveDefinite() {
        return status == 6;
    }

    public boolean isNoConvergence() {
        return status == 7;
    }
}
