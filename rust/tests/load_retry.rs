//! A failed load is not cached: once JABR_LIB points at a real library, the
//! next call loads it. Its own test binary, since it changes JABR_LIB.

#[test]
fn failed_load_is_retried() {
    let good = match std::env::var_os("JABR_LIB") {
        Some(p) => p,
        // Needs an explicit library to swap back to.
        None => return,
    };
    std::env::set_var("JABR_LIB", "/nonexistent/libjabr-missing.so");
    assert!(jabr::library_path().is_err());
    std::env::set_var("JABR_LIB", &good);
    assert!(jabr::library_path().is_ok());
}
