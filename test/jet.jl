using JET, Jabr

# Run JET analysis on the Jabr package.
# Known reports in the low-level kernel and native-call paths are marked broken
# so the default test suite stays runnable while the separate JET Report
# workflow tracks them in PR comments.
JET.test_package(Jabr; target_modules=(Jabr,), broken=true)
