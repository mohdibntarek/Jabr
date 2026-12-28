# Minimal parallel-for seam shared by the sparse matrix type and orderings.
#
# The CPU implementation uses the task-safe threaded-region runner in
# `threading.jl`; no external threading package is required. Threading is
# opt-in through the public `parallel` keyword (`:none`/`false` serial,
# `:auto` enables threading only when `Threads.nthreads() > 1`, `true` forces
# the threaded path where it is large enough to matter).

function _parfor(f::F, idx::I, enabled::Bool; min_elems::Int=0) where {F,I}
    n = length(idx)
    if enabled && n > 1 && n >= min_elems && Threads.nthreads() > 1
        _run_threaded_region(n) do k
            f(idx[k])
        end
    else
        @inbounds for k in eachindex(idx)
            f(idx[k])
        end
    end
    return nothing
end
