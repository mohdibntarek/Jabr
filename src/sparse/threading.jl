# Threading helpers shared by every Jabr submodule.
#
# `_resolve_parallel` implements the package-wide `parallel` keyword convention.
# `_run_threaded_region` is the task-safe threaded-region runner used for coarse
# per-index loops: its schedule is `Threads.@threads :dynamic` (composable on
# Julia 1.12) and a single package-wide region slot serializes nested or
# concurrent callers without deadlocking.

function _resolve_parallel(parallel)
    if parallel === :auto
        return Threads.nthreads() > 1
    elseif parallel === true || parallel === :all || parallel === :on
        return true
    elseif parallel === false || parallel === :none || parallel === :off
        return false
    else
        throw(
            ArgumentError(
                "unknown parallel option $(repr(parallel)); use :auto, :none, true, or false",
            ),
        )
    end
end

# An explicit `parallel = true` (`:all`/`:on`) request, as opposed to `:auto`.
_parallel_forced(parallel) = parallel === true || parallel === :all || parallel === :on

# Resolve `parallel` for a path with no parallel implementation: `:auto`/`:none`/
# `false` run serially, while an explicit `parallel = true` throws instead of
# silently running serially. Returns `false` (the serial flag).
function _resolve_serial(parallel, what::AbstractString)
    _resolve_parallel(parallel)
    _parallel_forced(parallel) && throw(
        ArgumentError(
            "parallel = $(repr(parallel)) was requested, but $what has no parallel " *
            "implementation; use parallel = :auto or :none",
        ),
    )
    return false
end

# A serial backend reached through `method`: an `:auto` selection never throws
# (the selector picked it), while an explicitly requested serial method
# rejects `parallel = true`. Returns `false` (the serial flag).
function _serial_method(parallel, method::Symbol, what::AbstractString)
    method === :auto || return _resolve_serial(parallel, what)
    _resolve_parallel(parallel)
    return false
end

# Reject an explicit `parallel = true` for a factorization `method` outside the
# parallel-capable set (`:auto` picks a backend itself and is always accepted).
function _check_parallel_method(parallel, method::Symbol, capable, what::AbstractString)
    method === :auto && return nothing
    method in capable || _resolve_serial(parallel, "the $what method :$method")
    return nothing
end

const _THREADED_REGION_DEPTH = Threads.Atomic{Int}(0)

@inline function _try_enter_threaded_region!()
    Threads.atomic_add!(_THREADED_REGION_DEPTH, 1) == 0 && return true
    Threads.atomic_sub!(_THREADED_REGION_DEPTH, 1)
    return false
end

@inline function _leave_threaded_region!()
    Threads.atomic_sub!(_THREADED_REGION_DEPTH, 1)
    return nothing
end

# Run `body(i)` for `i in 1:n`: threaded while no other region of the package is
# active (and there is more than one thread and more than one item), else
# serially. The body must write only index-addressed slots so the schedules
# agree.
function _run_threaded_region(body::F, n::Int) where {F}
    if n > 1 && Threads.nthreads() > 1 && _try_enter_threaded_region!()
        try
            Threads.@threads :dynamic for i in 1:n
                body(i)
            end
        catch err
            # Unwrap the task wrappers added by `Threads.@threads` so callers
            # observe the original factorization error (e.g. `SingularException`).
            # Kept inline (not in a helper) so the `Any`-typed catch variable is
            # never used for dynamic dispatch (JET `@test_opt` clean).
            while true
                if err isa CompositeException
                    err = first(err.exceptions)
                elseif err isa TaskFailedException
                    err = err.task.exception
                elseif err isa CapturedException
                    err = err.ex
                else
                    throw(err)
                end
            end
        finally
            _leave_threaded_region!()
        end
        return nothing
    end
    for i in 1:n
        body(i)
    end
    return nothing
end
