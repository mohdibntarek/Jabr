# Threading seam and parallel primitives, shared by the SparseMatrixCSC type
# and the direct factorizations.
#
# The execution layer is `the threaded region runner` (a direct dependency):
# its CPU backend is a work-stealing task partition that, unlike a raw
# `Threads.@threads` macro, keeps the flat kernel bodies type-stable and exposes
# `min_elems`/`max_tasks`.
#
# Threading is opt-in: every public entry point defaults `parallel = :none`
# (serial). `:auto` enables threading only when `Threads.nthreads() > 1`.
#
# Note: most sparse kernels were de-threaded after benchmarking showed threading
# them 1.4–160× *slower* than serial at 8 threads (per-row/element work is too
# small to amortize task-parallel overhead). Only the embarrassingly-parallel
# kernels that measured faster (matrix-RHS multi-column applies, transpose, and
# hybrid-AMD ordering) still use this seam.

# The `parallel` keyword convention (`_resolve_parallel`) is NOT defined here:
# the single shared copy lives in the parent module Jabr and is imported in
# `Jabr.jl` (see the `import .._resolve_parallel` there).

# ---------------------------------------------------------------------------
# Device-neutral kernel dispatch
# ---------------------------------------------------------------------------
#
# Every kernel launch routes through a compute-device object ([`_launch`](@ref)),
# so a future GPU backend can add a device without changing any call site. The
# CPU device (the task-based runner when threading is on) is the
# default and always available. An unknown device is a loud refusal — never a
# silent CPU fallback, matching Jabr's no-lossy policy.

"""
    AbstractComputeDevice

Supertype of the compute devices a kernel can be launched on.
"""
abstract type AbstractComputeDevice end

"""
    CPUDevice()

The default compute device: kernels run on the CPU, through the task runner
when threading is enabled.
"""
struct CPUDevice <: AbstractComputeDevice end

# The process-wide device override set by `with_device` (`nothing` = CPU).
const _DEVICE_OVERRIDE = Ref{Union{Nothing,AbstractComputeDevice}}(nothing)

"""
    current_device() -> AbstractComputeDevice

The active compute device: [`CPUDevice`](@ref) unless a [`with_device`](@ref)
scope is open.
"""
current_device() = _DEVICE_OVERRIDE[] === nothing ? CPUDevice() : _DEVICE_OVERRIDE[]

"""
    gpu_available() -> Bool

Whether a GPU backend is loaded. Always `false` here: the GPU tier is opt-in and
not part of the base solver stack.
"""
gpu_available() = false

"""
    with_device(f, device) -> result

Run `f()` with `device` as [`current_device`](@ref), restoring the previous
device on exit (including on error).
"""
function with_device(f::F, device::AbstractComputeDevice) where {F}
    prev = _DEVICE_OVERRIDE[]
    _DEVICE_OVERRIDE[] = device
    try
        return f()
    finally
        _DEVICE_OVERRIDE[] = prev
    end
end

# The generic refusal for a device with no launcher; a GPU tier must extend
# `_launch`/`_launch_chunks` (explicit opt-in, never a silent fallback).
function _device_launch_error(device)
    return throw(
        ArgumentError(
            "no kernel launcher for compute device $(typeof(device)); the CPU device " *
            "is the default (`gpu_available() == false` here), and a GPU tier must " *
            "opt in explicitly",
        ),
    )
end

# ---------------------------------------------------------------------------
# Nesting guard
# ---------------------------------------------------------------------------

# A global depth counter so nested parallel regions (e.g. a threaded matrix-RHS
# apply that reaches a threaded kernel) fall back to serial instead of
# oversubscribing threads.
const _PAR_DEPTH = Threads.Atomic{Int}(0)

@inline function _enter_parallel!()
    return Threads.atomic_add!(_PAR_DEPTH, 1) == 0 # COV_EXCL_LINE
end

@inline function _leave_parallel!()
    Threads.atomic_sub!(_PAR_DEPTH, 1) # COV_EXCL_LINE
    return nothing # COV_EXCL_LINE
end

# ---------------------------------------------------------------------------
# Parallel-for
# ---------------------------------------------------------------------------

"""
    _parfor(f, idx, enabled; min_elems = 0, device = current_device())

Apply `f` to each element of `idx` on `device`. The CPU device dispatches to
`the threaded region runner` when `enabled` (and the loop is large enough
and not already inside a parallel region); otherwise it runs a plain serial
loop. `min_elems` skips threading for tiny index sets. An unsupported device
refuses loudly.
"""
function _parfor(f::F, idx::I, enabled::Bool; min_elems::Int=0, device=nothing) where {F,I}
    # `nothing` (the default) is statically the CPU path, so hot kernels stay
    # type-stable; a caller opts into another device by passing it explicitly
    # (e.g. `device = current_device()`).
    device === nothing && return _launch_cpu(f, idx, enabled; min_elems=min_elems)
    return _launch(device, f, idx, enabled; min_elems=min_elems)
end

function _launch_cpu(f::F, idx::I, enabled::Bool; min_elems::Int=0) where {F,I}
    n = length(idx)
    if enabled && n > 1 && n >= min_elems && Threads.nthreads() > 1
        return _parfor_threaded(f, idx) # COV_EXCL_LINE
    end
    return _parfor_serial(f, idx)
end

function _launch(::CPUDevice, f::F, idx::I, enabled::Bool; min_elems::Int=0) where {F,I}
    return _launch_cpu(f, idx, enabled; min_elems=min_elems)
end

function _launch(device::AbstractComputeDevice, f, idx, enabled::Bool; min_elems::Int=0)
    return _device_launch_error(device)
end

# The threaded branch (atomics + try/finally) lives here: reverse-mode AD
# (Mooncake) cannot differentiate try/finally or atomic (llvmcall) intrinsics,
# and this function only executes on the threaded path.
function _parfor_threaded(f::F, idx::I) where {F,I} # COV_EXCL_LINE
    if _enter_parallel!() # COV_EXCL_LINE
        try # COV_EXCL_LINE
            _parfor_raw(f, idx) # COV_EXCL_LINE
        catch err # COV_EXCL_LINE
            while true # COV_EXCL_LINE
                if err isa CompositeException # COV_EXCL_LINE
                    err = first(err.exceptions) # COV_EXCL_LINE
                elseif err isa TaskFailedException # COV_EXCL_LINE
                    err = err.task.exception # COV_EXCL_LINE
                elseif err isa CapturedException # COV_EXCL_LINE
                    err = err.ex # COV_EXCL_LINE
                else # COV_EXCL_LINE
                    throw(err) # COV_EXCL_LINE
                end # COV_EXCL_LINE
            end # COV_EXCL_LINE
        finally
            _leave_parallel!() # COV_EXCL_LINE
        end
        return nothing # COV_EXCL_LINE
    end
    _leave_parallel!() # COV_EXCL_LINE
    return _parfor_serial(f, idx) # COV_EXCL_LINE
end

function _parfor_serial(f::F, idx::I) where {F,I}
    @inbounds for k in eachindex(idx)
        f(idx[k])
    end
    return nothing
end

# The unguarded parallel loop, via the CPU task backend. `foreachindex`
# needs a `Vector` (a `UnitRange` has no KernelAbstractions backend), so non-`Vector`
# index collections are materialized first.
function _parfor_raw(f::F, idx::I) where {F,I}
    @inbounds for k in eachindex(idx)
        f(idx[k])
    end
    return nothing
end

# Number of contiguous chunks for `_parfor_chunks`.
@inline function _nchunks(n::Int, enabled::Bool)
    return (enabled && Threads.nthreads() > 1) ? min(Threads.nthreads(), n) : 1
end

# Partition `1:n` into `nt` contiguous chunks and run `f(t, lo, hi)` per chunk.
# `t` is the *loop index* (1..nt), NOT `Threads.threadid()`, so per-chunk scratch
# (`scratch[t]`) is correct even though Julia tasks are not pinned to threads and
# may migrate. The chunk boundaries match `_nchunks` so a caller allocates exactly
# `nt` scratch slots.
function _parfor_chunks(
    f::F, n::Int, enabled::Bool; min_elems::Int=0, device=nothing
) where {F}
    device === nothing && return _launch_chunks_cpu(f, n, enabled; min_elems=min_elems)
    return _launch_chunks(device, f, n, enabled; min_elems=min_elems)
end

function _launch_chunks_cpu(f::F, n::Int, enabled::Bool; min_elems::Int=0) where {F}
    nt = _nchunks(n, enabled)
    if enabled && nt > 1 && n >= min_elems
        return _parfor_chunks_threaded(f, n, nt) # COV_EXCL_LINE
    end
    f(1, 1, n)
    return nothing
end

function _launch_chunks(
    ::CPUDevice, f::F, n::Int, enabled::Bool; min_elems::Int=0
) where {F}
    return _launch_chunks_cpu(f, n, enabled; min_elems=min_elems)
end

function _launch_chunks(
    device::AbstractComputeDevice, f, n, enabled::Bool; min_elems::Int=0
)
    return _device_launch_error(device)
end

# The threaded branch (atomics + try/finally) lives here (see `_parfor_threaded`).
# The raw `:static` schedule is not composable on Julia 1.12 (it aborts when a
# region is already active), so the chunk loop runs on the task-safe wave-5
# `_run_threaded_region` (Jabr, #1618): `:dynamic` at the top level, the
# same chunks serially for nested/concurrent callers.
function _parfor_chunks_threaded(f::F, n::Int, nt::Int) where {F} # COV_EXCL_LINE
    if _enter_parallel!() # COV_EXCL_LINE
        try # COV_EXCL_LINE
            _run_threaded_region(nt) do t # COV_EXCL_LINE
                lo = ((t - 1) * n) ÷ nt + 1
                hi = (t * n) ÷ nt
                return f(t, lo, hi)
            end
        finally
            _leave_parallel!() # COV_EXCL_LINE
        end
        return nothing # COV_EXCL_LINE
    end
    _leave_parallel!() # COV_EXCL_LINE
    f(1, 1, n) # COV_EXCL_LINE
    return nothing # COV_EXCL_LINE
end
