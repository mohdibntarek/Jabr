# Learned sparse-Cholesky method selector: flat-array GBDT inference and
# serialization. The default models are generated into
# `cholesky_serial_model.jl` / `cholesky_parallel_model.jl` by
# `benchmark/cholesky_selector/train_selector.jl`.

using TOML: TOML

# ForwardDiff is an optional (weak) dependency.  The extension
# `JabrForwardDiffExt` adds a method for `_is_dual_type` when ForwardDiff is
# loaded; without it, every element type takes the regular float model.  The
# hook keeps the selector usable with no ForwardDiff installed and preserves
# the dual-eltype routing when it is loaded.
@inline _is_dual_type(::Type) = false
@inline _selector_mode(A::AbstractMatrix) = _is_dual_type(eltype(A)) ? :dual : :float

"""
    SelectorHead

Flat-array GBDT head. Trees are stored in a single node pool; `roots[class_offsets[k]:class_offsets[k+1]-1]`
are the trees that contribute to class `k`. A leaf has `feature == 0`.
"""
struct SelectorHead
    class_names::Vector{Symbol}
    base::Vector{Float32}
    class_offsets::Vector{Int32}
    roots::Vector{Int32}
    feature::Vector{Int16}
    threshold::Vector{Float32}
    left::Vector{Int32}
    right::Vector{Int32}
    value::Vector{Float32}
end

"""
    SelectorModel

A serial or parallel method selector: the scalar four-way argmin head plus the
optional binary blocked-vs-scalar head.
"""
struct SelectorModel
    version::Int
    feature_hash::UInt64
    feature_names::Vector{Symbol}
    parallel::Bool
    scalar::SelectorHead
    blocked::Union{Nothing,SelectorHead}
    blocked_feature_hash::UInt64
    blocked_feature_names::Vector{Symbol}
end

# FNV-1a over the feature names. The model refuses to run when the contract
# changes, rather than silently feeding it the wrong columns.
function selector_feature_hash(names)
    h = UInt64(0xcbf29ce484222325)
    for name in names
        for b in codeunits(String(name))
            h = (h ⊻ UInt64(b)) * UInt64(0x100000001b3)
        end
        h = (h ⊻ UInt64(0xff)) * UInt64(0x100000001b3)
    end
    return h
end

const SELECTOR_FEATURE_HASH = selector_feature_hash(SELECTOR_FEATURE_NAMES)
const SELECTOR_BLOCKED_FEATURE_HASH = selector_feature_hash(BLOCKED_FEATURE_NAMES)

# Deviate from the analytic heuristic only when the learned model is at least
# this confident (log10-time margin between the best and second-best backend).
const SELECTOR_MIN_MARGIN = 0.1
const SELECTOR_MIN_MARGIN_SERIAL = 0.4
const SELECTOR_MIN_MARGIN_PARALLEL = 0.1
@inline _selector_min_margin(parallel::Bool) =
    parallel ? SELECTOR_MIN_MARGIN_PARALLEL : SELECTOR_MIN_MARGIN_SERIAL
# Require a predicted log10-time advantage over the analytic heuristic before
# deviating from it. Classification heads already express this through their
# probability gap, so the default gain requirement is zero.
const SELECTOR_MIN_GAIN = 0.0

# `include` the generated defaults. They define `nothing` until the training
# script writes real models, which keeps the package usable before the first
# dataset run and when the model is disabled explicitly.
include("cholesky_serial_model.jl")
include("cholesky_parallel_model.jl")
include("cholesky_dual_serial_model.jl")
include("cholesky_dual_parallel_model.jl")

# Optional externally supplied model (experiments / re-fitting without a
# package rebuild). The embedded model is the zero-I/O default.
const _EXTERNAL_SELECTOR_LOCK = ReentrantLock()
const _EXTERNAL_SELECTOR_PATH = Ref{String}("")
const _EXTERNAL_SELECTOR_MODEL = Ref{Union{Nothing,SelectorModel}}(nothing)

function _selector_disabled()
    v = lowercase(get(ENV, "JABR_CHOLESKY_SELECTOR_DISABLE", "0"))
    return v in ("1", "true", "yes", "on")
end

function _embedded_selector(parallel::Bool, mode::Symbol=:float)
    if mode === :dual
        return parallel ? CHOLESKY_SELECTOR_DUAL_PARALLEL : CHOLESKY_SELECTOR_DUAL_SERIAL
    end
    return parallel ? CHOLESKY_SELECTOR_PARALLEL : CHOLESKY_SELECTOR_SERIAL
end

function _load_external_selector(path::String)
    lock(_EXTERNAL_SELECTOR_LOCK) do
        if _EXTERNAL_SELECTOR_PATH[] != path
            isfile(path) ||
                throw(ArgumentError("JABR_CHOLESKY_SELECTOR: model file not found: $path"))
            # A corrupt artifact throws here instead of silently falling back.
            _EXTERNAL_SELECTOR_MODEL[] = load_selector_model(path)
            _EXTERNAL_SELECTOR_PATH[] = path
        end
        return _EXTERNAL_SELECTOR_MODEL[]
    end
end

function _valid_selector(m, parallel::Bool)
    m isa SelectorModel || return nothing
    m.parallel == parallel || return nothing
    m.feature_hash == SELECTOR_FEATURE_HASH || return nothing
    m.feature_names == collect(SELECTOR_FEATURE_NAMES) || return nothing
    return m
end

"""
    selector_model(parallel::Bool) -> Union{SelectorModel,Nothing}

Return the embedded selector for the requested execution mode, or a model loaded
from `JABR_CHOLESKY_SELECTOR` when that environment variable is set. Returns
`nothing` when selection is disabled or the artifact does not match the current
feature contract; callers then use the analytic fallback heuristic.
"""
function selector_model(parallel::Bool; mode::Symbol=:float)
    _selector_disabled() && return nothing
    path = get(ENV, "JABR_CHOLESKY_SELECTOR", "")
    m = isempty(path) ? _embedded_selector(parallel, mode) : _load_external_selector(path)
    return _valid_selector(m, parallel)
end

@inline function _tree_predict(head::SelectorHead, root::Int, x)
    i = root
    @inbounds while head.feature[i] != 0
        f = Int(head.feature[i])
        i = x[f] <= head.threshold[i] ? Int(head.left[i]) : Int(head.right[i])
    end
    @inbounds return head.value[i]
end

@inline function _class_score(head::SelectorHead, k::Int, x)
    @inbounds s = head.base[k]
    @inbounds for t in head.class_offsets[k]:(head.class_offsets[k + 1] - 1)
        s += _tree_predict(head, Int(head.roots[t]), x)
    end
    return s
end

# Four-way argmin, unrolled so the hot path does not allocate a score vector.
@inline function _scalar_decision(head::SelectorHead, x)
    n = length(head.class_names)
    s1 = n >= 1 ? _class_score(head, 1, x) : typemax(Float32)
    s2 = n >= 2 ? _class_score(head, 2, x) : typemax(Float32)
    s3 = n >= 3 ? _class_score(head, 3, x) : typemax(Float32)
    s4 = n >= 4 ? _class_score(head, 4, x) : typemax(Float32)
    best = 1
    bs = s1
    if s2 < bs
        best = 2
        bs = s2
    end
    if s3 < bs
        best = 3
        bs = s3
    end
    if s4 < bs
        best = 4
        bs = s4
    end
    second = typemax(Float32)
    s1 > bs && (second = min(second, s1))
    s2 > bs && (second = min(second, s2))
    s3 > bs && (second = min(second, s3))
    s4 > bs && (second = min(second, s4))
    return (head.class_names[best], bs, second - bs, (s1, s2, s3, s4))
end

@inline function _blocked_decision(head::SelectorHead, x)
    s_scalar = _class_score(head, 1, x)
    s_blocked = _class_score(head, 2, x)
    return s_blocked > s_scalar
end

"""
    selector_decide(model, x) -> (method, predicted_score, margin, scores)

Scalar decision for a feature vector. The head is trained either on log10 time
(lower is better) or on negative class membership (also lower is better), so the
decision is always the argmin. `margin` is the score gap to the second-best
backend (large means confident); `scores` is the fixed four-tuple of class
scores.
"""
function selector_decide(model::SelectorModel, x)
    return _scalar_decision(model.scalar, x)
end

# --- integration helpers ---------------------------------------------------

# Choose one of the scalar backends. Returns `nothing` when the model is
# unavailable or the feature contract does not match.
function _learned_scalar_method(
    S::SparseMatrixCSC,
    sym::SymbolicFactor,
    parallel::Bool;
    relaxed::Bool=false,
    mode::Symbol=_selector_mode(S),
)
    model = selector_model(parallel; mode=mode)
    model === nothing && return nothing
    heuristic = _auto_method(sym, parallel, false)
    nt = parallel ? Threads.nthreads() : 1
    x = selector_features(S, sym; relaxed=relaxed, nthreads=nt, heuristic=heuristic)
    method, _, margin, scores = selector_decide(model, x)
    method in (:simplicial, :ngpeyton, :baspacho, :mtl5) || return nothing
    margin < _selector_min_margin(parallel) && return nothing
    hi = findfirst(==(heuristic), model.scalar.class_names)
    if hi !== nothing
        best_i = findfirst(==(method), model.scalar.class_names)
        gain = best_i === nothing ? 0.0 : Float64(scores[hi] - scores[best_i])
        gain < SELECTOR_MIN_GAIN && return nothing
    end
    return method
end

# Binary blocked decision. Returns `nothing` when there is no usable blocked
# head, so the caller can fall back to `_blocked_worthwhile`.
function _learned_blocked_decision(
    S::SparseMatrixCSC,
    symn::SymbolicFactor,
    b::Int,
    parallel::Bool;
    mode::Symbol=_selector_mode(S),
)
    model = selector_model(parallel; mode=mode)
    model === nothing && return nothing
    head = model.blocked
    head === nothing && return nothing
    model.blocked_feature_hash == SELECTOR_BLOCKED_FEATURE_HASH || return nothing
    model.blocked_feature_names == collect(BLOCKED_FEATURE_NAMES) || return nothing
    nt = parallel ? Threads.nthreads() : 1
    x = selector_blocked_features(S, symn, b; nthreads=nt)
    return _blocked_decision(head, x)
end

# --- serialization ---------------------------------------------------------

function _head_to_dict(h::SelectorHead)
    return Dict{String,Any}(
        "class_names" => String.(h.class_names),
        "base" => collect(h.base),
        "class_offsets" => collect(h.class_offsets),
        "roots" => collect(h.roots),
        "feature" => collect(h.feature),
        "threshold" => collect(h.threshold),
        "left" => collect(h.left),
        "right" => collect(h.right),
        "value" => collect(h.value),
    )
end

function _head_from_dict(d)
    return SelectorHead(
        Symbol.(d["class_names"]),
        Float32.(d["base"]),
        Int32.(d["class_offsets"]),
        Int32.(d["roots"]),
        Int16.(d["feature"]),
        Float32.(d["threshold"]),
        Int32.(d["left"]),
        Int32.(d["right"]),
        Float32.(d["value"]),
    )
end

"""
    save_selector_model(model, path)

Write the model as a stable, human-readable TOML artifact.
"""
function save_selector_model(model::SelectorModel, path::AbstractString)
    d = Dict{String,Any}(
        "version" => model.version,
        "feature_hash" => string(model.feature_hash),
        "feature_names" => String.(model.feature_names),
        "parallel" => model.parallel,
        "scalar" => _head_to_dict(model.scalar),
        "blocked_feature_hash" => string(model.blocked_feature_hash),
        "blocked_feature_names" => String.(model.blocked_feature_names),
    )
    model.blocked !== nothing && (d["blocked"] = _head_to_dict(model.blocked))
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        return TOML.print(io, d)
    end
    return path
end

"""
    load_selector_model(path) -> SelectorModel

Read a model written by [`save_selector_model`](@ref). A missing or malformed
file throws; callers that want a fallback use [`selector_model`](@ref).
"""
function load_selector_model(path::AbstractString)
    d = TOML.parsefile(path)
    blocked = haskey(d, "blocked") ? _head_from_dict(d["blocked"]) : nothing
    return SelectorModel(
        Int(d["version"]),
        parse(UInt64, string(d["feature_hash"])),
        Symbol.(d["feature_names"]),
        Bool(d["parallel"]),
        _head_from_dict(d["scalar"]),
        blocked,
        parse(UInt64, string(d["blocked_feature_hash"])),
        Symbol.(d["blocked_feature_names"]),
    )
end
