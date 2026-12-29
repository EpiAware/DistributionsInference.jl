# InferenceAdapters x LoweredDistributions: the fit protocol
# (`parameter_rows`/`reconstruct_rows`) for the lowered phase-type objects.
#
# Rates are the fitted parameters. `ErlangChain`, `Coxian` and `CTMC` report
# one positive `rate_*` row per rate that `LoweredDistributions.with_parameters`
# edits (for a `CTMC`, the transitions that exist: an absent transition stays
# absent), and `reconstruct_rows` passes the flat vector to `with_parameters`
# as `rates`.
#
# A `PhaseType` is fitted through rates too, so that every vector of positive
# rows is a valid sub-generator: `rate_i_j` for each existing off-diagonal
# entry of `S`, `exit_i` for each state that can absorb, and the diagonal is
# minus the row total. The initial weights `alpha_i` are estimated for more
# than one phase and normalised to sum to one when the object is rebuilt.
# The structure (which entries exist) is read from the template. A
# `PhaseTypeDist` has its phase type's rows and a fixed `occurrence` row.
module InferenceAdaptersLoweredDistributionsExt

using LoweredDistributions: LoweredDistributions, CTMC, Coxian, ErlangChain,
    PhaseType, PhaseTypeDist
using InferenceAdapters: InferenceAdapters
import InferenceAdapters: _is_family, _is_plain, parameter_rows,
    reconstruct_rows

_is_plain(::Union{ErlangChain, Coxian, CTMC, PhaseType, PhaseTypeDist}) = true
_is_family(::PhaseTypeDist) = false
InferenceAdapters._has_own_rows(::PhaseTypeDist) = false

# An estimated row under the default prior of its kind.
function _estimated(name::Symbol, value, support)
    row = (name = name, value = value, prior = nothing, support = support)
    return merge(row, (; prior = InferenceAdapters.default_prior(row)))
end

_rate_row(name, value) = _estimated(name, value, (0.0, Inf))

# --- ErlangChain, Coxian, CTMC: one rate per `with_parameters` position ----

_rate_names(e::ErlangChain) = [Symbol(:rate_, s.name) for s in e.stages]
_rate_names(c::Coxian) = [Symbol(:rate_, i) for i in eachindex(c.rates)]

# The existing off-diagonal positions of a matrix, row-major.
function _offdiagonal(Q::AbstractMatrix)
    n = size(Q, 1)
    return [(i, j) for i in 1:n for j in 1:n if i != j && !iszero(Q[i, j])]
end

function _rate_names(m::CTMC)
    return [
        Symbol(:rate_, m.states[i], :_, m.states[j])
            for (i, j) in _offdiagonal(m.Q)
    ]
end

function parameter_rows(l::Union{ErlangChain, Coxian, CTMC})
    rates = LoweredDistributions.parameters(l).rates
    return [_rate_row(n, r) for (n, r) in zip(_rate_names(l), rates)]
end

function reconstruct_rows(
        l::Union{ErlangChain, Coxian, CTMC}, x::AbstractVector
    )
    return LoweredDistributions.with_parameters(l, (; rates = x))
end

# --- PhaseType: initial weights, off-diagonal rates, exit rates --------------

# The states that absorb directly, that is those whose row of `S` sums to less
# than zero by more than rounding.
function _exiting(S::AbstractMatrix)
    return [
        i for i in axes(S, 1)
            if -sum(S[i, :]) > sqrt(eps(float(eltype(S)))) * abs(S[i, i])
    ]
end

# The phases the process can start in. Their weights are fitted when there is
# more than one; a single starting phase has weight one.
_starting(α::AbstractVector) = [i for i in eachindex(α) if !iszero(α[i])]

function parameter_rows(p::PhaseType)
    start = _starting(p.α)
    weights = length(start) == 1 ? NamedTuple[] :
        [_estimated(Symbol(:alpha_, i), p.α[i], (0.0, 1.0)) for i in start]
    rates = [
        _rate_row(Symbol(:rate_, i, :_, j), p.S[i, j])
            for (i, j) in _offdiagonal(p.S)
    ]
    exits = [
        _rate_row(Symbol(:exit_, i), -sum(p.S[i, :])) for i in _exiting(p.S)
    ]
    return vcat(weights, rates, exits)
end

# The entry of `values` at the position of `key` in `keys`, or zero.
function _value_at(keys, values::AbstractVector, key)
    e = findfirst(==(key), keys)
    return e === nothing ? zero(eltype(values)) : values[e]
end

# The failure path stays out of line so the rebuild carries no string building
# (Enzyme treats the throw's captured values as live).
@noinline function _throw_length_mismatch(phases, expected, got)
    throw(
        DimensionMismatch(
            "a PhaseType with $phases phase(s) has $expected estimated " *
                "parameters, got a flat vector of length $got"
        )
    )
end

# The initial weight of phase `i`: zero when it cannot start, one when it is the
# only starting phase, else its fitted weight over the total.
function _initial_weight(start, weights::AbstractVector, total, i)
    e = findfirst(==(i), start)
    e === nothing && return zero(total)
    return isempty(weights) ? one(total) : weights[e] / total
end

function reconstruct_rows(p::PhaseType, x::AbstractVector)
    k = length(p.α)
    start = _starting(p.α)
    off = _offdiagonal(p.S)
    out = _exiting(p.S)
    na = length(start) == 1 ? 0 : length(start)
    n = na + length(off) + length(out)
    length(x) == n || _throw_length_mismatch(k, n, length(x))
    T = eltype(x)
    weights = x[1:na]
    total = na == 0 ? one(T) : sum(weights)
    rates = view(x, (na + 1):(na + length(off)))
    exits = view(x, (na + length(off) + 1):n)
    α = T[_initial_weight(start, weights, total, i) for i in 1:k]
    offdiag = T[
        i == j ? zero(T) : _value_at(off, rates, (i, j))
            for i in 1:k, j in 1:k
    ]
    S = T[
        i == j ? -(sum(view(offdiag, i, :)) + _value_at(out, exits, i)) :
            offdiag[i, j] for i in 1:k, j in 1:k
    ]
    return PhaseType(α, S)
end

# --- PhaseTypeDist: its phase type, with the occurrence fixed ----------------

function parameter_rows(d::PhaseTypeDist)
    occurrence = (
        name = :occurrence, value = d.occurrence, prior = nothing,
        support = (0.0, 1.0),
    )
    return vcat(parameter_rows(d.pt), [occurrence])
end

function reconstruct_rows(d::PhaseTypeDist, x::AbstractVector)
    return PhaseTypeDist(reconstruct_rows(d.pt, x), d.occurrence)
end

end # module InferenceAdaptersLoweredDistributionsExt
