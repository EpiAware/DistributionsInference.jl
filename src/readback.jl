# Raw draws read back by the dotted names of the estimated rows. A chain is read
# in the same way once FlexiChains is loaded, and the chain of a Turing or Wren
# model by that extension. The step from draws to objects (`from_inference`) is
# in `src/inference.jl`.

# Normalise raw sampler draws to a `dim x niter` matrix, checked against the
# object's estimated dimension. Samplers hand draws back either as a
# `dim x niter` matrix or as a `niter`-length vector of `dim`-length vectors.
function _draws_matrix(draws::AbstractMatrix, dim::Int)
    size(draws, 1) == dim || throw(
        DimensionMismatch(
            "draws matrix has $(size(draws, 1)) row(s) but $dim parameter(s) " *
                "are estimated"
        )
    )
    return draws
end

function _draws_matrix(draws::AbstractVector{<:AbstractVector}, dim::Int)
    n = length(draws)
    T = n == 0 ? Float64 : eltype(first(draws))
    mat = Matrix{T}(undef, dim, n)
    for (j, d) in enumerate(draws)
        length(d) == dim || throw(
            DimensionMismatch(
                "draw $j has length $(length(d)) but $dim parameter(s) are " *
                    "estimated"
            )
        )
        mat[:, j] = d
    end
    return mat
end

_draws_matrix(draws, dim::Int) = _malformed_draws(draws)

# A draw outside the range of its parameter is most often one on the
# unconstrained scale, which would be read back as an impossible law.
function _check_draws_in_range(rows, mat)
    for (row, slot) in zip(rows, _row_slots(rows))
        isnothing(row.support) && continue
        lower, upper = row.support
        for i in slot, value in view(mat, i, :)
            lower > value || value > upper || continue
            throw(
                ArgumentError(
                    "a draw of `$(row.name)` is $value, outside its range " *
                        "($lower, $upper). Draws on the unconstrained scale " *
                        "are read with their problem in place of the object, " *
                        "as in `from_inference(prob, draws)`."
                )
            )
        end
    end
    return nothing
end

# A problem reads its own draws, on its own scale.
_parameter_draws(::FitLogDensity, draws) = draws
function _parameter_draws(prob::UnconstrainedLogDensity, draws)
    mat = _draws_matrix(draws, LogDensityProblems.dimension(prob))
    isempty(mat) && return mat
    return stack(z -> first(to_constrained(prob, z)), eachcol(mat))
end

const _Problem = Union{FitLogDensity, UnconstrainedLogDensity}

# A chain read back with a problem in place of its object. It holds the
# parameters themselves, also for an unconstrained problem.
_inner(prob::_Problem) = template(prob)
function reconstruct_rows(prob::_Problem, x::AbstractVector)
    return reconstruct_rows(template(prob), x)
end
const _RawDraws = Union{AbstractMatrix, AbstractVector{<:AbstractVector}}

function _malformed_draws(draws)
    throw(
        ArgumentError(
            "draws must be an AbstractMatrix (dim x niter) or an " *
                "AbstractVector of AbstractVectors (niter draws of " *
                "dim-length vectors); got $(typeof(draws))"
        )
    )
end

# The chain of one part of a larger model, from the FlexiChains extension.
function _part_chain end

_join_name(outer, name) = isempty(outer) ? string(name) : "$outer.$name"

# The name the parameters of `obj` are under: the one asked for, or the only one
# that has them all.
function _part_name(obj, rows, names, prefix)
    candidates = prefix === nothing ?
        _outer_names(names, string(first(rows).name)) : [string(prefix)]
    found = filter(candidates) do outer
        all(row -> _join_name(outer, row.name) in names, rows)
    end
    length(found) == 1 && return only(found)
    isempty(found) && _throw_no_part(obj, rows, names, prefix)
    return _throw_several_parts(obj, found)
end

function _outer_names(names, name)
    inner = "." * name
    outer = [chopsuffix(n, inner) for n in names if endswith(n, inner)]
    name in names && push!(outer, "")
    return sort!(String.(outer))
end

@noinline function _throw_no_part(obj, rows, names, prefix)
    under = prefix === nothing ? "" : " under the prefix `$prefix`"
    throw(
        ArgumentError(
            "the chain does not have every parameter of $(_kind(obj))" *
                "$under. It needs $(join([row.name for row in rows], ", ")) " *
                "and has $(join(sort!(collect(names)), ", "))."
        )
    )
end
@noinline function _throw_several_parts(obj, found)
    shown = [isempty(outer) ? "\"\"" : outer for outer in found]
    throw(
        ArgumentError(
            "the chain has the parameters of $(_kind(obj)) under several " *
                "names: $(join(shown, ", ")). Choose one with `prefix`."
        )
    )
end

# The fallback for a chain argument no typed method matched.
function _wrong_chain_type(f::Symbol, chain)
    throw(
        ArgumentError(
            "`$f` has no method for a chain of type $(typeof(chain)): it " *
                "reads a `FlexiChains.FlexiChain` keyed by the estimated " *
                "rows' dotted names, or a chain of a Turing or Wren model, " *
                "once that package is loaded. Values from an " *
                "optimiser are read with their problem and no reducer, as in " *
                "`from_inference(prob, x)`."
        )
    )
end

@doc "

Build a dotted-name `FlexiChain` from raw sampler draws.

`to_chain(obj, draws; nchains = 1)` keys `draws` by
[`estimated_rows`](@ref)`(obj)`'s dotted `name`s (in [`parameter_rows`](@ref)
order), so the result reads back onto `obj` with
[`from_inference`](@ref).
`draws` is accepted in either raw shape a `LogDensityProblems`-compatible
sampler hands back: a `dim x niter` matrix, or a `niter`-length vector of
`dim`-length vectors, where `dim` is the number of estimated values. An
object estimating nothing (`dim == 0`) still needs `draws` to carry the draw
count — pass a `(0, niter)` matrix or a `niter`-length vector of empty
vectors.
A problem in place of `obj` takes draws on its own scale; see
[`from_inference`](@ref).

`nchains` splits the pooled `niter` draws into that many equal chains,
chain-major: the first `niter / nchains` columns are chain 1, the next
`niter / nchains` are chain 2, and so on. `niter` must be an exact multiple
of `nchains`, checked here — this is the one place that can catch a chain
count and a draw count silently disagreeing. Default `nchains = 1`
treats every column as one chain.

This needs `FlexiChains` loaded.
`public`, not exported: an ordinary caller reaches
[`from_inference`](@ref)
directly on raw draws instead, which build this internally. This function is
for an engine author whose sampler hands back raw draws rather than a chain
of its own (e.g. a `LogDensityProblems`-driven sampler) and needs a
`FlexiChain` keyed by the estimated rows' names.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `draws`: the raw draws, `dim x niter` or a `niter`-vector of `dim`-vectors.

# Keyword Arguments
- `nchains`: the number of chains the pooled columns split into, chain-major
  (default `1`).

# Examples
```jldoctest
using InferenceAdapters, Distributions
using FlexiChains: FlexiChains

struct ChainLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::ChainLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = ChainLeaf(2.0, 1.0)
draws = reshape([2.1, 2.4, 2.0, 2.6], 1, 4)
chain = InferenceAdapters.to_chain(leaf, draws)
FlexiChains.has_parameter(chain, :shape)

# output

true
```

# See also
- [`from_inference`](@ref): the Monte Carlo posterior predictive
  over a chain (or these raw draws directly).
- [`to_parameters`](@ref): the parameters read off the chain.
"
function to_chain(obj, draws; nchains::Int = 1)
    return _as_chain(_draw_columns(obj, draws; nchains))
end
_as_chain(draws) = _extension_required(
    :to_chain, "FlexiChains", "InferenceAdaptersFlexiChainsExt"
)

# The draws of each parameter by name, with a column for each chain. Raw draws
# and chains are both read through this, so the package needs no chain type.
struct _DrawColumns
    niters::Int
    nchains::Int
    columns::Dict{Symbol, Matrix}
end

function _draw_columns(given, draws; nchains::Int = 1)
    obj = _ready(given)
    nchains >= 1 || throw(
        ArgumentError(
            "to_chain: nchains must be >= 1, got $nchains"
        )
    )
    rows = estimated_rows(obj)
    _require_unique_names(:to_chain, rows)
    dim = sum(_row_length, rows; init = 0)
    mat = _draws_matrix(draws, dim)
    _check_draws_in_range(rows, mat)
    total = size(mat, 2)
    niters, remainder = divrem(total, nchains)
    remainder == 0 || throw(
        ArgumentError(
            "to_chain: $total pooled draw(s) is not an exact multiple " *
                "of nchains=$nchains; pass a draws count divisible by " *
                "nchains, or omit nchains to treat every column as one chain"
        )
    )
    columns = Dict{Symbol, Matrix}()
    for (row, slot) in zip(rows, _row_slots(rows))
        draws = [_read_slot(col, slot, _row_size(row)) for col in eachcol(mat)]
        columns[row.name] = reshape(draws, niters, nchains)
    end
    return _DrawColumns(niters, nchains, columns)
end
function _draw_columns(prob::_Problem, draws; kwargs...)
    return _draw_columns(
        template(prob), _parameter_draws(prob, draws); kwargs...
    )
end

function _chain_column(draws::_DrawColumns, name::Symbol)
    haskey(draws.columns, name) ||
        throw(ArgumentError("parameter $(repr(name)) not found in chain"))
    return draws.columns[name]
end

# The number of draws pooled across every chain. `vec` flattens the columns
# chain by chain.
_pooled_ndraws(draws::_DrawColumns) = draws.niters * draws.nchains

# Rebuild one object per pooled draw index in `idx`, shared by
# `from_inference`.
# Materialises each estimated row's column once, so this stays O(niter)
# rather than re-extracting every column per draw.
function _reconstruct_pooled(given, chain::_DrawColumns, idx)
    obj = _ready(given)
    rows = estimated_rows(obj)
    cols = [vec(_chain_column(chain, row.name)) for row in rows]
    return [
        reconstruct_rows(obj, _flatten([col[i] for col in cols])) for i in idx
    ]
end
