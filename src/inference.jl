# The posterior-output API: turn a fitted chain (or raw draws) back into a
# reconstructed object. This is the only chain-to-object readback the package
# has. `inference_to_distribution` is one verb with three results: the
# `MixtureModel` over draws (no reduction), the plug-in point estimate (a
# reduction), and the vector of every draw (`each = true`). Only the mixture
# needs `reconstruct(obj, x)` to return a `Distribution`, since mixing
# non-distributions is meaningless. `chain` also accepts a raw `dim x ndraws`
# matrix or a vector of `dim`-length vectors (with an `nchains` keyword),
# built into a `FlexiChain` via `draws_to_chain` and dispatched on again.

# An explicit range/vector selection must fall inside the pooled range: the
# whole point of documenting the chain-major trap is that a caller ends up
# hand-writing indices after reading it, and that is exactly the caller who
# needs a directed error rather than a raw `BoundsError` two frames into
# column indexing. `extrema` is a single O(length) pass (O(1) for a range),
# and reports the actual out-of-range value reached, not just "somewhere
# out of bounds". Emptiness is not a bounds problem and is handled
# separately (by the callers that require a nonempty selection).
function _check_pooled_bounds(n::Int, idx)
    isempty(idx) && return nothing
    lo, hi = extrema(idx)
    lo >= 1 || throw(
        ArgumentError(
            "draws index $lo is out of range: pooled draw indices run 1:$n " *
                "(indices below 1, including 0 and negative indices, are not " *
                "valid — there is no wraparound-from-the-end indexing here)"
        )
    )
    hi <= n || throw(
        ArgumentError(
            "draws index $hi is out of range: the pooled draw count is $n, " *
                "so valid indices run 1:$n"
        )
    )
    return nothing
end

# The `draws` keyword: `nothing` (every draw), an `AbstractRange` or
# `AbstractVector{<:Integer}` of exact pooled indices, or an `Integer` number
# of draws sampled at random from the pooled set (without replacement).
# Deliberately no predicate form: `findall` expresses that over the pooled
# range directly, and the old predicate branch in `_draw_indices` is exactly
# where a pooled-range bug once lived.
_resolve_pooled_draws(n::Int, ::Nothing, ::Any) = 1:n

function _resolve_pooled_draws(n::Int, draws::AbstractRange{<:Integer}, ::Any)
    _check_pooled_bounds(n, draws)
    return draws
end

function _resolve_pooled_draws(
        n::Int, draws::AbstractVector{<:Integer}, ::Any
    )
    _check_pooled_bounds(n, draws)
    return draws
end

function _resolve_pooled_draws(n::Int, k::Integer, rng)
    0 <= k <= n || throw(
        ArgumentError(
            "draws=$k requests more draws than the $n pooled across every " *
                "chain; pass an Integer no greater than the pooled draw count, or " *
                "an explicit index selection"
        )
    )
    # `randperm` allocates a length-n permutation regardless of k, rather
    # than a partial without-replacement sample. n is the pooled draw
    # count (thousands at most in practice) and reconstruct(obj, x) below
    # dominates the cost by 1-2 orders of magnitude even at k << n, so the
    # simpler, well-tested stdlib primitive wins over a hand-rolled partial
    # shuffle here.
    return sort!(Random.randperm(rng, n)[1:k])
end

function _resolve_pooled_draws(n::Int, draws, ::Any)
    throw(
        ArgumentError(
            "draws must be `nothing` (every draw), an `AbstractRange` or " *
                "`AbstractVector{<:Integer}` of pooled draw indices, or an " *
                "`Integer` number of draws to sample at random; got " *
                "$(typeof(draws))"
        )
    )
end

# `inference_to_distribution` (both the mixture and the plug-in forms) needs
# at least one draw: a `MixtureModel` over zero components fails inside
# Distributions.jl naming neither this function nor the cause, and a
# `summary` over an empty collection either errors unhelpfully or (`mean`)
# silently returns `NaN`. `k = 0` and `draws = <empty vector>` both resolve
# to an empty selection, so this is checked on the resolved selection, not
# on the `draws` argument's own emptiness. The `each = true` form
# deliberately has no such guard: an empty selection there is a legitimate
# empty `Vector` result.
function _require_nonempty_selection(f::Symbol, idx)
    isempty(idx) && throw(
        ArgumentError(
            "`$f` needs at least one selected draw; the resolved `draws` " *
                "selection is empty. Use `each = true` if an empty " *
                "result is what you want."
        )
    )
    return idx
end

# Reduce each estimated row's selected draws by `summary`, then `reconstruct`
# once: the plug-in used by the 3-argument `inference_to_distribution`.
function _reconstruct_summary(obj, chain::FlexiChains.FlexiChain, summary, idx)
    rows = estimated_rows(obj)
    isempty(rows) && return reconstruct(obj, Float64[])
    vals = [summary(vec(_chain_column(chain, row.name))[idx]) for row in rows]
    return reconstruct(obj, vals)
end

# Only the 2-argument `inference_to_distribution` (the `MixtureModel` form)
# needs `reconstruct(obj, x)` to return a `Distribution`: mixing
# non-distributions has no sensible meaning. the `each = true` and
# plug-in (summarise-then-reconstruct) forms are generic, exactly as
# `reconstruct` itself is — this is the one check, naming the actual eltype
# reached.
function _require_distribution_eltype(f::Symbol, dists::AbstractVector)
    eltype(dists) <: Distributions.Distribution && return dists
    throw(
        ArgumentError(
            "`$f` needs `reconstruct(obj, x)` to return a `Distribution`; got " *
                "element type $(eltype(dists)). Use `each = true` " *
                "instead when the reconstructed object is not a `Distribution`."
        )
    )
end

@doc "

Read a fitted chain back onto the template object.

`inference_to_distribution(obj, result, reduction = nothing; draws, rng, each)`
reconstructs `obj` at the posterior draws held in `result`.
Three results share this one verb, picked by the keyword and the optional
`reduction`:

- `inference_to_distribution(obj, result)`: the equal-weight `MixtureModel`
  over the selected draws, one [`reconstruct`](@ref)`(obj, x)` per draw.
  This is the Monte Carlo posterior predictive distribution and needs
  `reconstruct` to return a `Distribution`, since mixing other objects has no
  meaning.
- `inference_to_distribution(obj, result, reduction)`: the plug-in point
  estimate.
  Each estimated row's selected draws are reduced by `reduction` (for example
  `mean` or `median`) and `obj` is reconstructed once at the reduced values.
  This works for any fittable object.
- `inference_to_distribution(obj, result; each = true)`: the `Vector` of every
  selected draw reconstructed, with no mixing.
  The reconstructed element need not be a `Distribution`.
  `each = true` takes no `reduction`, and passing one is an `ArgumentError`.

`result` is a dotted-name `FlexiChain`, a `VarName`-keyed chain (once
`DynamicPPL` is loaded, or `Wren` for the `VNChain` `Wren.nuts` returns), or raw
draws with no chain of their own: a `dim x ndraws` matrix or an
`ndraws`-length vector of `dim`-length vectors, built into a chain through
[`draws_to_chain`](@ref).
An object that estimates nothing has no draws to read, and is an
`ArgumentError`.

`inference_to_dist` is an alias for this function.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `result`: the chain (or raw draws) to read from.
- `reduction`: `nothing` for the mixture, or a function reducing a vector of
  draws to one value (default `nothing`).

# Keyword Arguments
- `draws`: which pooled draws to keep; see \"The `draws` keyword\" below.
- `each`: return the vector of every selected draw reconstructed
  (default `false`).
- `nchains`: raw-draws form only; splits the pooled columns into this many
  equal chains, chain-major (default `1`).
- `rng`: the random-number generator used when `draws` is an `Integer`
  (default `Random.default_rng()`).

An unknown keyword is an `ArgumentError` naming it and the valid set.

# The `draws` keyword

Every chain this reads pools its iterations across every chain it carries,
**chain-major**: chain 1 occupies the first `niters` pooled entries, chain 2
occupies the next `niters`, and so on.
`draws = 1:200` on a chain with 4 chains of 2000 iterations each returns 200
draws from chain 1 only.
It looks like a subsample of the whole run and is not.

- `nothing` (default): every pooled draw.
- an `AbstractRange` or `AbstractVector{<:Integer}`: exactly those pooled
  indices, in the chain-major order above.
  Every index must fall within `1:n` (`n` the pooled draw count).
  An out-of-range index (including `0` or negative: there is no
  wraparound-from-the-end indexing here) raises an `ArgumentError` naming `n`
  and the offending index.
- an `Integer` `n`: `n` draws sampled at random from the whole pooled set, so
  this, not a range, is the way to get \"some draws\" that span every chain.
  `0 <= n <= (the pooled draw count)`, checked the same way.

An empty selection (`draws = 0`, or an empty range or vector) is allowed with
`each = true` and returns an empty `Vector`.
The mixture and the plug-in refuse an empty selection, since a
`MixtureModel` over zero components and a reduction over an empty collection
have no sensible answer.

# Examples
```jldoctest
using DistributionsInference, Distributions
using FlexiChains: FlexiChain, Parameter

struct ReadbackLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::ReadbackLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function DistributionsInference.reconstruct(d::ReadbackLeaf, x::AbstractVector)
    return Gamma(x[1], d.scale)
end

leaf = ReadbackLeaf(2.0, 1.0)
draws = [2.1, 2.4, 2.0, 2.6]
chain = FlexiChain{Symbol}(
    4, 1, Dict(Parameter(:shape) => reshape(draws, 4, 1)))

mixture = inference_to_distribution(leaf, chain)
plugin = inference_to_distribution(leaf, chain, median)
each_draw = inference_to_distribution(leaf, chain; each = true)
(length(components(mixture)), shape(plugin), length(each_draw))

# output

(4, 2.25, 4)
```

# See also
- [`inference_to_parameters`](@ref): the exact parameter draws, with no
  `reconstruct`.
- [`inference_to_parameter_distribution`](@ref): the joint Gaussian
  approximation to the posterior.
- [`draws_to_chain`](@ref): the raw-draws-to-chain step.
"
function inference_to_distribution(
        obj, chain::FlexiChains.FlexiChain, reduction = nothing;
        draws = nothing, rng = Random.default_rng(), each::Bool = false,
        kwargs...
    )
    _check_keywords(:inference_to_distribution, kwargs, (:draws, :rng, :each))
    _require_estimated(:inference_to_distribution, obj)
    idx = _resolve_pooled_draws(_pooled_ndraws(chain), draws, rng)
    if each
        reduction === nothing || throw(
            ArgumentError(
                "`inference_to_distribution` with `each = true` returns one " *
                    "object per draw and takes no reduction; got `$reduction`"
            )
        )
        return _reconstruct_pooled(obj, chain, idx)
    end
    _require_nonempty_selection(:inference_to_distribution, idx)
    if reduction === nothing
        dists = _reconstruct_pooled(obj, chain, idx)
        _require_distribution_eltype(:inference_to_distribution, dists)
        return Distributions.MixtureModel(dists)
    end
    return _reconstruct_summary(obj, chain, reduction, idx)
end

function inference_to_distribution(obj, chain, reduction = nothing; kwargs...)
    return _wrong_chain_type(:inference_to_distribution, chain)
end

function inference_to_distribution(
        obj, raw::Union{AbstractMatrix, AbstractVector{<:AbstractVector}},
        reduction = nothing;
        draws = nothing, nchains::Int = 1, rng = Random.default_rng(),
        each::Bool = false, kwargs...
    )
    _check_keywords(
        :inference_to_distribution, kwargs, (:draws, :nchains, :rng, :each)
    )
    return inference_to_distribution(
        obj, draws_to_chain(obj, raw; nchains = nchains), reduction;
        draws = draws, rng = rng, each = each
    )
end

@doc "

Alias for [`inference_to_distribution`](@ref).

`inference_to_dist` is the same function under a shorter name: the binding is
identical, so every method, keyword and result is the same.
Use whichever reads better at the call site; the full name is the canonical one.

# Arguments
- `args...`: the arguments of [`inference_to_distribution`](@ref), unchanged.

# Keyword Arguments
- `kwargs...`: the keywords of [`inference_to_distribution`](@ref), unchanged.

# Examples
```jldoctest
using DistributionsInference

inference_to_dist === inference_to_distribution

# output

true
```
"
const inference_to_dist = inference_to_distribution

# A duplicate dotted name would collide in the returned `NamedTuple`.
function _require_unique_parameter_names(f::Symbol, names::Tuple)
    length(names) == length(Set(names)) && return names
    counts = Dict{Symbol, Int}()
    for n in names
        counts[n] = get(counts, n, 0) + 1
    end
    dupes = [n for (n, c) in counts if c > 1]
    throw(
        ArgumentError(
            "`$f` needs unique estimated parameter names; parameter_rows(obj) " *
                "gives duplicate dotted name(s) $(dupes)"
        )
    )
end

@doc "

Exact posterior draws, keyed by an object's dotted parameter names.

`inference_to_parameters(obj, chain; draws = nothing)` reads `chain` (pooled
across every chain it carries, exactly as [`inference_to_distribution`](@ref)
does) and returns a `NamedTuple` keyed by [`estimated_rows`](@ref)`(obj)`'s
dotted `name`s, one entry per row, each an exact vector of that row's
selected draws.
There is no summary and no [`reconstruct`](@ref): the values are read
straight off `chain`.
[`inference_to_distribution`](@ref) needs `reconstruct(obj, x)` to run before
its result is any use, so it does not hand back the parameter draws
themselves.

A `NamedTuple` of equal-length vectors already satisfies the Tables.jl
column-table interface structurally (every column an `AbstractVector`, every
column the same length), so `DataFrame(result)` (or any other Tables.jl
consumer) works with **no Tables.jl dependency** on this package's part.
The interface is the promise, not a wrapper type this package defines.

`chain` also accepts raw draws with no chain of their own; see
[`inference_to_distribution`](@ref) for the accepted forms and the
`nchains` keyword.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `chain`: the chain (or raw draws) to read from.

# Keyword Arguments
- `draws`: which pooled draws to keep; see
  [`inference_to_distribution`](@ref) for the four accepted forms and the
  chain-major pooling caveat.
- `nchains`: raw-draws form only (default `1`).
- `rng`: used when `draws` is an `Integer` (default `Random.default_rng()`).

An object that estimates nothing ([`estimated_rows`](@ref)`(obj)` empty) has
no draws to read, and is an `ArgumentError`.
Two estimated rows sharing a dotted `name` are refused with an `ArgumentError`
naming the duplicate.

# Examples
```jldoctest
using DistributionsInference, Distributions
using FlexiChains: FlexiChain, Parameter

struct ParameterLeaf
    shape::Float64
    scale::Float64
end

function DistributionsInference.parameter_rows(d::ParameterLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = ParameterLeaf(2.0, 1.0)
draws = [2.1, 2.4, 2.0, 2.6]
chain = FlexiChain{Symbol}(
    4, 1, Dict(Parameter(:shape) => reshape(draws, 4, 1)))
inference_to_parameters(leaf, chain)

# output

(shape = [2.1, 2.4, 2.0, 2.6],)
```

# See also
- [`inference_to_parameter_distribution`](@ref): the joint Gaussian
  approximation fitted to these same draws, on the unconstrained scale.
- [`inference_to_distribution`](@ref): the reconstructed-object analogue of
  this function.
"
function inference_to_parameters(
        obj, chain::FlexiChains.FlexiChain;
        draws = nothing, rng = Random.default_rng(), kwargs...
    )
    _check_keywords(:inference_to_parameters, kwargs, (:draws, :rng))
    _require_estimated(:inference_to_parameters, obj)
    idx = _resolve_pooled_draws(_pooled_ndraws(chain), draws, rng)
    rows = estimated_rows(obj)
    names = Tuple(row.name for row in rows)
    _require_unique_parameter_names(:inference_to_parameters, names)
    vals = Tuple(vec(_chain_column(chain, row.name))[idx] for row in rows)
    return NamedTuple{names}(vals)
end

function inference_to_parameters(obj, chain; kwargs...)
    return _wrong_chain_type(:inference_to_parameters, chain)
end

function inference_to_parameters(
        obj, raw::Union{AbstractMatrix, AbstractVector{<:AbstractVector}};
        draws = nothing, nchains::Int = 1, rng = Random.default_rng(), kwargs...
    )
    _check_keywords(:inference_to_parameters, kwargs, (:draws, :nchains, :rng))
    return inference_to_parameters(
        obj, draws_to_chain(obj, raw; nchains = nchains);
        draws = draws, rng = rng
    )
end
