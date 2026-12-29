# The posterior-output API: turn a fitted chain (or raw draws) back into a
# reconstructed object. This is the only chain-to-object readback the package
# has. `from_inference` is one verb with three results: the
# `MixtureModel` over draws (no reduction), the plug-in point estimate (a
# reduction), and the vector of every draw (`each = true`). Only the mixture
# needs `reconstruct_rows(obj, x)` to return a `Distribution`, since mixing
# non-distributions is meaningless. `chain` also accepts a raw `dim x ndraws`
# matrix or a vector of `dim`-length vectors (with an `nchains` keyword),
# built into a `FlexiChain` via `to_chain` and dispatched on again.

# An explicit range or vector selection must fall inside the pooled range. An
# empty one is handled by the callers that need at least one draw.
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
# range directly.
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
                "chain; pass an Integer no greater than the pooled draw " *
                "count, or an explicit index selection"
        )
    )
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

# `from_inference` (both the mixture and the plug-in forms) needs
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

# Reduce each estimated row's selected draws by `summary`, then
# `reconstruct_rows` once: the plug-in used by the 3-argument
# `from_inference`.
function _reconstruct_summary(given, chain::_DrawColumns, summary, idx)
    obj = _ready(given)
    rows = estimated_rows(obj)
    vals = [
        _summarise(summary, vec(_chain_column(chain, row.name))[idx])
            for row in rows
    ]
    return reconstruct_rows(obj, _flatten(vals))
end

_summarise(summary, draws) = summary(draws)
# The draws of an array are reduced element by element.
function _summarise(summary, draws::AbstractVector{<:AbstractArray})
    return [
        summary([draw[i] for draw in draws]) for i in eachindex(first(draws))
    ]
end

# Only the 2-argument `from_inference` (the `MixtureModel` form)
# needs `reconstruct_rows(obj, x)` to return a `Distribution`: mixing
# non-distributions has no sensible meaning. The `each = true` and
# plug-in (summarise-then-reconstruct_rows) forms are generic, exactly as
# `reconstruct_rows` itself is — this is the one check, naming the actual
# eltype reached.
function _require_distribution_eltype(f::Symbol, dists::AbstractVector)
    eltype(dists) <: Distributions.Distribution && return dists
    throw(
        ArgumentError(
            "`$f` needs `reconstruct_rows(obj, x)` to return a " *
                "`Distribution`; " *
                "got element type $(eltype(dists)). Use `each = true` " *
                "instead when the reconstructed object is not a " *
                "`Distribution`."
        )
    )
end

@doc "

Read a fitted chain back onto the template object.

`from_inference(obj, result, reduction = nothing; draws, rng, each)`
reconstructs `obj` at the posterior draws held in `result`.
Three results share this one verb, picked by the keyword and the optional
`reduction`:

- `from_inference(obj, result)`: the equal-weight `MixtureModel`
  over the selected draws, one [`reconstruct_rows`](@ref)`(obj, x)` per draw.
  This is the Monte Carlo posterior predictive distribution and needs
  `reconstruct_rows` to return a `Distribution`, since mixing other objects has
  no meaning.
- `from_inference(obj, result, reduction)`: the plug-in point
  estimate.
  Each estimated row's selected draws are reduced by `reduction` (for example
  `mean` or `median`) and `obj` is reconstructed once at the reduced values.
  This works for any fittable object.
- `from_inference(obj, result; each = true)`: the `Vector` of every
  selected draw reconstructed, with no mixing.
  The reconstructed element need not be a `Distribution`.
  `each = true` takes no `reduction`, and passing one is an `ArgumentError`.

`result` is a dotted-name `FlexiChain`, a `VarName`-keyed chain (once
`DynamicPPL` is loaded, or `Wren` for the `VNChain` `Wren.nuts` returns), or raw
draws with no chain of their own: a `dim x ndraws` matrix or an
`ndraws`-length vector of `dim`-length vectors, built into a chain through
[`to_chain`](@ref).
Raw draws from a sampler run on a problem are read with that problem in place
of `obj`, as in `from_inference(prob, draws)`.
They are taken on its own scale, so those of
`to_logdensity(obj, data; unconstrained = true)` are mapped back first.
A raw draw outside the range of its parameter is an `ArgumentError`.
The chain of a larger model is read for the parameters of `obj` alone, whatever
name they are under.
Where several parts have the same parameters, `prefix` chooses one.
An object that estimates nothing has no draws to read, and is an
`ArgumentError`.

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
- `prefix`: `VarName`-keyed chains only; the name `obj` has in a larger model,
  as `:delay` for `delay.shape` (default: the only one that fits).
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
using InferenceAdapters, Distributions
using InferenceAdapters: from_inference
using FlexiChains: FlexiChain, Parameter

struct ReadbackLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::ReadbackLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

function InferenceAdapters.reconstruct_rows(
        d::ReadbackLeaf, x::AbstractVector
    )
    return Gamma(x[1], d.scale)
end

leaf = ReadbackLeaf(2.0, 1.0)
draws = [2.1, 2.4, 2.0, 2.6]
chain = FlexiChain{Symbol}(
    4, 1, Dict(Parameter(:shape) => reshape(draws, 4, 1)))

mixture = from_inference(leaf, chain)
plugin = from_inference(leaf, chain, median)
each_draw = from_inference(leaf, chain; each = true)
(length(components(mixture)), shape(plugin), length(each_draw))

# output

(4, 2.25, 4)
```

# See also
- [`to_parameters`](@ref): the exact parameter draws, with no
  `reconstruct_rows`.
- [`to_parameter_distribution`](@ref): the joint posterior as one
  law, to pass on to another fit.
- [`to_chain`](@ref): the raw-draws-to-chain step.
- `from_inference(prob, values)`: the same for the answer of an optimiser.
"
function from_inference(
        obj, chain::_DrawColumns, reduction = nothing;
        draws = nothing, rng = Random.default_rng(), each::Bool = false,
        kwargs...
    )
    _check_keywords(:from_inference, kwargs, (:draws, :rng, :each))
    _require_estimated(:from_inference, obj)
    idx = _resolve_pooled_draws(_pooled_ndraws(chain), draws, rng)
    if each
        reduction === nothing || throw(
            ArgumentError(
                "`from_inference` with `each = true` returns one " *
                    "object per draw and takes no reduction; got `$reduction`"
            )
        )
        return _reconstruct_pooled(obj, chain, idx)
    end
    _require_nonempty_selection(:from_inference, idx)
    if reduction === nothing
        dists = _reconstruct_pooled(obj, chain, idx)
        _require_distribution_eltype(:from_inference, dists)
        return Distributions.MixtureModel(dists)
    end
    return _reconstruct_summary(obj, chain, reduction, idx)
end

function from_inference(obj, chain, reduction = nothing; kwargs...)
    return _wrong_chain_type(:from_inference, chain)
end

function from_inference(
        prob::_Problem, draws::_RawDraws, reduction = nothing; kwargs...
    )
    return from_inference(
        template(prob), _parameter_draws(prob, draws), reduction; kwargs...
    )
end

function from_inference(
        obj, raw::_RawDraws, reduction = nothing;
        draws = nothing, nchains::Int = 1, rng = Random.default_rng(),
        each::Bool = false, kwargs...
    )
    _check_keywords(
        :from_inference, kwargs, (:draws, :nchains, :rng, :each)
    )
    _require_estimated(:from_inference, obj)
    return from_inference(
        obj, _draw_columns(obj, raw; nchains = nchains), reduction;
        draws = draws, rng = rng, each = each
    )
end

@doc "

Exact posterior draws, keyed by an object's dotted parameter names.

`to_parameters(obj, chain; draws = nothing)` reads `chain` (pooled
across every chain it carries, exactly as [`from_inference`](@ref)
does) and returns a `NamedTuple` keyed by [`estimated_rows`](@ref)`(obj)`'s
dotted `name`s, one entry per row, each an exact vector of that row's
selected draws.
There is no summary and no [`reconstruct_rows`](@ref): the values are read
straight off `chain`.
[`from_inference`](@ref) needs `reconstruct_rows(obj, x)` to run
before its result is any use, so it does not hand back the parameter draws
themselves.

A `NamedTuple` of equal-length vectors already satisfies the Tables.jl
column-table interface structurally (every column an `AbstractVector`, every
column the same length), so `DataFrame(result)` (or any other Tables.jl
consumer) works with **no Tables.jl dependency** on this package's part.
The interface is the promise, not a wrapper type this package defines.

`chain` also accepts raw draws with no chain of their own, for `obj` or for a
problem in its place; see [`from_inference`](@ref) for the accepted forms and
the `nchains` keyword.

# Arguments
- `obj`: the fittable object the draws were sampled for.
- `chain`: the chain (or raw draws) to read from.

# Keyword Arguments
- `draws`: which pooled draws to keep; see
  [`from_inference`](@ref) for the four accepted forms and the
  chain-major pooling caveat.
- `nchains`: raw-draws form only (default `1`).
- `prefix`: the name `obj` has in the chain of a larger model; see
  [`from_inference`](@ref).
- `rng`: used when `draws` is an `Integer` (default `Random.default_rng()`).

An object that estimates nothing ([`estimated_rows`](@ref)`(obj)` empty) has
no draws to read, and is an `ArgumentError`.
Two estimated rows sharing a dotted `name` are refused with an `ArgumentError`
naming the duplicate.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: to_parameters
using FlexiChains: FlexiChain, Parameter

struct ParameterLeaf
    shape::Float64
    scale::Float64
end

function InferenceAdapters.parameter_rows(d::ParameterLeaf)
    return [(name = :shape, value = d.shape,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf)),
        (name = :scale, value = d.scale, prior = nothing,
            support = (0.0, Inf))]
end

leaf = ParameterLeaf(2.0, 1.0)
draws = [2.1, 2.4, 2.0, 2.6]
chain = FlexiChain{Symbol}(
    4, 1, Dict(Parameter(:shape) => reshape(draws, 4, 1)))
to_parameters(leaf, chain)

# output

(shape = [2.1, 2.4, 2.0, 2.6],)
```

# See also
- [`to_parameter_distribution`](@ref): one law fitted to these
  same draws, to pass on to another fit.
- [`from_inference`](@ref): the reconstructed-object analogue of
  this function.
"
function to_parameters(
        given, chain::_DrawColumns;
        draws = nothing, rng = Random.default_rng(), kwargs...
    )
    _check_keywords(:to_parameters, kwargs, (:draws, :rng))
    obj = _ready(given)
    _require_estimated(:to_parameters, obj)
    idx = _resolve_pooled_draws(_pooled_ndraws(chain), draws, rng)
    rows = estimated_rows(obj)
    _require_unique_names(:to_parameters, rows)
    names = Tuple(row.name for row in rows)
    vals = Tuple(vec(_chain_column(chain, row.name))[idx] for row in rows)
    return reported_parameters(obj, NamedTuple{names}(vals))
end

@doc raw"

The draws of an object's parameters in the form a user knows.

`reported_parameters(obj, draws)` is what [`to_parameters`](@ref) returns.
`draws` has a vector for each estimated parameter, under the name of its row.
It is returned as it is unless `obj` has a method.
An object whose rows are not the parameters that a user asked for, such as
coefficients of turned covariates, adds one that returns a `NamedTuple` of draws
of those instead.
[`from_inference`](@ref) and [`to_parameter_distribution`](@ref) read the rows
themselves.

# Arguments
- `obj`: the fittable object.
- `draws`: a `NamedTuple` with the vector of draws of each estimated row. Each
  draw of a row with an array value is an array.

# Examples
```jldoctest
using InferenceAdapters, Distributions
using InferenceAdapters: to_parameters

# Fitted by its rate, and reported by its mean.
struct ByRate
    rate::Float64
end
InferenceAdapters.parameter_rows(d::ByRate) = [(name = :rate, value = d.rate,
    prior = LogNormal(0.0, 0.5), support = (0.0, Inf))]
InferenceAdapters.reported_parameters(::ByRate, draws) =
    (; mean = 1 ./ draws.rate)

to_parameters(ByRate(1.0), [0.5 0.25])

# output

(mean = [2.0, 4.0],)
```

# See also
- [`to_parameters`](@ref): calls this on what it reads.
"
reported_parameters(obj, draws) = draws
reported_parameters(prob::_Problem, draws) =
    reported_parameters(template(prob), draws)

function to_parameters(obj, chain; kwargs...)
    return _wrong_chain_type(:to_parameters, chain)
end

function to_parameters(prob::_Problem, draws::_RawDraws; kwargs...)
    return to_parameters(
        template(prob), _parameter_draws(prob, draws); kwargs...
    )
end

function to_parameters(
        obj, raw::_RawDraws;
        draws = nothing, nchains::Int = 1, rng = Random.default_rng(), kwargs...
    )
    _check_keywords(:to_parameters, kwargs, (:draws, :nchains, :rng))
    _require_estimated(:to_parameters, obj)
    return to_parameters(
        obj, _draw_columns(obj, raw; nchains = nchains);
        draws = draws, rng = rng
    )
end
