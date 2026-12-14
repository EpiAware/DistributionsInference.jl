# Default-prior assembly over the fit protocol: a brms-style default prior per
# parameter, and `with_priors` to fill a whole row set. A parameter is one of
# three kinds (a location, a positive scale or shape, or a probability) and
# its default prior follows the kind. The standard `Distributions.jl` families
# know the kind of each of their parameters (`src/distributions.jl`); for any
# other row the kind is read from the row's own name and support below.

# A row's own parameter name, stripping any dotted path prefix
# (`Symbol("onset.shape")` -> `:shape`): the classification below looks at the
# parameter's own natural domain, not the path it sits at.
function _own_param_name(name::Symbol)
    s = string(name)
    i = findlast('.', s)
    return i === nothing ? name : Symbol(s[(i + 1):end])
end

# Location parameters live on the whole line, so they get an unconstrained
# default even under a positive-support row.
function _is_location_param(p::Symbol)
    return p === :mu || p === :location || p === :loc || p === :lower ||
        p === :upper || p === :a || p === :b
end

# Scale/shape/rate-type parameters are positive by construction, so they get
# a positive-truncated default regardless of the row's own `support`.
function _is_positive_param(p::Symbol)
    return p === :sigma || p === :scale || p === :rate || p === :shape ||
        p === :alpha || p === :beta || p === :theta || p === :nu ||
        p === :k || p === :df || p === :mean || p === :sd
end

@doc "

Pick a default prior for one `parameter_rows` row, brms-style.

`default_prior(row)` is [`with_priors`](@ref)'s per-row default for
rows the caller does not override. `row` is a [`parameter_rows`](@ref)-shaped
`NamedTuple` `(; name, value, prior, support)`; the prior family follows the
parameter's own name (the last dotted segment of `name`, e.g. `:shape` from
`Symbol(\"onset.shape\")`), not the row's `support`:

- a `[0, 1]`-support row (a simplex/probability parameter) -> `Uniform(0, 1)`.
- a scale/shape/rate-type name (`:sigma`, `:scale`, `:shape`, `:rate`, ...) ->
  `truncated(Normal(value, scale); lower = 0)`, positive by construction.
- a location name (`:mu`, `:location`, a bound) -> `Normal(value, scale)`,
  unconstrained even under a positive-support row.
- otherwise, falls back to `support`: non-negative ->
  `truncated(Normal(value, scale); lower = 0)`, else `Normal(value, scale)`.

The spread `scale` is `max(abs(value), 1)`, a weakly-informative width that
scales with the parameter's magnitude.

# Arguments
- `row`: a [`parameter_rows`](@ref) row `(; name, value, prior, support)`.

# Examples
```jldoctest
using DistributionsInference, Distributions

row = (name = Symbol(\"onset.shape\"), value = 2.0, prior = nothing,
    support = (0.0, Inf))
DistributionsInference.default_prior(row) == truncated(Normal(2.0, 2.0); lower = 0)

# output

true
```

# See also
- [`with_priors`](@ref): assembles a full row set from this default.
"
function default_prior(row)
    lo, hi = row.support
    own = _own_param_name(row.name)
    kind = if lo == 0 && hi == 1
        :probability
    elseif _is_positive_param(own)
        :positive
    elseif _is_location_param(own)
        :location
    elseif lo >= 0 && isinf(hi)
        :positive
    else
        :location
    end
    return _kind_prior(kind, row.value)
end

# The default prior of a parameter of a given kind, spread by the parameter's
# own magnitude: a weakly informative width `max(abs(value), 1)`.
function _kind_prior(kind::Symbol, value)
    scale = max(abs(float(value)), one(float(value)))
    return if kind === :probability
        Distributions.Uniform(0, 1)
    elseif kind === :positive
        Distributions.truncated(Distributions.Normal(value, scale); lower = 0)
    else
        Distributions.Normal(value, scale)
    end
end

@doc "

Assemble a fully-specified row set from a fittable object, brms-style.

`with_priors(obj; priors, default)` reads [`parameter_rows`](@ref)`(obj)` and
returns the same row shape with every row's `prior` field filled: a `priors`
override for that row's dotted `name`, if given, else the row's own attached
`prior` if it is already set, else `default(row)` (support-derived,
[`default_prior`](@ref) unless a different `default` is given). The result is
directly usable as `obj`'s replacement row set — e.g. feeding
[`reconstruct`](@ref)/[`estimated_rows`](@ref) or
[`distribution_to_logdensity`](@ref) through the bare-row-vector identity
([`parameter_rows`](@ref)`(rows) === rows`) — so `with_priors(obj)` alone is
the estimate-everything path for any fit-protocol object.

A parameter is fitted only when its row carries a prior.
The thinning probability `p` of a `thin` layer on a modified distribution, for
example, is a row with `prior = nothing`, so it stays fixed at its value unless
a prior is attached, with `priors = Dict(Symbol(\"p\") => prior)` here or in the
object's own rows.
`with_priors(obj)` without overrides gives it the support-derived default
prior along with every other row.

# Arguments
- `obj`: the fittable object (or a bare row vector).

# Keyword Arguments
- `priors`: per-parameter overrides, an `AbstractDict{Symbol}` keyed by a
  row's dotted `name` (default: empty).
- `default`: a function `row -> prior` for rows not overridden and not
  already carrying a `prior` (default: [`default_prior`](@ref)).

# Examples
```jldoctest
using DistributionsInference, Distributions

rows = [(name = :shape, value = 2.0, prior = nothing, support = (0.0, Inf)),
    (name = :scale, value = 1.0, prior = nothing, support = (0.0, Inf))]
priored = with_priors(rows)
priored[1].prior == truncated(Normal(2.0, 2.0); lower = 0)

# output

true
```

# See also
- [`default_prior`](@ref): the support-derived per-row default.
- [`parameter_rows`](@ref): the row inventory read and replaced.
"
function with_priors(
        obj; priors = Dict{Symbol, Any}(), default = default_prior
    )
    rows = collect(parameter_rows(obj))
    return map(rows) do row
        prior = if haskey(priors, row.name)
            priors[row.name]
        elseif row.prior !== nothing
            row.prior
        elseif default !== nothing
            default(row)
        else
            throw(
                ArgumentError(
                    "no prior for $(row.name) and no default supplied"
                )
            )
        end
        return merge(row, (; prior = prior))
    end
end
